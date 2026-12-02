"""Exercise the visible studio in a real browser using an isolated session library."""

import argparse
import re
import socket
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import urljoin

import uvicorn
from playwright.sync_api import Page, TimeoutError, expect, sync_playwright

from acoustic import analyzer
from rearrange_studio import service as studio_service
from rearrange_studio.server import create_app
from rearrange_studio.store import Data


def check_audition(page: Page, key: str, bar: Data) -> None:
    row = page.locator(".phrase").filter(has_text=re.compile(rf"^Bar {bar['bar']} ·")).first
    row.locator("summary").click()
    listen = row.get_by_role("button", name="Listen", exact=False)
    player = page.locator("#player")
    listen.evaluate("""button => {
        const player = document.getElementById('player');
        const observer = new AbortController();
        const {signal} = observer;
        const events = [];
        let started = false;
        const trace = {events, stoppedAt: null, disconnect: () => observer.abort()};
        player.auditionTrace = trace;
        const record = type => {
            const sample = {
                type, time: player.currentTime, src: player.currentSrc, paused: player.paused,
                seeking: player.seeking, muted: player.muted || player.volume === 0,
                ended: player.ended, duration: player.duration, rate: player.playbackRate,
            };
            events.push(sample);
            return sample;
        };
        button.addEventListener('click', () => { started = true; },
            {signal, once: true, capture: true});
        for (const type of ['play', 'playing', 'seeking', 'seeked', 'ratechange',
            'pause', 'ended', 'error']) {
            player.addEventListener(type, () => {
                if (!started) return;
                const sample = record(type);
                if (type === 'seeking' || type === 'playing') {
                    const {played} = player;
                    sample.played = Array.from({length: played.length}, (_, i) =>
                        [played.start(i), played.end(i)]);
                }
                if (type === 'pause') trace.stoppedAt ??= performance.now();
            }, {signal, capture: true});
        }
        // Read the clock before Studio handles timeupdate and its pause state afterward.
        let update;
        player.addEventListener('timeupdate', () => {
            if (started) update = record('timeupdate');
        }, {signal, capture: true});
        player.addEventListener('timeupdate', () => {
            if (!update) return;
            const sample = update;
            queueMicrotask(() => { sample.pausedAfter = player.paused; });
        }, {signal});
    }""")
    try:
        listen.click()
        # Keep observing across browser frames after the pause, when media time is frozen.
        page.wait_for_function(
            """() => {
                const {stoppedAt} = document.getElementById('player').auditionTrace;
                return stoppedAt !== null && performance.now() - stoppedAt >= 250;
            }""",
            timeout=5000,
        )
    except TimeoutError as error:
        error.add_note(f"Audition events: {player.evaluate('p => p.auditionTrace.events')}")
        raise
    trace = player.evaluate("""player => {
        const {events, disconnect} = player.auditionTrace;
        disconnect();
        return {events, paused: player.paused, time: player.currentTime};
    }""")
    events = trace["events"]
    types = [event["type"] for event in events]
    assert types.count("play") == types.count("playing") == types.count("pause") == 1, trace
    assert "ended" not in types and "error" not in types, trace
    playing_at, pause_at = types.index("playing"), types.index("pause")
    seek_events = [event for event in events[:playing_at] if event["type"] in {"seeking", "seeked"}]
    assert not seek_events or seek_events[-1]["type"] == "seeked", trace
    seeks = [event for event in seek_events if event["type"] == "seeking"]
    assert all(abs(event["time"] - bar["start"]) <= 0.02 for event in seeks), trace
    assert not {"seeking", "seeked"}.intersection(types[playing_at:]), trace
    reference = urljoin(page.url, f"/api/runs/{key}/media/Reference")
    playing, pause = events[playing_at], events[pause_at]
    # The decoder can advance before playing reaches the listener. Use the new
    # portion of the native played range when the sampled clock has advanced.
    position = playing["time"]
    played_start = position
    for first, last in playing["played"]:
        if first <= position <= last:
            previous = seeks[0]["played"] if seeks else []
            played_start = max(
                (end for start, end in previous if start <= first <= end <= position + 0.001),
                default=first,
            )
            break
    assert min(abs(pos - bar["start"]) for pos in (position, played_start)) <= 0.04, trace
    assert all(event["src"] == reference for event in events[playing_at:]), trace
    assert not any(event["muted"] or event["seeking"] for event in events[playing_at:]), trace
    assert all(
        event["rate"] == 1 for event in events[playing_at:pause_at] if not event["paused"]
    ), trace
    boundary_at = next(
        (
            i
            for i, event in enumerate(events)
            if event["type"] == "timeupdate" and event["time"] >= bar["end"]
        ),
        None,
    )
    assert boundary_at is not None and playing_at < boundary_at < pause_at, trace
    boundary = events[boundary_at]
    assert not playing["paused"] and not boundary["paused"] and boundary["pausedAfter"], trace
    assert playing["time"] < boundary["time"] <= pause["time"] < pause["duration"], trace
    assert pause["paused"] and trace["paused"] and trace["time"] == pause["time"], trace
    expect(page.locator("#track")).to_have_value("Reference")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    browser_choice = parser.add_mutually_exclusive_group()
    browser_choice.add_argument(
        "--executable-path", type=Path, help="Path to a Chromium browser executable"
    )
    browser_choice.add_argument("--channel", help="Installed browser channel, e.g. chrome")
    args = parser.parse_args()
    with TemporaryDirectory() as temp, socket.socket() as endpoint:
        endpoint.bind(("127.0.0.1", 0))
        port = endpoint.getsockname()[1]
        app = create_app(Path(temp))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        host = threading.Thread(target=server.run, kwargs={"sockets": [endpoint]})
        host.start()
        try:
            with (
                sync_playwright() as playwright,
                patch.object(analyzer, "MODEL", Path(temp) / "missing-note-model.onnx"),
            ):
                browser = playwright.chromium.launch(
                    channel=args.channel,
                    executable_path=args.executable_path,
                    args=["--disable-audio-output"],
                )
                page = browser.new_page(viewport={"width": 1280, "height": 850})
                failures: list[str] = []
                page.on("pageerror", lambda error: failures.append(str(error)))
                page.goto(f"http://127.0.0.1:{port}")
                guides = page.evaluate("""async () => {
                    const {variantCard} = await import('/materials.js');
                    const seen = [];
                    const buttons = (files) => {
                        const card = variantCard({id:'take',name:'Band',files},1,'/session',
                            (name,url) => seen.push(url));
                        const group = [...card.querySelectorAll('.artifact-group')]
                            .find(item => item.querySelector('h4').textContent === 'Practice guide');
                        return [...group.querySelectorAll('button')].map(b => {
                            b.click(); return b.textContent;
                        });
                    };
                    return {dry: buttons(['guide.wav']), both: buttons(['guide.wav',
                        'guide-effects.wav']), seen};
                }""")
                assert guides["dry"] == ["Play dry guide"]
                assert guides["both"] == ["Play dry guide", "Play guide with effects"]
                assert guides["seen"] == [
                    "/session/variants/take/guide.wav",
                    "/session/variants/take/guide.wav",
                    "/session/variants/take/guide-effects.wav",
                ]
                page.get_by_role("button", name="Open demo session").click()
                expect(page.locator("#render")).to_be_enabled(timeout=30000)
                page.locator("#preset").select_option("two-guitars")
                page.get_by_role("button", name="Source review").click()
                page.locator("#filter").select_option("uncertain")
                page.locator(".phrase summary").first.click()
                page.get_by_label("Notes by step", exact=False).fill("60 - - -")
                page.reload()
                expect(page.locator("#render")).to_be_enabled(timeout=15000)
                expect(page.locator("#preset")).to_have_value("two-guitars")
                gate = threading.Event()
                arrange = studio_service.arrange

                def gated_render(
                    folder: Path, state: Data, profile: Data, source: Data | None = None
                ) -> Data:
                    if not gate.wait(15):
                        raise RuntimeError("Timed out waiting for browser edit-lock verification")
                    return arrange(folder, state, profile, source)

                with patch.object(studio_service, "arrange", gated_render):
                    try:
                        page.locator("#render").click()
                        page.get_by_role("button", name="Source review").click()
                        page.locator("#filter").select_option("uncertain")
                        page.locator(".phrase summary").first.click()
                        expect(page.get_by_label("Notes by step", exact=False)).to_be_disabled()
                        expect(page.get_by_label("Required phrase")).to_be_disabled()
                    finally:
                        gate.set()
                expect(page.get_by_role("link", name="score.pdf", exact=True)).to_be_visible(
                    timeout=60000
                )
                with page.expect_download() as result:
                    page.get_by_role("link", name="score.pdf", exact=True).click()
                assert result.value.suggested_filename == "score.pdf"
                page.set_viewport_size({"width": 390, "height": 820})
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.get_by_role("button", name="Lineup", exact=True).click()
                page.locator("#preset").select_option("two-keys")
                page.locator(".player summary").first.click()
                page.get_by_label("Can sing backing while playing").first.check()
                page.locator("#render").click()
                expect(page.locator(".variant")).to_have_count(2, timeout=60000)
                singer = (
                    page.locator(".variant")
                    .first.locator(".artifact-group")
                    .filter(has=page.get_by_role("heading", name="Guitar", exact=True))
                )
                expect(
                    singer.get_by_role("link", name="Guitar (backing vocals) · parts/P4.pdf")
                ).to_be_visible()
                expect(
                    singer.get_by_role("link", name="practice/P1-minus-one.flac")
                ).to_be_visible()
                expect(page.get_by_role("heading", name="Performer 4")).to_have_count(0)
                demo_key = page.locator("#history").input_value()
                reference = app.state.sessions.repo.artifact(demo_key, "Reference")
                page.locator("#mix").set_input_files(str(reference))
                page.get_by_text("Analysis settings & stems", exact=True).click()
                page.locator("select[name=backend]").select_option("dsp")
                page.locator("input[name=first_downbeat]").fill("0.100")
                page.locator("input[name=bpm]").fill("104")
                page.locator("#analyze").click()
                expect(page.locator("#history")).not_to_have_value(demo_key, timeout=15000)
                page.get_by_role("button", name="Source review").click()
                expect(page.locator("#source-summary")).to_contain_text("0.100 s", timeout=30000)
                page.get_by_text("Source transcription MIDI · revision 1").click()
                with page.expect_download() as source_download:
                    page.locator('a[href*="/midi/mix"]').click()
                assert source_download.value.suggested_filename.endswith(".mid")
                page.locator("#filter").select_option("all")
                key = page.locator("#history").input_value()
                source = page.request.get(urljoin(page.url, f"/api/runs/{key}")).json()["document"]
                pickup, later_bar = source["timeline"][0], source["timeline"][2]
                assert pickup["start"] == 0 and pickup["end"] < 0.125 < later_bar["start"]
                check_audition(page, key, pickup)
                check_audition(page, key, later_bar)
                page.locator("input[name=first_downbeat]").fill("0.25")
                page.locator("select[name=steps_per_beat]").select_option("4")
                page.locator("#reanalyze").click()
                expect(page.locator("#source-summary")).to_contain_text("0.250 s", timeout=30000)
                page.get_by_role("button", name="Add aligned stem").click()
                page.get_by_label("Stem label").fill("guitar")
                page.get_by_label("Stem audio").set_input_files(str(reference))
                page.locator("select[name=backend]").select_option("auto")
                page.locator("input[name=first_downbeat]").fill("0.375")
                page.locator("#analyze").click()
                expect(page.locator("#history")).not_to_have_value(key, timeout=15000)
                summary = page.locator("#source-summary")
                expect(summary).to_contain_text("0.375 s", timeout=30000)
                warning = summary.get_by_text(
                    "The Basic Pitch model checkpoint is missing. "
                    "Results use the simpler DSP analysis.",
                    exact=True,
                )
                expect(warning).to_be_visible()
                expect(warning).to_have_role("paragraph")
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                stem_key = page.locator("#history").input_value()
                stem_run = urljoin(page.url, f"/api/runs/{stem_key}")
                stem_source = page.request.get(stem_run).json()["document"]
                page.locator("#track").select_option("guitar")
                expect(page.locator("#player")).to_have_js_property(
                    "currentSrc", f"{stem_run}/media/guitar"
                )
                stem_bar = stem_source["timeline"][1]
                assert stem_bar["start"] > 0
                check_audition(page, stem_key, stem_bar)
                page.locator("#history").select_option(demo_key)
                expect(page.locator("#status")).to_contain_text("Window Steps")
                expect(summary).to_contain_text("beats per bar")
                expect(warning).to_have_count(0)
                assert not failures, failures
                browser.close()
        finally:
            server.should_exit = True
            host.join(timeout=30)


if __name__ == "__main__":
    main()
