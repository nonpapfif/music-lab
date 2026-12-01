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
from playwright.sync_api import Page, expect, sync_playwright

from acoustic import analyzer
from rearrange_studio import service as studio_service
from rearrange_studio.server import create_app
from rearrange_studio.store import Data


def check_audition(page: Page, key: str, bar: Data) -> None:
    row = page.locator(".phrase").filter(has_text=re.compile(rf"^Bar {bar['bar']} ·")).first
    row.locator("summary").click()
    player = page.locator("#player")
    player.evaluate("""player => {
        player.auditionTrace = {};
        for (const event of ['play', 'playing', 'pause']) {
            player.addEventListener(event, () => {
                player.auditionTrace[event] = {
                    time: player.currentTime, src: player.currentSrc, paused: player.paused,
                    ended: player.ended, duration: player.duration,
                };
            }, {once: true});
        }
    }""")
    row.get_by_role("button", name="Listen", exact=False).click()
    trace = page.wait_for_function(
        """() => {
            const trace = document.getElementById('player').auditionTrace;
            return trace.playing && trace.pause && trace;
        }""",
        timeout=5000,
    ).json_value()
    reference = urljoin(page.url, f"/api/runs/{key}/media/Reference")
    assert trace["playing"]["src"] == trace["pause"]["src"] == reference, trace
    assert abs(trace["play"]["time"] - bar["start"]) <= 0.1, trace
    assert not trace["playing"]["paused"] and trace["pause"]["paused"], trace
    assert trace["playing"]["time"] < trace["pause"]["time"], trace
    # timeupdate is periodic, so the pause can land slightly past the requested end.
    assert bar["end"] <= trace["pause"]["time"] <= bar["end"] + 0.4, trace
    assert trace["pause"]["time"] < trace["pause"]["duration"] and not trace["pause"]["ended"]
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
