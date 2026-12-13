import json
import os
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from improv import add
from improv.song import bar_time, build
from improv.sync import chroma, sync
from improv.theory import chord_scale, detours, fill, grips, need, walk

SR = 44100


def click_track(bar_starts: list[float], meters: dict[int, int] | None = None) -> np.ndarray:
    rng = np.random.default_rng(1)
    out = np.zeros(int((bar_starts[-1] + 3) * SR))
    t = np.arange(int(0.08 * SR)) / SR
    kick = np.sin(2 * np.pi * 60 * t) * np.exp(-t * 40)
    snare = rng.standard_normal(len(t)) * np.exp(-t * 50)
    pattern = [(kick, 1.0), (snare, 0.5), (kick, 0.7), (snare, 0.5)]
    for bar, (a, b) in enumerate(pairwise(bar_starts)):
        beats = (meters or {}).get(bar, 4)
        for n, (hit, gain) in enumerate(pattern[:beats]):
            i = int((a + n * (b - a) / beats) * SR)
            out[i : i + len(t)] += hit * gain
    i = int(bar_starts[-1] * SR)
    out[i : i + len(t)] += kick
    return out


def chart(bars: int, tempo: float, sections: list[str]) -> dict:
    keys = {"key": "C", "chords": [["C", 1]]}
    return {
        "meter": 4,
        "tempo": tempo,
        "bars": [{"m": n + 1, "section": sections[n]} | keys for n in range(bars)],
    }


def test_sync_finds_tempo_and_downbeat() -> None:
    starts = [1.3 + 2.0 * n for n in range(17)]
    drums = click_track(starts)
    anchors, report = sync(drums, drums, SR, chart(16, 118.0, ["A"] * 16))
    assert report["tempo"] == pytest.approx(120, abs=0.3)
    assert anchors[0][0] == 1 and anchors[-1][0] == 17
    assert anchors[0][1] == pytest.approx(1.3, abs=0.02)
    assert anchors[-1][1] == pytest.approx(starts[-1], abs=0.02)
    assert report["section_anchors"] is False


def test_sync_adds_section_anchors_on_tempo_change() -> None:
    starts = [1.0 + 2.0 * n for n in range(9)]
    starts += [starts[-1] + 1.97 * (n + 1) for n in range(8)]
    drums = click_track(starts)
    anchors, report = sync(drums, drums, SR, chart(16, 120.0, ["A"] * 8 + ["B"] * 8))
    assert report["section_anchors"] is True
    assert bar_time(anchors, 9) == pytest.approx(starts[8], abs=0.04)
    assert bar_time(anchors, 17) == pytest.approx(starts[-1], abs=0.06)


def test_sync_with_irregular_bar_meter() -> None:
    bars = chart(8, 120.0, ["A"] * 8)
    bars["bars"][3]["meter"] = 3
    starts = [0.5, 2.5, 4.5, 6.5, 8.0, 10.0, 12.0, 14.0, 16.0]
    drums = click_track(starts, {3: 3})
    anchors, _ = sync(drums, drums, SR, bars)
    assert [s for _, s in anchors] == pytest.approx(starts, abs=0.03)


def test_build_uses_per_bar_meter() -> None:
    bars = chart(3, 120.0, ["A"] * 3)
    bars["bars"][1] |= {"meter": 3, "chords": [["C", 1], ["G", 3]]}
    anchors = [[n + 1, s] for n, s in enumerate([0.0, 2.0, 3.5, 5.5])]
    rows = build(bars, anchors)["chords"]
    assert [round(r["start"], 3) for r in rows] == [0.0, 2.0, 3.0, 3.5]
    assert [round(r["end"], 3) for r in rows] == [2.0, 3.0, 3.5, 5.5]


def test_build_reports_chart_meter() -> None:
    bars = chart(2, 120.0, ["A"] * 2) | {"meter": 3}
    bars["bars"][0]["chords"] = [["C", 1], ["G", 2.5]]
    assert build(bars, [[1, 0.0], [2, 1.5], [3, 3.0]])["meter"] == 3


def test_reference_without_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    class Reply:
        def json(self) -> dict:
            return {"results": []}

    monkeypatch.setattr(add.requests, "get", lambda *a, **k: Reply())
    assert add.reference("Nobody", "Nothing") is None


NEW_SYMBOLS = {
    "Aaug": ({9, 1, 5}, 1, {1, 9}),
    "A#aug": ({10, 2, 6}, 2, {2, 10}),
    "F#7sus4": ({6, 11, 1, 4}, 11, {11, 4}),
    "Cb7(b5)": ({11, 3, 5, 9}, 3, {3, 9}),
    "Ab7(b5)": ({8, 0, 2, 6}, 0, {0, 6}),
    "Gbm7/Cb": ({6, 9, 1, 4}, 9, {9, 4}),
    "Em7(b5)/A": ({4, 7, 10, 2}, 7, {7, 2}),
    "Csus4": ({0, 5, 7}, 5, {5, 0}),
    "Csus2": ({0, 2, 7}, 2, {2, 0}),
    "C6": ({0, 4, 7, 9}, 4, {4, 0}),
    "Cm6": ({0, 3, 7, 9}, 3, {3, 0}),
    "Cdim7": ({0, 3, 6, 9}, 3, {3, 9}),
    "C7(b9)": ({0, 4, 7, 10, 1}, 4, {4, 10}),
    "Cadd9": ({0, 2, 4, 7}, 4, {4, 0}),
    "Bomit3": ({11, 6}, 6, {6, 11}),
    "Bbomit3": ({10, 5}, 5, {5, 10}),
    "Caug": ({0, 4, 8}, 4, {4, 0}),
    "Absus4": ({8, 1, 3}, 1, {1, 8}),
    "Cdim": ({0, 3, 6}, 3, {3, 0}),
    "Gm(b5)": ({7, 10, 1}, 10, {10, 7}),
    "D#m7(b5)": ({3, 6, 9, 1}, 6, {6, 1}),
    "G#/C": ({8, 0, 3}, 0, {0, 8}),
    "Gb/Ab": ({6, 10, 1}, 10, {10, 6}),
}


@pytest.mark.parametrize("symbol", NEW_SYMBOLS)
def test_parse_extended_symbols(symbol: str) -> None:
    pcs, third, guide = NEW_SYMBOLS[symbol]
    chord = need(symbol)
    assert chord.pcs == pcs and chord.third == third and chord.guide == guide


def test_build_handles_no_chord_and_half_beats() -> None:
    bars = chart(3, 120.0, ["A"] * 3)
    bars["bars"][0]["chords"] = [["C", 1], ["N.C.", 3.5]]
    bars["bars"][1]["chords"] = [["Comit3", 1], ["G", 2.5]]
    rows = build(bars, [[1, 0.0], [4, 6.0]])["chords"]
    assert [r["symbol"] for r in rows] == ["C", "N.C.", "Comit3", "G", "C"]
    assert (
        rows[1]["scale"] == [] and rows[1]["detours"][1] == [] and rows[1]["bass"]["fill"] is None
    )
    assert rows[0]["landing"] == need("Comit3").third and rows[1]["landing"] == need("Comit3").third
    assert rows[2]["detours"][1] == [] and rows[2]["end"] == pytest.approx(2.75)
    assert sum(b for *_, b in rows[3]["bass"]["walk"][2]) == pytest.approx(2.5)
    for level in (1, 2, 3, 4):
        assert sum(b for _, b in walk("C", "G", 4.5, level, "C")) == pytest.approx(4.5)
        assert sum(b for _, b in walk("C", "G", 0.5, level, "C")) == pytest.approx(0.5)


def test_extended_symbols_in_every_function() -> None:
    names = [*NEW_SYMBOLS, "G#m7", "C#m7(9)"]
    for a, b in zip(names, names[1:] + names[:1]):
        assert grips(a, "G#m") is not None and chord_scale("G#m", a)
        assert walk(a, b, 4, 2, "G#m") and fill(a, b, "G#m", 0)
        assert detours(a, b, 4, 0.5, "G#m") is not None


def test_sync_bass_picks_downbeat_over_drums() -> None:
    starts = [1.3 + 2.0 * n for n in range(17)]
    drums = click_track(starts)
    bars = chart(16, 120.0, ["A"] * 16)
    for b in bars["bars"]:
        b["chords"] = [["C", 1], ["F", 3]]
    bass = np.zeros(len(drums))
    for n in range(16):
        for k, hz in enumerate((65.41, 87.31)):
            i = int((starts[n] + 0.5 + k) * SR)
            bass[i : i + SR] = np.sin(2 * np.pi * hz * np.arange(SR) / SR)
    _, report = sync(drums, drums, SR, bars)
    assert report["bass_match"] is None and report["downbeat_position"] == 3
    anchors, report = sync(drums, drums, SR, bars, bass=bass)
    assert report["downbeat_position"] == 4 and report["bass_match"] == 1.0
    assert anchors[0][1] == pytest.approx(starts[0] + 0.5, abs=0.03)


@pytest.mark.parametrize("midi", [28, 30, 32, 35, 39])
def test_chroma_reads_low_bass_notes(midi: int) -> None:
    t = np.arange(2 * SR) / SR
    cr, _ = chroma(np.sin(2 * np.pi * 440 * 2 ** ((midi - 69) / 12) * t), SR)
    assert np.argmax(cr.sum(1)) == midi % 12


URL = "https://example.com/v"


def touch(path: Path, age: int, text: str = "{}") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    stamp = 2_000_000_000 - age
    os.utime(path, (stamp, stamp))
    return path


def stale_stems_home(tmp_path: Path) -> Path:
    touch(tmp_path / "source.json", 100, json.dumps({"url": URL}))
    touch(tmp_path / "audio.flac", 90)
    touch(tmp_path / "timeline/manifest.json", 10)
    touch(tmp_path / "stems/manifest.json", 50)
    touch(tmp_path / "stems/vocals.flac", 50)
    touch(tmp_path / "stems/my_edited_guitar.flac", 50)
    touch(tmp_path / "stems/notes/take.flac", 50)
    return tmp_path


def fake_separate(monkeypatch: pytest.MonkeyPatch, fail: bool = False) -> None:
    def run(*argv: object) -> None:
        out = Path(str(argv[5]))
        touch(out / "manifest.json", 0, '{"new": true}')
        touch(out / "vocals.flac", 0, "new")
        if fail:
            raise RuntimeError("separation failed")

    monkeypatch.setattr(add, "run", run)


def test_resume_separation_keeps_user_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = stale_stems_home(tmp_path)
    fake_separate(monkeypatch)
    add.add(URL, home, "T", "A", "official audio", "stems")
    assert json.loads((home / "stems/manifest.json").read_text()) == {"new": True}
    assert (home / "stems/vocals.flac").read_text() == "new"
    assert (home / "stems/my_edited_guitar.flac").exists()
    assert (home / "stems/notes/take.flac").exists()
    assert not (home / "stems.new").exists()


def test_failed_separation_keeps_previous_stems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = stale_stems_home(tmp_path)
    fake_separate(monkeypatch, fail=True)
    with pytest.raises(RuntimeError):
        add.add(URL, home, "T", "A", "official audio", "stems")
    assert (home / "stems/manifest.json").read_text() == "{}"
    assert (home / "stems/vocals.flac").read_text() == "{}"
    assert (home / "stems/my_edited_guitar.flac").exists()
    assert not (home / "stems.new").exists()


def fresh_build_home(tmp_path: Path) -> Path:
    song = {"title": "T", "artist": "A", "version": "official audio", "labels_status": "x"}
    touch(tmp_path / "source.json", 100, json.dumps({"url": URL}))
    touch(tmp_path / "audio.flac", 90)
    touch(tmp_path / "timeline/manifest.json", 80)
    touch(tmp_path / "stems/manifest.json", 70)
    touch(tmp_path / "map-v1/backing-nobass.flac", 60)
    touch(tmp_path / "anchors.json", 50)
    touch(tmp_path / "chart.json", 50)
    touch(tmp_path / "map-v1/song.json", 40, json.dumps(song))
    touch(tmp_path / "map-v1/map.json", 30)
    return tmp_path


def test_new_notes_rebuild_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = fresh_build_home(tmp_path)
    calls: list[Path] = []
    monkeypatch.setattr(add, "write_map", lambda chart, anchors, out, home: calls.append(out))
    add.add(URL, home, "T", "A", "official audio", "build")
    assert calls == []
    touch(home / "map-v1/notes.json", 0)
    add.add(URL, home, "T", "A", "official audio", "build")
    assert calls == [home / "map-v1"]


def test_new_voicing_library_rebuilds_only_the_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = fresh_build_home(tmp_path)
    catalog = touch(tmp_path / "catalog.json", 40, "[]")
    monkeypatch.setattr(add, "LIBRARY", catalog)
    writer = Mock()
    monkeypatch.setattr(add, "write_map", writer)
    add.add(URL, home, "T", "A", "official audio", "build")
    writer.assert_not_called()
    touch(catalog, 0, "[]")
    add.add(URL, home, "T", "A", "official audio", "build")
    writer.assert_called_once_with(home / "chart.json", {}, home / "map-v1", 4)


def test_changed_arguments_rewrite_song(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = fresh_build_home(tmp_path)
    touch(home / "chart.json", 50, json.dumps(chart(1, 120.0, ["A"])))
    touch(home / "anchors.json", 50, json.dumps([[1, 0.0], [2, 2.0]]))
    monkeypatch.setattr(add, "reference", lambda *a: None)
    monkeypatch.setattr(add.sf, "info", lambda *a: type("I", (), {"duration": 10.0})())
    add.add(URL, home, "T", "A", "official audio", "meta")
    assert json.loads((home / "map-v1/song.json").read_text())["labels_status"] == "x"
    add.add(URL, home, "T", "A", "live 2020", "meta")
    song = json.loads((home / "map-v1/song.json").read_text())
    assert song["version"] == "live 2020" and song["labels_status"] == "candidate"


def test_modes_flag_is_stored_only_when_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = fresh_build_home(tmp_path)
    touch(home / "chart.json", 50, json.dumps(chart(1, 120.0, ["A"])))
    touch(home / "anchors.json", 50, json.dumps([[1, 0.0], [2, 2.0]]))
    monkeypatch.setattr(add, "reference", lambda *a: None)
    monkeypatch.setattr(add.sf, "info", lambda *a: type("I", (), {"duration": 10.0})())
    add.add(URL, home, "T", "A", "official audio", "meta")
    assert "modes" not in json.loads((home / "map-v1/song.json").read_text())
    add.add(URL, home, "T", "A", "official audio", "meta", ["gt", "bt"])
    assert json.loads((home / "map-v1/song.json").read_text())["modes"] == ["gt", "bt"]


def test_sync_without_bass_evidence_keeps_drum_downbeat() -> None:
    starts = [1.3 + 2.0 * n for n in range(9)]
    drums = click_track(starts)
    bars = chart(8, 120.0, ["A"] * 8)
    quiet = np.zeros(len(drums))
    brief = quiet.copy()
    brief[: int(0.1 * SR)] = np.sin(2 * np.pi * 65.41 * np.arange(int(0.1 * SR)) / SR)
    for bass in (None, quiet, brief):
        anchors, _ = sync(drums, drums, SR, bars, bass=bass)
        assert anchors[0][1] == pytest.approx(1.3, abs=0.03)


def test_build_spreads_sparse_anchors_over_meter_change() -> None:
    bars = chart(3, 120.0, ["A"] * 3)
    bars["bars"][1]["meter"] = 3
    rows = build(bars, [[1, 0.0], [3, 3.5]])["chords"]
    assert [round(r["start"], 3) for r in rows] == [0.0, 2.0, 3.5]


def test_retry_after_failed_stem_swap_preserves_user_take(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = stale_stems_home(tmp_path)
    fake_separate(monkeypatch)
    take = home / "stems/notes/take.flac"
    take.write_bytes(b"only copy of my take")
    replace = Path.replace

    def fail_swap(path: Path, target: Path) -> Path:
        if path.parent == home / "stems.new":
            raise OSError("interrupted move")
        return replace(path, target)

    with monkeypatch.context() as first:
        first.setattr(Path, "replace", fail_swap)
        with pytest.raises(OSError, match="interrupted move"):
            add.add(URL, home, "T", "A", "official audio", "stems")
    add.add(URL, home, "T", "A", "official audio", "stems")
    assert take.is_file() and take.read_bytes() == b"only copy of my take"


def test_failed_meta_refresh_keeps_previous_song(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = fresh_build_home(tmp_path)
    touch(home / "chart.json", 50, json.dumps(chart(1, 120.0, ["A"])))
    touch(home / "anchors.json", 50, json.dumps([[1, 0.0], [2, 2.0]]))
    song = home / "map-v1/song.json"
    previous = song.read_bytes()

    def timeout(*args: object) -> None:
        raise add.requests.Timeout("synthetic timeout")

    monkeypatch.setattr(add, "reference", timeout)
    with pytest.raises(add.requests.Timeout):
        add.add(URL, home, "T", "A", "live", "meta")
    assert song.is_file() and song.read_bytes() == previous


def test_notes_only_refresh_keeps_saved_anchor_adjustments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = fresh_build_home(tmp_path)
    entry = home / "map-v1"
    source = touch(home / "chart.json", 50, json.dumps(chart(2, 120.0, ["A", "A"])))
    touch(home / "anchors.json", 50, json.dumps([[1, 0.0], [3, 4.0]]))
    # Saving a manual correction writes a timestamped snapshot and updates map.json,
    # not the automatic anchors.json produced by the alignment stage.
    adjusted = [[1, 0.25], [3, 4.25]]
    touch(entry / "anchors-20260102T030405000000Z.json", 30, json.dumps(adjusted))
    add.write_map(source, adjusted, entry, home=10)
    os.utime(entry / "map.json", (1_999_999_970, 1_999_999_970))
    touch(entry / "notes.json", 0, '{"guitar": [[60, 0.5, 1.0, 0.8]]}')
    monkeypatch.setattr(add, "reference", lambda *args: None)
    add.add(URL, home, "T", "A", "official audio", "build")
    current = json.loads((entry / "map.json").read_text())
    assert current["chords"][0]["played"] == [60]
    assert (current["anchors"], current["home"]) == (adjusted, 10)


def test_build_keeps_fractional_anchor_positions() -> None:
    bars = chart(2, 120.0, ["A", "A"])
    result = build(bars, [[1, 0.0], [1.5, 1.0], [3, 4.0]])
    assert [b["start"] for b in result["bars"]] == pytest.approx([0.0, 2.0])


@pytest.mark.parametrize(
    ("title", "album", "seconds"), [("sun", "Live", 123.46), ("Moon", "Demo", 4.0)]
)
def test_reference_prefers_title_match_then_first_hit(
    title: str, album: str, seconds: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    search = Mock()
    search.return_value.json.return_value = {
        "results": [
            {"trackName": "Other", "collectionName": "Demo", "trackTimeMillis": 4000},
            {"trackName": "SUN (Live)", "collectionName": "Live", "trackTimeMillis": 123456},
        ]
    }
    monkeypatch.setattr(add.requests, "get", search)
    assert add.reference("Artist", title) == {
        "source": f"iTunes Search API, {album}",
        "length": seconds,
    }
    assert search.call_args.kwargs["params"]["term"] == f"Artist {title}"
    assert search.call_args.kwargs["params"]["country"] == "jp"


def test_download_preserves_original_and_resumes_without_another_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "source" / "demo.webm"
    raw.parent.mkdir()
    raw.write_bytes(b"original")
    info = {
        "id": "demo",
        "title": "Title",
        "duration": 3.25,
        "description": "first\nsecond",
        "requested_downloads": [{"filepath": str(raw)}],
    }
    commands = Mock()
    commands.check_output.return_value = "progress\n" + json.dumps(info)

    def convert(argv: list[str], *, check: bool) -> None:
        assert check and argv[argv.index("-i") + 1] == str(raw)
        assert argv[-5:-1] == ["-ar", "44100", "-ac", "2"]
        Path(argv[-1]).write_bytes(b"converted")

    commands.run.side_effect = convert
    monkeypatch.setattr(add, "subprocess", commands)
    monkeypatch.setattr(add.imageio_ffmpeg, "get_ffmpeg_exe", lambda: "fake-ffmpeg")
    for _ in range(2):
        add.add(URL, tmp_path, "T", "A", "demo", "download")
    commands.check_output.assert_called_once()
    commands.run.assert_called_once()
    assert raw.read_bytes() == b"original"
    assert (tmp_path / "audio.flac").read_bytes() == b"converted"
    assert not (tmp_path / "audio.part.flac").exists()
    assert not (tmp_path / "timeline").exists()
    assert json.loads((tmp_path / "source.json").read_text()) == {
        "url": URL,
        "id": "demo",
        "title": "Title",
        "duration": 3.25,
        "description": "first",
        "uploader": None,
    }


def test_different_source_cannot_replace_existing_song(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = fresh_build_home(tmp_path)
    commands = Mock()
    monkeypatch.setattr(add, "subprocess", commands)
    with pytest.raises(SystemExit, match="already holds another source"):
        add.add(URL + "2", home, "Other", "A", "demo", "build")
    assert commands.mock_calls == []
    assert json.loads((home / "source.json").read_text())["url"] == URL
    assert json.loads((home / "map-v1/song.json").read_text())["title"] == "T"


def test_backing_stage_needs_no_chart_and_keeps_distinct_practice_mixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path
    (home / "source.json").write_text(json.dumps({"url": URL}))
    sf.write(home / "audio.flac", np.full(8000, 0.375), 8000)
    calls = []

    def render(*args: object) -> None:
        calls.append(args[2])
        if args[2] == "recording_timeline":
            folder = Path(str(args[3]))
            folder.mkdir()
            assert args[args.index("--source-url") + 1] == URL
            assert args[args.index("--version") + 1] == "demo"
            (folder / "audio.flac").write_bytes((home / "audio.flac").read_bytes())
            (folder / "manifest.json").write_text("{}")
        else:
            assert args[2:4] == ("stem_analysis", "separate")
            folder = Path(str(args[5]))
            folder.mkdir()
            parts = {"guitar": 0.25, "bass": 0.125}
            for name, gain in parts.items():
                sf.write(folder / f"{name}.flac", np.full(8000, gain), 8000)
            stems = {name: {"path": f"{name}.flac"} for name in parts}
            (folder / "manifest.json").write_text(json.dumps({"stems": stems}))

    monkeypatch.setattr(add, "run", render)
    monkeypatch.setattr(add, "reference", Mock(side_effect=AssertionError("early metadata lookup")))
    for _ in range(2):
        add.add(URL, home, "T", "A", "demo", "backing")
    assert calls == ["recording_timeline", "stem_analysis"]
    entry = home / "map-v1"
    for name, gain in [("full", 0.375), ("backing", 0.125), ("backing-nobass", 0.25)]:
        samples, rate = sf.read(entry / f"{name}.flac")
        assert rate == 8000 and len(samples) == 8000 and np.allclose(samples, gain)
    assert not (home / "anchors.json").exists() and not (entry / "song.json").exists()


def test_add_resumes_at_anchors_then_builds_labeled_map_without_realigning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    starts = [0.5 + 2 * n for n in range(9)]
    audio = click_track(starts) * 0.5
    data = chart(8, 120, ["A"] * 4 + ["B"] * 4)
    home = tmp_path
    entry = home / "map-v1"
    entry.mkdir()
    (home / "stems").mkdir()
    (home / "timeline").mkdir()
    (home / "source.json").write_text(json.dumps({"url": URL}))
    (home / "audio.flac").write_bytes(b"seed")
    sf.write(home / "timeline/audio.flac", np.column_stack((audio, audio)), SR)
    (home / "timeline/manifest.json").write_text("{}")
    sf.write(home / "stems/drums.flac", np.column_stack((audio, audio)), SR)
    sf.write(home / "stems/bass.flac", np.zeros((len(audio), 2)), SR)
    stems = {name: {"path": f"{name}.flac"} for name in ("drums", "bass")}
    (home / "stems/manifest.json").write_text(json.dumps({"stems": stems}))
    (entry / "backing-nobass.flac").write_bytes(b"seed")
    (home / "chart.json").write_text(json.dumps(data))
    (home / "labels.json").write_text(json.dumps({"labels": {"A": "Verse"}}))
    monkeypatch.setattr(add, "reference", lambda *a: {"length": 16.0, "source": "fixture"})
    monkeypatch.setattr(add, "run", Mock(side_effect=AssertionError("unexpected rebuild")))
    add.add(URL, home, "T", "A", "demo", "anchors")
    assert not (entry / "song.json").exists()
    report = json.loads((home / "sync-report.json").read_text())
    assert report["reference_length"] == 16
    assert report["audio_last_sound"] == pytest.approx(16.5, abs=0.01)
    assert report["bass_match"] == 0
    anchors = json.loads((home / "anchors.json").read_text())
    assert [t for _, t in anchors] == pytest.approx([0.5, 16.5], abs=0.03)

    monkeypatch.setattr(add, "sync", Mock(side_effect=AssertionError("recomputed alignment")))
    add.add(URL, home, "T", "A", "demo", "build")
    song = json.loads((entry / "song.json").read_text())
    assert song["labels"] == {"A": "Verse", "B": "B"}
    assert song["end"] == pytest.approx(18.5, abs=0.03)
    result = json.loads((entry / "map.json").read_text())
    assert result["anchors"] == anchors
    assert [row["start"] for row in result["bars"]] == pytest.approx(starts[:-1], abs=0.03)
