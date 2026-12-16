import json
import os
import runpy
import sys
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from improv import add, live
from improv.live import repair
from tests.test_improv_add import URL, chart, fresh_build_home, touch

SR = 44100
NAMES = {0: "C", 5: "F", 7: "G", 2: "D"}
ROOTS = list(NAMES)
HZ = {pc: 440 * 2 ** ((36 + pc - 69) / 12) for pc in range(12)}


def pair(i: int) -> tuple[int, int]:
    return ROOTS[i % 4], ROOTS[(i + 2) % 4]


def bar_chart(bars: int, sections: list[str] | None = None) -> dict:
    data = chart(bars, 60.0, sections or ["A"] * bars)
    for i, b in enumerate(data["bars"]):
        b["chords"] = [[NAMES[pc], at] for pc, at in zip(pair(i), (1, 2))]
    return data


def bass_audio(starts: list[float], meters: dict[int, int] | None = None) -> np.ndarray:
    out = np.zeros(int((starts[-1] + 1) * SR))
    for i, (a, b) in enumerate(pairwise(starts)):
        mid = a + (b - a) / (meters or {}).get(i, 4)
        for (x, y), pc in zip(((a, mid), (mid, b)), pair(i)):
            j, k = int(x * SR), int(y * SR)
            out[j:k] = np.sin(2 * np.pi * HZ[pc] * np.arange(k - j) / SR)
    return out


def grid(monkeypatch: pytest.MonkeyPatch, beats: list[float]) -> None:
    found: tuple = (60.0, beats, [], "x", {"observed_pickup_beats": []})
    monkeypatch.setattr(live, "robust_grid", lambda x, meter: found)


def run(
    beats: list[float],
    starts: list[float],
    data: dict,
    monkeypatch: pytest.MonkeyPatch,
    meters: dict[int, int] | None = None,
) -> tuple[list, dict]:
    grid(monkeypatch, beats)
    return live.live(np.zeros(SR), bass_audio(starts, meters), SR, data)


def steady(count: int) -> list[float]:
    return [1.0 + n for n in range(count)]


def test_live_follows_tempo_ramp_and_pickup() -> None:
    gaps = 60 / np.linspace(76, 84, 98)
    beats = np.concatenate([[0.5], 0.5 + np.cumsum(gaps)])
    rng = np.random.default_rng(1)
    t = np.arange(int(0.06 * SR)) / SR
    kick = np.sin(2 * np.pi * 70 * t) * np.exp(-t * 50)
    snare = rng.standard_normal(len(t)) * np.exp(-t * 60)
    mix = np.zeros(int((beats[-1] + 2) * SR))
    for n, b in enumerate(beats):
        i = int(b * SR)
        mix[i : i + len(t)] += kick if n % 2 == 0 else snare * 0.6
    starts = beats[2 : 2 + 4 * 24 + 1 : 4].tolist()
    anchors, report = live.live(mix, bass_audio(starts), SR, bar_chart(24))
    assert len(anchors) == 25 and report["method"] == "live"
    assert max(abs(a[1] - s) for a, s in zip(anchors, starts)) < 0.07


def test_extra_and_slipped_beats_are_repaired(monkeypatch: pytest.MonkeyPatch) -> None:
    starts = [1.0 + 4.0 * n for n in range(17)]
    extra = steady(65)
    extra.insert(21, extra[20] + 0.5)
    anchors, report = run(extra, starts, bar_chart(16), monkeypatch)
    assert [t for _, t in anchors] == pytest.approx(starts, abs=0.001)
    assert report["repaired"] == [[21.0, 22.0, 3, 2]]
    slipped = steady(65)
    slipped[21] += 0.5
    anchors, report = run(slipped, starts, bar_chart(16), monkeypatch)
    assert [t for _, t in anchors] == pytest.approx(starts, abs=0.001)
    assert report["repaired"] == [[21.0, 23.0, 3, 3]]


def test_late_section_start_is_recovered_by_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    starts = [1.0 + 4.0 * n for n in range(8)] + [2.0 + 4.0 * n for n in range(8, 17)]
    data = bar_chart(16, ["A"] * 8 + ["B"] * 8)
    anchors, report = run(steady(70), starts, data, monkeypatch)
    assert [t for _, t in anchors] == pytest.approx(starts, abs=0.001)
    assert [s["offset"] for s in report["sections"]] == [0, 1]
    assert report["first_beat"] == 0 and report["repaired"] == []


def test_offset_ties_pick_the_smallest_shift(monkeypatch: pytest.MonkeyPatch) -> None:
    grid(monkeypatch, steady(70))
    data = bar_chart(16, ["A"] * 8 + ["B"] * 8)
    anchors, report = live.live(np.zeros(SR), np.zeros(70 * SR), SR, data)
    assert [s["offset"] for s in report["sections"]] == [0, 0]
    assert report["bass_match"] == 0 and anchors[8] == [9, 33.0]


def test_mixed_meter_bar_steps_by_its_beats(monkeypatch: pytest.MonkeyPatch) -> None:
    data = bar_chart(8)
    data["bars"][3]["meter"] = 3
    starts = [1.0, 5.0, 9.0, 13.0, 16.0, 20.0, 24.0, 28.0, 32.0]
    anchors, _ = run(steady(70), starts, data, monkeypatch, {3: 3})
    assert [t for _, t in anchors] == pytest.approx(starts, abs=0.001)


def test_beats_ending_early_are_extrapolated(monkeypatch: pytest.MonkeyPatch) -> None:
    starts = [1.0 + 4.0 * n for n in range(17)]
    anchors, report = run(steady(41), starts, bar_chart(16), monkeypatch)
    assert [t for _, t in anchors] == pytest.approx(starts, abs=0.001)
    assert report["beats"] == 41 and report["tempo"] == 60.0


def test_no_beat_grid_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live, "robust_grid", lambda x, meter: None)
    with pytest.raises(SystemExit, match="no beat grid"):
        live.live(np.zeros(SR), np.zeros(SR), SR, bar_chart(2))


def test_repair_leaves_a_clean_grid_alone() -> None:
    beats, fixed = repair(np.array(steady(30)))
    assert beats.tolist() == steady(30) and fixed == []


def aligned_home(tmp_path: Path) -> Path:
    home = fresh_build_home(tmp_path)
    touch(home / "chart.json", 50, json.dumps(chart(2, 120.0, ["A", "A"])))
    stems = {name: {"path": f"{name}.flac"} for name in ("drums", "bass")}
    touch(home / "stems/manifest.json", 70, json.dumps({"stems": stems}))
    for name in ("drums", "bass"):
        sf.write(home / f"stems/{name}.flac", np.zeros(800), 8000)
    sf.write(home / "timeline/audio.flac", np.zeros(800), 8000)
    touch(home / "anchors.json", 50, json.dumps([[1, 0.0], [3, 4.0]]))
    for f in home.rglob("*"):
        if f.is_file() and f.name != "anchors.json":
            os.utime(f, (1_600_000_000, 1_600_000_000))
    return home


def fakes(monkeypatch: pytest.MonkeyPatch, home: Path) -> tuple[Mock, Mock]:
    def fake(method: str) -> Mock:
        def make(*args: object) -> tuple[list, dict]:
            return [[1, 0.0], [3, 4.0]], {"method": method} if method == "live" else {}

        return Mock(side_effect=make)

    studio, tracked = fake("sync"), fake("live")
    monkeypatch.setattr(add, "sync", studio)
    monkeypatch.setattr(add, "follow", tracked)
    monkeypatch.setattr(add, "reference", lambda *a: None)
    return studio, tracked


def test_add_uses_live_only_when_asked_and_keeps_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = aligned_home(tmp_path)
    studio, tracked = fakes(monkeypatch, home)
    add.add(URL, home, "T", "A", "official audio", "anchors")
    assert studio.call_count == 0 and tracked.call_count == 0
    os.utime(home / "anchors.json", (0, 0))
    add.add(URL, home, "T", "A", "official audio", "anchors")
    assert studio.call_count == 1 and tracked.call_count == 0
    add.add(URL, home, "T", "A", "official audio", "anchors", live=True)
    assert studio.call_count == 1 and tracked.call_count == 1
    assert json.loads((home / "sync-report.json").read_text())["method"] == "live"
    add.add(URL, home, "T", "A", "official audio", "anchors")
    assert studio.call_count == 1 and tracked.call_count == 1
    os.utime(home / "anchors.json", (0, 0))
    add.add(URL, home, "T", "A", "official audio", "anchors")
    assert studio.call_count == 1 and tracked.call_count == 2


def test_live_flag_reaches_add(monkeypatch: pytest.MonkeyPatch) -> None:
    started = Mock()
    monkeypatch.setattr(add, "add", started)
    argv = ["improv", "add", URL, "--slug", "s", "--title", "t", "--artist", "a"]
    for extra, expected in (([], False), (["--live"], True)):
        monkeypatch.setattr(sys, "argv", argv + extra)
        with pytest.raises(SystemExit):
            runpy.run_module("improv", run_name="__main__")
        assert started.call_args.args[-1] is expected
