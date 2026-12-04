"""Regression tests for live-only beat tracking and immutable prepared clocks."""

import json
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from acoustic.clock_features import RATE, Audio
from acoustic.live_onsets import robust_grid
from acoustic.live_rhythm import Grid, from_events
from acoustic.rhythm import _grid, source_timeline
from arrangement.score.clock import ScoreClock
from recording_timeline.bundle import prepare
from recording_timeline.live_clock import live_grid
from stem_analysis import validate_timeline
from stem_transcription import grid


def fixture() -> tuple[np.ndarray, list[float], list[float]]:
    rng = np.random.default_rng(272)
    spacing = 0.76 + 0.035 * np.sin(np.arange(32) / 3)
    beats = np.cumsum(np.r_[0.3, spacing]).tolist()
    x = rng.normal(0, 0.04, round(RATE * (beats[-1] + 0.4)))
    pulse = np.sin(np.arange(1200) * 2 * np.pi * 80 / RATE) * np.exp(-np.arange(1200) / 250)
    for i, beat in enumerate(beats):
        start = round(beat * RATE)
        x[start : start + len(pulse)] += (0.6 if i % 4 == 2 else 0.25) * pulse
    return x, beats, beats[2::4]


def test_projection_preserves_variable_beats_and_pickup() -> None:
    x, beats, downbeats = fixture()
    result = from_events(x, beats, downbeats, 4)
    assert result is not None
    tempo, measured, _, source, info = result
    assert source == "beat-this"
    assert measured == beats[2:]
    assert info["seconds"] == beats[2]
    assert info["uncertain"] is True
    bars = source_timeline(x, measured, tempo, 4, info, 4)
    assert bars[0]["beats"] == [0.0, *beats[:2]]
    assert bars[1]["beats"] == beats[2:6]
    assert bars[1]["cell_starts"][1] == pytest.approx(beats[2] + (beats[3] - beats[2]) / 4)
    assert bars[-1]["end"] == len(x) / RATE
    for before, after in pairwise(bars):
        assert before["end"] == after["start"]


def test_projection_rejects_missing_and_inconsistent_meter() -> None:
    x, beats, downbeats = fixture()
    assert from_events(x, beats[:3], downbeats, 4) is None
    assert from_events(x, beats, [], 4) is None
    assert from_events(x, beats, beats[::3], 4) is None
    assert from_events(x, [*beats[:4], float("nan"), *beats[5:]], downbeats, 4) is None


@pytest.mark.parametrize("case", ["tone", "silence", "white-noise", "short"])
def test_robust_tracker_does_not_promote_unpulsed_controls(case: str) -> None:
    t = np.arange(RATE * 15) / RATE
    x = {
        "tone": np.sin(2 * np.pi * 440 * t) * 0.1,
        "silence": np.zeros_like(t),
        "white-noise": np.random.default_rng(47).normal(0, 0.1, len(t)),
        "short": np.zeros(RATE),
    }[case]
    assert robust_grid(x, 4) is None


def test_live_recording_routing_preserves_default_and_manual_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x, beats, downbeats = fixture()
    original = tmp_path / "source.wav"
    sf.write(original, x, RATE)
    calls: list[str] = []

    def selected(samples: Audio, source: Path, meter: int, method: str) -> Grid:
        calls.append(method)
        grid = from_events(samples, beats, downbeats, meter)
        assert grid is not None
        return grid

    monkeypatch.setattr("recording_timeline.bundle.live_grid", selected)
    default = prepare(tmp_path / "default", title="Fixture", original=original)
    manual = prepare(
        tmp_path / "manual",
        title="Fixture",
        original=original,
        bpm=82,
        first_downbeat=0.3,
        live_clock="auto",
    )
    live = prepare(tmp_path / "live", title="Fixture", original=original, live_clock="auto")
    assert calls == ["auto"]
    assert default["timeline"]["tempo_source"] != "beat-this"
    assert manual["timeline"]["tempo_source"] == "user"
    assert manual["timeline"]["tempo"] == 82
    assert manual["timeline"]["first_downbeat"]["seconds"] == 0.3
    assert live["timeline"]["tempo_source"] == "beat-this"
    assert default["audio"]["sha256"] == manual["audio"]["sha256"] == live["audio"]["sha256"]
    validate_timeline(live["timeline"], live["audio"]["duration_seconds"])


def test_variable_noisy_pulse_replaces_120_bpm_fallback(tmp_path: Path) -> None:
    x, beats, _ = fixture()
    assert _grid(x, None, 4, None)[3] == "fallback"
    src = tmp_path / "noisy.wav"
    sf.write(src, x, RATE)
    manifest = prepare(tmp_path / "result", title="Noisy pulse", original=src, live_clock="onset")
    timeline = manifest["timeline"]
    assert timeline["tempo_source"] == "live-onset"
    assert timeline["tempo"] == pytest.approx(60 / np.median(np.diff(beats)), abs=3)
    estimated = np.asarray([beat for bar in timeline["bars"] for beat in bar["beats"]])
    assert np.mean([np.min(abs(estimated - b)) < 0.07 for b in beats]) > 0.9
    assert len(set(np.round(np.diff(estimated), 3))) > 3
    validate_timeline(timeline, manifest["audio"]["duration_seconds"])


def test_live_model_explicit_runtime_failure_is_not_silently_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x, _, _ = fixture()
    src = tmp_path / "input.wav"
    sf.write(src, x, RATE)
    monkeypatch.setenv("MCOPY_ASSETS_ROOT", str(tmp_path))
    monkeypatch.setenv("MCOPY_BEAT_PYTHON", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="Beat This requires"):
        prepare(tmp_path / "missing-runtime", title="Example", original=src, live_clock="auto")
    assert not (tmp_path / "missing-runtime").exists()
    monkeypatch.delenv("MCOPY_BEAT_PYTHON")
    new = prepare(tmp_path / "dsp-default", title="Example", original=src, live_clock="auto")
    assert new["timeline"]["tempo_source"] == "live-onset"


@pytest.mark.parametrize(
    ("method", "lead", "tail"),
    [("onset", 5, 0), ("beat-this", 5, 0), ("beat-this", 0, 7)],
)
def test_padded_live_clock_exports_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, lead: int, tail: int
) -> None:
    """The review's five-second lead and seven-second outro must survive both consumers."""
    x, beats, downbeats = fixture()
    padded = np.pad(x, (lead * RATE, tail * RATE))
    original = tmp_path / "padded.wav"
    sf.write(original, padded, RATE)
    observed: list[float] = []

    def track(samples: Audio, source: Path, meter: int, selected: str) -> Grid:
        if method == "beat-this":
            candidate = from_events(
                samples, [t + lead for t in beats], [t + lead for t in downbeats], meter
            )
            assert candidate is not None
        else:
            candidate = live_grid(samples, source, meter, selected)
        observed.extend(candidate[-1]["observed_pickup_beats"])
        observed.extend(candidate[1])
        return candidate

    monkeypatch.setattr("recording_timeline.bundle.live_grid", track)
    bundle = tmp_path / "bundle"
    manifest = prepare(
        bundle, title="Padded live fixture", original=original, steps=4, live_clock=method
    )
    timeline = manifest["timeline"]
    assert timeline["tempo_source"] == ("beat-this" if method == "beat-this" else "live-onset")
    duration = manifest["audio"]["duration_seconds"]
    bars, _, _ = grid(timeline, duration)
    actual = [beat for bar in bars for beat in bar["beats"]]
    assert all(t in actual for t in observed)
    clock = ScoreClock.from_source(
        {"timeline": bars, "beats_per_bar": 4, "steps_per_beat": 4}, len(bars)
    )
    for i, cells in enumerate(clock.cell_lengths):
        for j in range(len(cells)):
            assert clock.microseconds_per_beat(i, j) > 0

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "studio",
            "run",
            str(bundle / "manifest.json"),
            str(tmp_path / "library"),
            "--backend",
            "dsp",
            "--profile",
            "band-live",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    arrangement = Path(json.loads(result.stdout)["arrangement"])
    assert (arrangement / "score.musicxml").is_file()
    assert (arrangement / "score.pdf").is_file()
