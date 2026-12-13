import hashlib
import json
import math
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray

from acoustic.analyzer import AudioAnalyzer
from acoustic.media import AudioStageError

RATE = 22050
Wave = NDArray[np.float64]


def sine(rate: int, seconds: float, hz: float = 440) -> Wave:
    return np.sin(2 * np.pi * hz * np.arange(round(rate * seconds)) / rate)


def check_source(path: Path, source: Path) -> dict[str, Any]:
    doc = json.loads(source.read_text())
    json.dumps(doc, allow_nan=False)
    info = sf.info(path)
    assert doc["mix_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (source.parent / doc["mix_path"]).read_bytes() == path.read_bytes()
    assert doc["analysis_sample_rate"] == RATE
    duration = doc["duration_seconds"]
    assert duration == pytest.approx(info.frames / info.samplerate, abs=1 / RATE)
    assert 0 <= doc["first_downbeat"]["seconds"] < duration
    assert 0 <= doc["first_downbeat"]["confidence"] <= 1
    assert doc["tracks"] and doc["timeline"]
    bars = doc["timeline"]
    end = 0.0
    for bar in bars:
        assert bar["start"] == end
        end = bar["end"]
        for points in (bar["beats"], bar["cell_starts"]):
            assert points[0] == bar["start"]
            assert all(a < b for a, b in pairwise([*points, end]))
    assert end == duration
    for track in doc["tracks"]:
        assert len(track["bar_rms_dbfs"]) == len(bars)
        for event in track["events"]:
            assert 0 <= event["start"] < event["end"] <= duration + 0.0001
            assert 0 <= event["confidence"] <= 1
    return doc


def analyze(path: Path, **options: Any) -> dict[str, Any]:
    output = path.parent / "evidence"
    doc = AudioAnalyzer().analyze(path, output, backend="dsp", **options)
    assert doc == check_source(path, output / "source.json")
    return doc


@pytest.mark.parametrize("kind", ["silent", "minus90dbfs", "dc", "click", "noise", "antiphase"])
def test_no_pitched_claims(tmp_path: Path, kind: str) -> None:
    wave = np.zeros(4 * RATE)
    if kind == "minus90dbfs":
        wave = math.sqrt(2) * 10 ** (-90 / 20) * sine(RATE, 4)
    elif kind == "dc":
        wave.fill(0.5)
    elif kind == "click":
        wave[RATE] = 1
    elif kind == "noise":
        wave = np.random.default_rng(11).normal(0, 0.12, len(wave))
    elif kind == "antiphase":
        tone = 0.5 * sine(RATE, 4)
        wave = np.column_stack((tone, -tone))
    path = tmp_path / "control.wav"
    sf.write(path, wave, RATE, subtype="FLOAT")
    doc = analyze(path)
    assert doc["key_candidate"] is None
    assert not doc["local_key_candidates"]
    assert not doc["chord_candidates"]
    assert not doc["ensemble_chord_candidates"]
    assert not doc["tracks"][0]["events"]
    assert all(p["confidence"] == 0 for p in doc["phrases"])
    assert doc["first_downbeat"]["uncertain"]
    if kind in {"silent", "minus90dbfs", "antiphase"}:
        assert doc["tempo_source"] == "fallback"
        assert doc["first_downbeat"]["confidence"] == 0


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="A short DC recording's boundaries are labeled an onset-derived tempo",
)
@pytest.mark.parametrize("frames", [RATE // 2, RATE])
def test_constant_dc_has_no_rhythmic_evidence(tmp_path: Path, frames: int) -> None:
    path = tmp_path / "constant.wav"
    sf.write(path, np.full(frames, 0.25), RATE, subtype="PCM_16")
    doc = AudioAnalyzer().analyze(path, tmp_path / "out", backend="dsp")
    assert doc["tempo_source"] == "fallback"


@pytest.mark.parametrize("seconds", [0.05, 0.5, 1.0, 60.0])
def test_tone_duration_and_tail(tmp_path: Path, seconds: float) -> None:
    path = tmp_path / "tone.wav"
    sf.write(path, 0.25 * sine(44100, seconds), 44100, subtype="PCM_16")
    doc = analyze(path)
    assert doc["tracks"][0]["events"][-1]["end"] == pytest.approx(seconds, abs=0.0001)
    assert doc["sections"][-1]["end"] == doc["duration_seconds"]


def test_hard_clipping_keeps_signal_and_clock(tmp_path: Path) -> None:
    path = tmp_path / "clipped.wav"
    sf.write(path, np.clip(8 * sine(RATE, 4), -1, 1), RATE, subtype="FLOAT")
    track = analyze(path)["tracks"][0]
    assert -1 < track["bar_rms_dbfs"][0] <= 0
    assert track["events"]


@pytest.mark.parametrize(
    "rate,channels,subtype,suffix",
    [
        (22050, 1, "PCM_16", "wav"),
        (44100, 2, "PCM_24", "wav"),
        (48000, 3, "FLOAT", "wav"),
        (96000, 6, "PCM_24", "flac"),
    ],
)
def test_last_channel_survives_downmix(
    tmp_path: Path, rate: int, channels: int, subtype: str, suffix: str
) -> None:
    wave = np.zeros((rate, channels))
    wave[:, -1] = 0.5 * sine(rate, 1)
    path = tmp_path / f"last.{suffix}"
    sf.write(path, wave, rate, subtype=subtype)
    doc = analyze(path, bpm=120, first_downbeat=0)
    expected = 20 * math.log10(0.5 / (channels * math.sqrt(2)))
    assert doc["tracks"][0]["bar_rms_dbfs"] == pytest.approx([expected], abs=0.05)


@pytest.mark.parametrize("sample", [math.nan, math.inf, -math.inf])
def test_bad_final_channel_is_rejected_before_publication(tmp_path: Path, sample: float) -> None:
    path = tmp_path / "invalid.wav"
    wave = np.zeros((48000, 3))
    wave[-1, -1] = sample
    sf.write(path, wave, 48000, subtype="FLOAT")
    with pytest.raises(AudioStageError, match="nonfinite") as exc:
        AudioAnalyzer().analyze(path, tmp_path / "result", backend="dsp")
    assert exc.value.stage == "decode"
    assert not (tmp_path / "result" / "source.json").exists()


def clicks(bpm: int, beats: int, denominator: int) -> Wave:
    spacing = round(48000 * 60 / bpm * 4 / denominator)
    wave = np.zeros(4 * beats * spacing)
    wave[::spacing] = 0.3
    wave[:: beats * spacing] = 0.9
    return wave


@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("bpm,beats", [(40, 4), (240, 4), (120, 3)])
def test_accented_clicks(tmp_path: Path, bpm: int, beats: int, declared: bool) -> None:
    path = tmp_path / "clicks.wav"
    sf.write(path, clicks(bpm, beats, 4), 48000)
    doc = analyze(
        path,
        bpm=bpm if declared else None,
        beats_per_bar=beats,
        first_downbeat=0 if declared else None,
    )
    assert doc["key_candidate"] is None
    if declared:
        assert doc["tempo_source"] == "user"
        assert doc["tempo"] == bpm
        assert [len(bar["beats"]) for bar in doc["timeline"]] == [beats] * 4
    else:
        assert doc["tempo_source"] in {"onset", "fallback"}
        assert 4 <= doc["tempo"] <= 300


def test_key_change_keeps_evidence_on_both_sides(tmp_path: Path) -> None:
    chords = [(48, 52, 55), (53, 57, 60), (55, 59, 62), (48, 52, 55)]
    wave = np.concatenate(
        [
            np.sum(
                [0.15 * sine(RATE, 1, 440 * 2 ** ((n + shift - 69) / 12)) for n in chord], axis=0
            )
            for shift in (0, 6)
            for chord in chords
        ]
    )
    path = tmp_path / "modulation.flac"
    sf.write(path, wave, RATE, subtype="PCM_24")
    doc = analyze(path, bpm=120, first_downbeat=0)
    candidates = doc["chord_candidates"]
    before = {c["symbol"] for c in candidates if c["end"] <= 4}
    after = {c["symbol"] for c in candidates if c["start"] >= 4}
    assert before and after and before != after


def studio_run(path: Path, backend: str) -> subprocess.CompletedProcess[str]:
    args = [sys.executable, "-m", "studio", "run", str(path), str(path.parent / "library")]
    if backend == "auto":
        args.extend(["--stem", f"drums={path}"])
    return subprocess.run(
        [*args, "--backend", backend],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )


def test_cli_rejects_nonfinite_without_a_report(tmp_path: Path) -> None:
    path = tmp_path / "bad.wav"
    sf.write(path, np.full(RATE, math.nan), RATE, subtype="FLOAT")
    run = studio_run(path, "dsp")
    assert run.returncode == 1
    assert "decode" in run.stderr and "nonfinite" in run.stderr
    assert not run.stdout.strip()
    assert not list((tmp_path / "library").rglob("source.json"))


@pytest.mark.parametrize("backend", ["dsp", "auto"])
def test_studio_run_seven_eight_clicks(tmp_path: Path, backend: str) -> None:
    path = tmp_path / "seven-eight.wav"
    sf.write(path, clicks(120, 7, 8), 48000, subtype="PCM_24")
    run = studio_run(path, backend)
    assert run.returncode == 0, run.stderr
    artifacts = json.loads(run.stdout)
    doc = check_source(path, Path(artifacts["source"]))
    assert doc["requested_backend"] == backend
    assert doc["key_candidate"] is None
    assert doc["tracks"][0]["origin"] == (
        "user_supplied" if backend == "auto" else "unseparated_mix"
    )
    assert (Path(artifacts["arrangement"]) / "score.musicxml").is_file()
