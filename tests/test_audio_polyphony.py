import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
from scipy import signal

from acoustic.analyzer import AudioAnalyzer
from acoustic.attribution import ambiguous_bass_bars
from acoustic.features import RATE, Audio
from acoustic.harmonics import spatial_harmonies, vocal_grid
from acoustic.media import EvidenceTrack, decode
from acoustic.note_model import NoteSpan
from acoustic.percussion import percussion_grid
from acoustic.rhythm import _grid
from acoustic.transcription import GridTranscriber


def tone(pitch: int, t: Audio) -> Audio:
    return np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * t)


def test_fast_eighths_and_accented_slow_eighths_keep_their_pulse() -> None:
    for bpm in (78, 145, 211):
        beat = 60 / bpm
        x = np.zeros(round((0.31 + 32 * beat) * RATE))
        t = np.arange(round(0.065 * RATE)) / RATE
        rng = np.random.default_rng(509)
        for i in range(64):
            at = round((0.31 + i * beat / 2) * RATE)
            weight = 0.30 if i % 8 == 0 else 0.14 if i % 2 == 0 else 0.035
            x[at : at + len(t)] = (
                weight * tone(43 + (i % 3) * 2, t) + rng.normal(0.0, 0.008, len(t))
            ) * np.exp(-45 * t)
        tempo, _, _, _, downbeat = _grid(x, None, 4, None)
        assert abs(tempo - bpm) < 1
        assert abs(downbeat["seconds"] - 0.31) < 0.04


def test_strong_overtones_keep_alternating_vocal_notes() -> None:
    t = np.arange(round(0.24 * RATE)) / RATE
    expected = [67, 65, 67, 65]
    x = np.concatenate(
        [
            0.04 * tone(p, t)
            + 0.14 * tone(p + 12, t)
            + 0.12 * np.sin(2 * np.pi * 3 * (440 * 2 ** ((p - 69) / 12)) * t)
            + 0.16 * tone(p + 24, t)
            for p in expected
        ]
    )
    starts = [i * len(t) / RATE for i in range(4)]
    voices = vocal_grid(x, starts, len(x) / RATE)
    assert [v[0] for v in voices.values()] == [[p] for p in expected]


def test_stereo_octave_requires_independent_spatial_evidence() -> None:
    t = np.arange(RATE * 2) / RATE
    phase = 2 * np.pi * np.cumsum(396.0 * (1 + 0.009 * np.sin(2 * np.pi * 5.2 * t))) / RATE
    upper = 0.11 * np.sin(phase) + 0.05 * np.sin(2 * phase)
    lower = 0.15 * tone(55, t) + 0.025 * tone(67, t)
    starts = list(np.arange(0, 2, 0.125))
    mid, side = lower + 0.3 * upper, upper
    voices = vocal_grid(mid, starts, 2)
    assert sum(v[:2] == (55, 67) for v in spatial_harmonies(mid, side, voices, 2).values()) >= 5
    mono = lower + 0.14 * tone(67, t)
    left = mono
    for right in (
        0.12 * mono,
        np.r_[np.zeros(430), mono[:-430]],
        0.5 * mono + 0.3 * np.r_[np.zeros(300), mono[:-300]],
    ):
        mid, side = 0.5 * (left + right), 0.5 * (left - right)
        assert not spatial_harmonies(mid, side, vocal_grid(mid, starts, 2), 2)


def test_overlapping_drum_transients_and_sustained_hat_tail() -> None:
    x = np.zeros(RATE)
    t = np.arange(round(0.12 * RATE)) / RATE
    rng = np.random.default_rng(82)
    hat = signal.sosfilt(
        signal.butter(4, 4800, fs=RATE, btype="high", output="sos"), rng.normal(0.0, 1.0, len(t))
    )
    for start in (0.0, 0.25, 0.50):
        i = round(start * RATE)
        x[i : i + len(t)] += 0.07 * hat * np.exp(-t * 32)
        if start != 0.25:
            x[i : i + len(t)] += 0.35 * np.sin(2 * np.pi * 60 * t) * np.exp(-t * 35)
    hits = percussion_grid(x, list(np.arange(0, 1, 0.125)))
    assert set(hits[0.0]) == set(hits[0.5]) == {36, 42}
    assert hits[0.25] == [42]
    assert not hits[0.75]


def test_accompaniment_overlap_needs_independent_bass_evidence() -> None:
    t = np.arange(RATE * 2) / RATE
    bass = 0.1 * tone(39, t)
    other = bass + 0.12 * tone(67, t)
    bars = [{"bar": i + 1, "start": float(i), "end": float(i + 1)} for i in range(2)]
    quiet = np.zeros_like(t)
    assert set(ambiguous_bass_bars(bass, other, quiet, bars)) == {1, 2}
    assert not ambiguous_bass_bars(bass, 0.12 * tone(67, t), quiet, bars)
    assert not ambiguous_bass_bars(bass, other, 0.12 * tone(44, t), bars)


def test_bass_octave_competitor_preserves_non_octave_model_notes() -> None:
    class Model:
        def predict(self, x: Audio) -> list[NoteSpan]:
            return [NoteSpan(n, 0, 1, score) for n, score in [(40, 0.82), (47, 0.76), (52, 0.45)]]

    t = np.arange(RATE) / RATE
    bass = 0.3 * tone(40, t) + 0.09 * tone(47, t) + 0.06 * tone(52, t)
    timeline = [{"bar": 1, "start": 0.0, "end": 1.0, "beats": [0.0], "cell_starts": [0.0, 0.5]}]
    track = GridTranscriber(Model()).transcribe("bass", "user_supplied", bass, timeline, 1)
    assert track["events"][0]["pitches"] == [40, 47]
    assert track["events"][0]["confidence"] == 0.79
    assert len(track["model_notes"]) == 3


def test_low_stem_requires_mix_contrast_and_custom_signature_survives(tmp_path: Path) -> None:
    class OriginalSignature(GridTranscriber):
        def transcribe(
            self,
            name: str,
            origin: str,
            x: Audio,
            timeline: list[dict[str, Any]],
            beats_per_bar: int,
            steps_per_beat: int = 2,
        ) -> dict[str, Any]:
            return super().transcribe(name, origin, x, timeline, beats_per_bar, steps_per_beat)

    t = np.arange(RATE * 2) / RATE
    quiet = tone(55, t) * 0.0012
    source = tmp_path / "source.wav"
    stem = tmp_path / "guitar.wav"
    sf.write(stem, quiet, RATE)
    sf.write(source, quiet + 0.4 * tone(59, t), RATE)
    supplied = AudioAnalyzer().analyze(
        source,
        tmp_path / "supplied",
        bpm=120,
        first_downbeat=0,
        stems={"guitar": stem},
        backend="dsp",
    )
    assert supplied["tracks"][0]["events"][0]["pitches"] == [55]
    legacy = AudioAnalyzer(transcriber=OriginalSignature()).analyze(
        source,
        tmp_path / "legacy",
        bpm=120,
        first_downbeat=0,
        stems={"guitar": stem},
        backend="dsp",
    )
    assert legacy["tracks"][0]["events"]

    class Estimate:
        def extract(self, mix: Path, folder: Path) -> list[EvidenceTrack]:
            dest = folder / "estimate.wav"
            dest.write_bytes(stem.read_bytes())
            return [EvidenceTrack("guitar", dest, "demucs_test_estimate")]

    estimated = AudioAnalyzer(separator=Estimate()).analyze(
        source, tmp_path / "estimated", bpm=120, first_downbeat=0, backend="dsp"
    )
    p = estimated["phrases"][0]
    assert not estimated["tracks"][0]["events"] and set(p["cell_states"]) == {"unknown"}
    from allocation import source_rests

    assert source_rests([p])["guitar"] == set(range(8))


def test_numbered_sources_keep_family_transcription_and_original_label() -> None:
    class Model:
        def predict(self, x: Audio) -> list[NoteSpan]:
            return [NoteSpan(60, 0.0, 1.0, 0.71)]

    timeline = [{"bar": 1, "start": 0.0, "end": 1.0, "beats": [0.0], "cell_starts": [0.0, 0.5]}]
    x = 0.1 * tone(60, np.arange(RATE) / RATE)
    worker = GridTranscriber(Model())
    for label in ("guitar_1", "guitar_2"):
        guitar = worker.transcribe(label, "user_supplied", x, timeline, 1)
        phrase = guitar["phrases"][0]
        assert phrase["instrument"] == label and phrase["role"] == "pulse"
        assert guitar["model_notes"] and guitar["events"][0]["pitches"] == [60]
    for label, role in [("vocals_2", "melody"), ("backing_vocals_2", "backing")]:
        vocal = worker.transcribe(label, "user_supplied", x, timeline, 1)
        assert vocal["phrases"][0]["role"] == role and vocal["phrases"][0]["instrument"] == label
        assert vocal["events"][0]["method"] == "vocal_harmonic_series"


@pytest.mark.parametrize("channels", [1, 2, 6])
def test_compressed_vocal_side_requires_native_stereo(tmp_path: Path, channels: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is required for AAC fallback")
    t = np.arange(RATE) / RATE
    wave = tmp_path / "source.wav"
    aac = tmp_path / "source.m4a"
    raw = np.column_stack([0.12 * tone(55 + i * 7, t) for i in range(channels)])
    sf.write(wave, raw, RATE)
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(wave),
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            str(aac),
        ],
        check=True,
    )
    original = decode(wave, side=True)
    compressed = decode(aac, side=True)
    assert 0.95 * RATE <= len(compressed) <= 1.1 * RATE
    assert np.linalg.norm(decode(aac)) > 1.0
    if channels == 2:
        flac = tmp_path / "source.flac"
        sf.write(flac, sf.read(wave, dtype="int16")[0], RATE, subtype="PCM_16")
        assert np.array_equal(decode(flac, side=True), original)
        assert np.corrcoef(original[: RATE // 2], compressed[: RATE // 2])[0, 1] > 0.95
    else:
        assert not np.any(original) and not np.any(compressed)
