"""Synthetic key evidence and rotation invariance checks."""

import hashlib
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import lfilter

from acoustic.analyzer import AudioAnalyzer
from acoustic.arrangement_source import build_source
from acoustic.clock_features import RATE, Audio
from acoustic.key_estimation import (
    KeyEvidence,
    collect_evidence,
    estimate_key,
    key_frames,
    key_scores,
    likely_key,
    rotated_features,
)
from arrangement.score.export import cue_sheet, score_xml
from arrangement.score.playback import tone


def progression(chords: Sequence[tuple[int, ...]], *, semitones: float = 0.0) -> Audio:
    time = np.arange(RATE, dtype=float) / RATE
    return np.concatenate(
        [
            0.09
            * sum(
                (
                    np.sin(2 * np.pi * 440 * 2 ** ((pitch + semitones - 69) / 12) * time)
                    for pitch in chord
                ),
                start=np.zeros(RATE),
            )
            for chord in chords
        ]
    )


MAJOR_C = [
    (48, 60, 64, 67),
    (48, 60, 64, 67),
    (41, 53, 57, 60),
    (43, 55, 59, 62),
    (48, 60, 64, 67),
    (48, 60, 64, 67),
    (50, 62, 65, 69),
    (43, 55, 59, 62),
    (48, 60, 64, 67),
]


@pytest.mark.parametrize("offset", [0.0, 0.23, -0.21])
def test_tuning_aware_chroma_preserves_tonic(offset: float) -> None:
    evidence = collect_evidence(key_frames(progression(MAJOR_C, semitones=offset)))
    assert likely_key(key_scores(evidence, "krumhansl", 0.4, 0.2), evidence) == "C major"
    assert np.argmax(evidence.bass) == 0


@pytest.mark.parametrize("noise", [False, True])
def test_no_tonal_candidate_for_unpitched_audio(noise: bool) -> None:
    x = np.random.default_rng(31).normal(0, 0.08, RATE * 8) if noise else np.zeros(RATE * 8)
    evidence = collect_evidence(key_frames(x))
    assert likely_key(key_scores(evidence), evidence, margin=0.0) is None


def test_ranker_features_are_transposition_equivariant() -> None:
    rng = np.random.default_rng(22)
    e = KeyEvidence(rng.random(12), rng.random(12), rng.random(24), np.zeros(12), 0.5, 10.0)
    shift = 5
    shifted = KeyEvidence(
        np.roll(e.chroma, shift),
        np.roll(e.bass, shift),
        np.roll(e.chords.reshape(2, 12), shift, axis=1).ravel(),
        e.notes,
        e.strength,
        e.duration,
    )
    a = rotated_features(e).reshape(2, 12, 98)
    b = rotated_features(shifted).reshape(2, 12, 98)
    np.testing.assert_allclose(b, np.roll(a, shift, axis=1))


def test_regions_use_source_time_not_whole_song_histogram() -> None:
    x = np.concatenate([progression(MAJOR_C), progression(MAJOR_C, semitones=6.0)])
    frames = key_frames(x)
    first = collect_evidence(frames, start=0.0, end=9.0)
    second = collect_evidence(frames, start=9.0, end=18.0)
    assert likely_key(key_scores(first, "krumhansl", 0.4, 0.2), first) == "C major"
    assert likely_key(key_scores(second, "krumhansl", 0.4, 0.2), second) == "F# major"


MINOR_A = [
    (45, 57, 60, 64),
    (45, 57, 60, 64),
    (41, 53, 57, 60),
    (40, 52, 56, 59),
    (45, 57, 60, 64),
    (50, 62, 65, 69),
    (40, 52, 56, 59),
    (45, 57, 60, 64),
    (45, 57, 60, 64),
]


@pytest.mark.parametrize(
    ("chords", "offset", "key"),
    [(MAJOR_C, 0.0, "C major"), (MAJOR_C, 6.23, "F# major"), (MINOR_A, 0.0, "A minor")],
)
def test_frozen_ranker_key_candidate(
    chords: Sequence[tuple[int, ...]], offset: float, key: str
) -> None:
    assert estimate_key(progression(chords, semitones=offset)) == key


def test_both_source_paths_use_the_same_mix_key(tmp_path: Path) -> None:
    x = progression(MAJOR_C)
    audio = tmp_path / "reference.wav"
    sf.write(audio, x, RATE)
    sha = hashlib.sha256(audio.read_bytes()).hexdigest()
    analyzer = AudioAnalyzer()
    first = analyzer.analyze(audio, tmp_path / "first", bpm=120, backend="dsp")
    second = analyzer.analyze(audio, tmp_path / "second", bpm=160, backend="dsp")
    assert first["key_candidate"] == second["key_candidate"] == "C major"
    assert first["tempo"] == 120 and second["tempo"] == 160
    assert first["mix_sha256"] == second["mix_sha256"] == sha

    key_sections = [{"start_bar": 1, "end_bar": len(first["timeline"])}]
    recording = {
        "title": "Known progression",
        "timeline": {
            "bars": first["timeline"],
            "tempo": first["tempo"],
            "beats_per_bar": 4,
            "steps_per_beat": 2,
            "sections": first["sections"],
            "key_sections": key_sections,
        },
    }
    bundle = {
        "recording_id": "a" * 64,
        "timeline_revision": "b" * 64,
        "source_audio_sha256": sha,
        "frames": len(x),
        "sample_rate": RATE,
        "stem_paths": {},
    }
    source = build_source(tmp_path, recording, audio, bundle, [])
    assert source["key_candidate"] == first["key_candidate"]
    assert source["timeline"] == first["timeline"]
    assert source["key_sections"] == key_sections
    assert source["mix_sha256"] == sha


def percussion(bpm: int, kit: bool = False) -> Audio:
    step = round(RATE * 60 / bpm / 2)
    wave = np.zeros(32 * step)
    for i in range(32):
        for note, level in ((36, 0.5), (38, 0.23), (42, 0.08)):
            hit = i % 4 == 0 if note == 36 else i % 4 == 2 if note == 38 else True
            if not kit:
                hit = note == 36 and i % 2 == 0
            if hit:
                wave[i * step : (i + 1) * step] += level * tone(note, step, "drums")
    return wave


@pytest.mark.parametrize("bpm", [90, 120, 150])
def test_kick_only_does_not_print_key(tmp_path: Path, bpm: int) -> None:
    path = tmp_path / "kick.wav"
    sf.write(path, percussion(bpm), RATE)
    result = AudioAnalyzer().analyze(path, tmp_path / "analysis", backend="dsp")
    assert result["key_candidate"] is None
    assert "Estimated key:" not in cue_sheet(result, [])
    # A non-drum chart in the same arrangement must not inherit a made-up key.
    bars: list[list[list[int]]] = [
        [[] for _ in range(result["beats_per_bar"] * result["steps_per_beat"])]
        for _ in result["timeline"]
    ]
    xml = ET.fromstring(
        score_xml(
            "Kick only", result["tempo"], [({"id": "Keys", "instrument": "keys"}, bars)], [], result
        )
    )
    assert xml.find(".//key") is None


@pytest.mark.parametrize("bpm", [90, 120, 150])
def test_unpitched_kit_has_no_key(bpm: int) -> None:
    assert estimate_key(percussion(bpm, kit=True)) is None


@pytest.mark.parametrize("seed", [13, 31])
def test_low_frequency_noise_has_no_key(seed: int) -> None:
    noise = np.random.default_rng(seed).normal(size=8 * RATE)
    colored = lfilter([1.0], [1.0, -0.995], noise)
    assert estimate_key(np.asarray(0.65 * colored / max(abs(colored)))) is None


def test_pitched_progression_over_drums_keeps_key() -> None:
    x = progression(MAJOR_C)
    drums = np.resize(percussion(120, kit=True), len(x))
    assert estimate_key(x + drums) == "C major"


def test_repeating_kit_does_not_accumulate_a_key() -> None:
    assert estimate_key(np.tile(percussion(90, kit=True), 10)) is None
