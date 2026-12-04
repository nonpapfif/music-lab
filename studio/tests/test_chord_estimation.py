import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from acoustic.analyzer import AudioAnalyzer
from acoustic.arrangement_source import build_source
from acoustic.chord_estimation import (
    SYMBOLS,
    ChordSettings,
    HarmonyAudio,
    apply_chord_path,
    apply_spectral_harmony,
    decode_chords,
    key_prior,
    model_logits,
    rotated_features,
    viterbi,
)
from acoustic.features import RATE, Audio
from acoustic.harmony_map import apply_harmony_map
from acoustic.transcription import GridTranscriber
from arrangement.score.clock import ScoreClock
from arrangement.score.markings import ScoreMarkings


def tone(pitches: list[int], seconds: float = 2) -> Audio:
    time = np.arange(round(seconds * RATE)) / RATE
    return np.asarray(
        sum(0.15 * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * time) for p in pitches),
        dtype=np.float64,
    )


def test_seventh_evidence_and_key_spelling() -> None:
    source: dict[str, Any] = {
        "tempo": 120,
        "beats_per_bar": 4,
        "steps_per_beat": 2,
        "key_candidate": "Gb major",
        "timeline": [
            {"bar": 1, "start": 0.0, "end": 2.0, "cell_starts": [s / 4 for s in range(8)]}
        ],
    }
    audio = tone([54, 58, 61, 65])
    chroma, bass, strength = HarmonyAudio(audio).features(np.arange(9) / 4)
    path = decode_chords(
        chroma,
        bass,
        strength,
        source["key_candidate"],
        ChordSettings(bass_weight=0, key_weight=0.12, seventh_bias=-0.02),
    )
    assert all(SYMBOLS[i] == "F#maj7" for i in path)
    apply_chord_path(source, path, chroma)
    markings = ScoreMarkings(source, ScoreClock.from_source(source, 1))
    assert markings.chords[1][0].symbol == "Gbmaj7"
    assert markings.chords[1][0].estimated


def test_viterbi_resists_one_cell_outlier_but_preserves_sustained_change() -> None:
    emissions = np.array([[1, 0], [1, 0], [0.9, 1], [1, 0], [0, 1], [0, 1]])
    assert viterbi(emissions, 0).tolist() == [0, 0, 1, 0, 1, 1]
    assert viterbi(emissions, 0.2).tolist() == [0, 0, 0, 0, 1, 1]


def test_transposition_equivariance() -> None:
    generator = np.random.default_rng(23)
    chroma, bass = generator.random((2, 12)), generator.random((2, 12))
    weights = generator.random((9, 25))
    logits = model_logits(rotated_features(chroma, bass), weights).reshape(2, 9, 12)
    shifted = model_logits(
        rotated_features(np.roll(chroma, 5, axis=1), np.roll(bass, 5, axis=1)), weights
    )
    np.testing.assert_allclose(shifted.reshape(2, 9, 12), np.roll(logits, 5, axis=2))
    assert key_prior("C major")[SYMBOLS.index("C")] > key_prior("C major")[SYMBOLS.index("F#")]


@pytest.mark.parametrize("kind", ["silence", "sine", "saw", "kick", "kit"])
def test_no_new_chords_on_nonpolyphonic_controls(kind: str) -> None:
    from tests.test_key_estimation import percussion

    time = np.arange(RATE * 2) / RATE
    if kind == "silence":
        audio = np.zeros_like(time)
    elif kind == "sine":
        audio = tone([45])
    elif kind == "saw":
        audio = np.asarray(
            sum(0.25 / h * np.sin(2 * np.pi * 110 * h * time) for h in range(1, 18)),
            dtype=np.float64,
        )
    else:
        audio = percussion(120, kit=kind == "kit")
    clock = np.arange(0, len(audio) / RATE + 1e-8, 0.25)
    chroma, bass, strength = HarmonyAudio(audio).features(clock)
    path = decode_chords(chroma, bass, strength, None, ChordSettings())
    assert all(path == len(SYMBOLS))


def test_separate_bass_evidence_excludes_drums() -> None:
    guitar = tone([60, 64, 67, 71])
    bass = tone([36])
    drums = tone([45, 48, 51])
    evidence = HarmonyAudio(guitar + bass + drums)
    evidence.add("guitar", guitar)
    evidence.add("bass", bass)
    evidence.add("drums", drums)
    chroma, low, _ = evidence.features(np.arange(9) / 4)
    assert np.all(low.argmax(axis=1) == 0)
    assert np.mean(chroma[:, 9]) < 0.05


@pytest.mark.parametrize("family", ["strings", "brass", "woodwind"])
def test_named_orchestral_stems_contribute_to_harmony_like_keys(family: str) -> None:
    harmonic = tone([60, 64, 67, 71])
    bass = tone([36])
    drums = tone([45, 48, 51])
    mix = harmonic + bass + drums
    expected = HarmonyAudio(mix)
    actual = HarmonyAudio(mix)
    for evidence, name in ((expected, "keys"), (actual, family)):
        evidence.add(name, harmonic)
        evidence.add("bass", bass)
        evidence.add("drums", drums)
    assert actual.pitched_stems == 2
    np.testing.assert_array_equal(actual.harmonic, expected.harmonic)
    for old, new in zip(
        expected.features(np.arange(9) / 4), actual.features(np.arange(9) / 4), strict=True
    ):
        np.testing.assert_array_equal(old, new)


@pytest.mark.parametrize("family", ["bass", "guitar", "strings", "brass", "woodwind", "keys"])
@pytest.mark.parametrize("empty", [False, True])
def test_inactive_stems_do_not_change_harmonic_route(family: str, empty: bool) -> None:
    guitar = tone([60, 64, 67, 71])
    expected = HarmonyAudio(guitar)
    actual = HarmonyAudio(guitar)
    expected.add("guitar", guitar)
    actual.add("guitar", guitar)
    actual.add(family, np.zeros(0 if empty else len(guitar)))
    assert actual.pitched_stems == expected.pitched_stems == 1
    assert actual.has_harmonic and not actual.has_bass
    for old, new in zip(
        expected.features(np.arange(9) / 4), actual.features(np.arange(9) / 4), strict=True
    ):
        np.testing.assert_array_equal(old, new)


@pytest.mark.parametrize("family", ["strings", "brass"])
def test_auto_silent_orchestral_stem_retains_guitar_chords(tmp_path: Path, family: str) -> None:
    guitar = tmp_path / "guitar.wav"
    silent = tmp_path / "silent.wav"
    sf.write(guitar, tone([60, 64, 67, 71]), RATE, subtype="FLOAT")
    sf.write(silent, np.zeros(RATE * 2), RATE, subtype="FLOAT")
    sources = [
        AudioAnalyzer(transcriber=GridTranscriber()).analyze(
            guitar,
            tmp_path / suffix,
            backend="auto",
            bpm=120,
            first_downbeat=0,
            steps_per_beat=4,
            stems=stems,
        )
        for suffix, stems in (
            ("control", {"guitar": guitar}),
            ("inactive", {"guitar": guitar, family: silent}),
        )
    ]
    control, inactive = sources
    assert control["ensemble_chord_candidates"][0]["symbol"] == "Cmaj7"
    assert inactive["ensemble_chord_candidates"] == control["ensemble_chord_candidates"]
    assert inactive["tracks"][0]["sha256"] == control["tracks"][0]["sha256"]
    assert not inactive["tracks"][1]["events"]
    marks = [
        ScoreMarkings(source, ScoreClock.from_source(source, len(source["timeline"]))).chords
        for source in sources
    ]
    assert marks[0] == marks[1]


def test_unsupported_bars_keep_legacy_candidates() -> None:
    old = {"bar": 2, "step": 0, "through_bar": 2, "symbol": "Cm"}
    source: dict[str, Any] = {
        "timeline": [{"bar": 1, "cell_starts": [0, 1]}, {"bar": 2, "cell_starts": [2, 3]}],
        "ensemble_chord_candidates": [old],
    }
    apply_chord_path(source, np.array([0, 0, len(SYMBOLS), len(SYMBOLS)]), np.ones((4, 12)) / 12)
    assert [x["symbol"] for x in source["ensemble_chord_candidates"]] == ["C", "Cm"]
    assert source["ensemble_chord_candidates"][1] == old


@pytest.mark.parametrize("replacement", ["G", "Am"])
def test_pickup_same_onset_replaced_or_retained_without_duplicate(replacement: str) -> None:
    old = {"bar": 1, "step": 1, "through_bar": 2, "symbol": "G/D"}
    source: dict[str, Any] = {
        "timeline": [{"bar": 1, "cell_starts": [0, 1]}, {"bar": 2, "cell_starts": [2, 3]}],
        "ensemble_chord_candidates": [old],
    }
    path = np.array([SYMBOLS.index("C"), SYMBOLS.index(replacement)] + [len(SYMBOLS)] * 2)
    apply_chord_path(source, path, np.ones((4, 12)) / 12)
    pickups = [c for c in source["ensemble_chord_candidates"] if (c["bar"], c["step"]) == (1, 1)]
    assert len(pickups) == 1
    if replacement == "G":
        assert pickups[0] == old
    else:
        assert pickups[0]["symbol"] == "Am"
        assert pickups[0]["through_bar"] == 1


def test_cross_bar_fallback_resumes_after_supported_spectral_change() -> None:
    old = {"bar": 1, "step": 1, "through_bar": 2, "symbol": "G/D"}
    source: dict[str, Any] = {
        "timeline": [
            {"bar": 1, "cell_starts": [0, 1]},
            {"bar": 2, "cell_starts": [2, 3, 4, 5]},
        ],
        "ensemble_chord_candidates": [old],
    }
    gap = len(SYMBOLS)
    path = np.array([SYMBOLS.index("C"), gap, gap, SYMBOLS.index("Am"), gap, gap])
    apply_chord_path(source, path, np.ones((6, 12)) / 12)
    assert [(c["bar"], c["step"], c["symbol"]) for c in source["ensemble_chord_candidates"]] == [
        (1, 0, "C"),
        (1, 1, "G/D"),
        (2, 1, "Am"),
        (2, 2, "G/D"),
    ]


@pytest.mark.parametrize("steps", [2, 4])
def test_supported_bass_pickup_survives_spectral_gap(tmp_path: Path, steps: int) -> None:
    # Four bars: the Cm pad ends before the D pickup into a bass-outlined G chord.
    # The pad supplies reliable spectral evidence earlier in the same bar.
    def note(pitches: list[int], level: float, attack: bool) -> Audio:
        length = round(RATE / 2)
        t = np.arange(length) / RATE
        envelope = np.minimum(t / 0.005, 1.0) * np.minimum((length / RATE - t) / 0.012, 1.0)
        if attack:
            envelope *= 0.65 + 0.35 * np.exp(-t / 0.1)
        return np.asarray(
            envelope
            * level
            * sum(np.sin(2 * np.pi * t * 440 * 2 ** ((n - 69) / 12)) for n in pitches)
        )

    sequence = ([36, 36, 36, 36, 39, 39, 36, 38] + [38, 38, 31, 31, 35, 35, 31, 31]) * 2
    bass = np.concatenate([note([pitch], 0.4, True) for pitch in sequence])
    keys = np.concatenate(
        [
            note([60, 63, 67], 0.12, False) if i % 16 < 6 else np.zeros(round(RATE / 2))
            for i in range(len(sequence))
        ]
    )
    stems = {"bass": tmp_path / "bass.wav", "keys": tmp_path / "keys.wav"}
    mix = tmp_path / "mix.wav"
    for path, audio in ((stems["bass"], bass), (stems["keys"], keys), (mix, bass + keys)):
        sf.write(path, audio, RATE, subtype="FLOAT")
    source = AudioAnalyzer().analyze(
        mix,
        tmp_path / "analysis",
        backend="dsp",
        bpm=60,
        first_downbeat=0.0,
        steps_per_beat=steps,
        stems=stems,
    )
    pickup = 7 * steps // 2
    chords = source["ensemble_chord_candidates"]
    pickups = [(c["bar"], c["step"], c["through_bar"]) for c in chords if c["symbol"] == "G/D"]
    assert (1, pickup, 2) in pickups and (3, pickup, 4) in pickups
    assert any(c["bar"] == 1 and c["symbol"] == "Cm" and "spectral" in c["basis"] for c in chords)
    marks = ScoreMarkings(source, ScoreClock.from_source(source, 4))
    for bar in (1, 3):
        assert any(m.step == pickup and m.symbol == "G/D" for m in marks.chords[bar])


@pytest.mark.parametrize("backend", ["auto", "demucs", "demucs-6s"])
def test_unvalidated_multi_stem_backends_keep_note_grid_map(backend: str) -> None:
    bass = tone([36])
    keys = tone([60, 64, 67])
    audio = HarmonyAudio(bass + keys)
    audio.add("bass", bass)
    audio.add("keys", keys)
    old = [{"bar": 1, "step": 0, "through_bar": 1, "symbol": "G"}]
    source: dict[str, Any] = {
        "requested_backend": backend,
        "timeline": [{"bar": 1, "cell_starts": [s / 4 for s in range(8)], "end": 2.0}],
        "ensemble_chord_candidates": old,
    }
    apply_spectral_harmony(source, audio)
    assert source["ensemble_chord_candidates"] == old


def test_default_auto_analyzer_preserves_multi_stem_map(tmp_path: Path) -> None:
    bass, piano = tone([36]), tone([60, 64, 67, 71])
    stems = {name: tmp_path / f"{name}.wav" for name in ("bass", "piano")}
    mix = tmp_path / "mix.wav"
    for path, audio in ((stems["bass"], bass), (stems["piano"], piano), (mix, bass + piano)):
        sf.write(path, audio, RATE, subtype="FLOAT")
    source = AudioAnalyzer(transcriber=GridTranscriber()).analyze(
        mix,
        tmp_path / "analysis",
        bpm=120,
        first_downbeat=0.0,
        steps_per_beat=4,
        stems=stems,
        backend="auto",
    )
    old = list(source["ensemble_chord_candidates"])
    apply_harmony_map(source)
    assert source["ensemble_chord_candidates"] == old


@pytest.mark.parametrize("family", ["guitar", "strings", "brass", "woodwind"])
def test_audio_and_bundled_source_paths_emit_same_chords(tmp_path: Path, family: str) -> None:
    stems = {
        "guitar": tone([60, 64, 67] if family == "guitar" else [60, 67]),
        "bass": 0.5 * tone([36]),
    }
    if family != "guitar":
        stems[family] = tone([64])
    mix = np.sum(list(stems.values()), axis=0)
    paths = {name: tmp_path / f"{name}.wav" for name in (*stems, "mix")}
    for name, audio in {**stems, "mix": mix}.items():
        sf.write(paths[name], audio, RATE, subtype="FLOAT")
    source = AudioAnalyzer().analyze(
        paths["mix"],
        tmp_path / "analysis",
        backend="dsp",
        bpm=120,
        first_downbeat=0.0,
        stems={name: paths[name] for name in stems},
    )
    marks = source["ensemble_chord_candidates"]
    assert marks[0]["symbol"] == "C"
    assert "spectral" in marks[0]["basis"]

    layers = []
    for name, audio in stems.items():
        evidence = GridTranscriber().transcribe(
            name, "aligned_stem", audio, source["timeline"], 4, 2
        )
        note_file = tmp_path / f"{name}.json"
        note_file.write_text(json.dumps({k: v for k, v in evidence.items() if k != "hist"}))
        layers.append(
            {
                "layer_id": name,
                "notes": {"path": note_file.name},
                "source": {"sha256": "a" * 64},
                "midi": {"path": f"{name}.mid"},
                "note_kind": "quantized_source_candidates",
            }
        )
    recording = {
        "title": "C major",
        "timeline": {
            "bars": source["timeline"],
            "tempo": source["tempo"],
            "beats_per_bar": 4,
            "steps_per_beat": 2,
            "sections": source["sections"],
        },
    }
    bundle = {
        "stem_paths": {name: str(paths[name]) for name in stems},
        "frames": len(mix),
        "sample_rate": RATE,
        "recording_id": "b" * 64,
        "source_audio_sha256": source["mix_sha256"],
        "timeline_revision": "c" * 64,
    }
    bundled = build_source(tmp_path, recording, paths["mix"], bundle, layers)
    assert bundled["ensemble_chord_candidates"] == marks
    assert bundled["timeline"] == source["timeline"]
    assert bundled["key_candidate"] == source["key_candidate"]


def test_frozen_single_stem_path_prints_seventh(tmp_path: Path) -> None:
    path = tmp_path / "guitar.wav"
    sf.write(path, tone([60, 64, 67, 71]), RATE, subtype="FLOAT")
    source = AudioAnalyzer().analyze(
        path,
        tmp_path / "analysis",
        backend="dsp",
        bpm=120,
        first_downbeat=0.0,
        stems={"guitar": path},
    )
    assert source["ensemble_chord_candidates"][0]["symbol"] == "Cmaj7"
