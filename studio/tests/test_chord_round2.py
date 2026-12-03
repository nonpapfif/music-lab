import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from acoustic.chord_estimation import (
    SYMBOLS,
    ChordSettings,
    HarmonyAudio,
    apply_chord_path,
    decode_chords,
    model_logits,
    note_features,
    viterbi,
)
from acoustic.chord_refinement import (
    NoteSettings,
    apply_refined_path,
    decode_with_notes,
    note_model_features,
    refine_symbol,
    switch_costs,
)
from acoustic.features import RATE
from arrangement.score.clock import ScoreClock
from arrangement.score.markings import ScoreMarkings


def note(pitch: int, start: float, end: float, score: float = 1) -> dict[str, Any]:
    return {"pitch": pitch, "start": start, "end": end, "score": score}


def test_note_overlap_weighting_and_bass_priority() -> None:
    clock = np.array([0.0, 1.0, 2.0, 3.0])
    tracks = [
        {"name": "guitar", "model_notes": [note(36, 0, 2), note(64, 0.5, 1.5, 0.5)]},
        {"name": "bass", "model_notes": [note(43, 0, 1)]},
        {"name": "drums", "model_notes": [note(41, 0, 3)]},
        {"name": "lead vocals", "model_notes": [note(73, 0, 3)]},
    ]
    chroma, bass = note_features(tracks, clock)
    assert chroma[0, 0] == pytest.approx(1 / 2.25)
    assert chroma[0, 4] == pytest.approx(0.25 / 2.25)
    assert chroma[1, 4] == pytest.approx(0.25 / 1.25)
    assert chroma[:, [1, 5]].sum() == 0
    assert bass[0, 7] == 1
    assert bass[1:].sum() == 0
    _, lowest = note_features(tracks[:1], clock)
    assert lowest[0, 0] > 0.99
    assert not chroma[2].any()
    assert not np.any(note_features([], clock))


def test_event_continuation_is_counted_once_and_model_spans_take_precedence() -> None:
    events = [
        {"start": 0.0, "end": 1.0, "pitches": [60], "continued": []},
        {"start": 1.0, "end": 2.0, "pitches": [60, 64], "continued": [60]},
        {"start": 2.0, "end": 3.0, "pitches": [67], "continued": [60]},
    ]
    track = {"name": "mix", "events": events}
    clock = np.arange(4.0)
    chroma, _ = note_features([track], clock)
    assert chroma[1, 0] == chroma[1, 4] == 0.5
    assert chroma[2, 0] == chroma[2, 7] == 0.5
    chroma, _ = note_features([{**track, "model_notes": [note(65, 0, 3)]}], clock)
    assert np.all(chroma[:, 5] == 1)


def source() -> dict[str, Any]:
    return {
        "tempo": 120,
        "beats_per_bar": 4,
        "steps_per_beat": 2,
        "key_candidate": "B minor",
        "timeline": [
            {
                "bar": i + 1,
                "start": i * 2.0,
                "end": (i + 1) * 2.0,
                "cell_starts": [i * 2 + s / 4 for s in range(8)],
            }
            for i in range(2)
        ],
    }


def test_neutral_decoder_reproduces_original_path_and_marks() -> None:
    rng = np.random.default_rng(14)
    chroma = rng.random((16, 12))
    chroma /= chroma.sum(axis=1, keepdims=True)
    bass = rng.random((16, 12))
    bass /= bass.sum(axis=1, keepdims=True)
    features = {
        "chroma": chroma,
        "bass": bass,
        "strength": np.ones(16),
        "note_chroma": np.zeros_like(chroma),
        "note_bass": np.zeros_like(chroma),
    }
    original = source()
    candidate = copy.deepcopy(original)
    base = ChordSettings()
    learned = rng.random((16, len(SYMBOLS))) * 0.02
    path = decode_chords(chroma, bass, features["strength"], "B minor", base, learned)
    predicted = decode_with_notes(candidate, features, NoteSettings(base, model_weight=1), learned)
    np.testing.assert_array_equal(path, predicted)
    apply_chord_path(original, path, chroma)
    apply_refined_path(candidate, predicted, features, NoteSettings(base))
    assert candidate == original
    assert note_model_features(chroma, bass, chroma, bass).shape == (16, 12, 49)
    weights = rng.random((9, 49))
    logits = model_logits(note_model_features(chroma, bass, chroma, bass), weights)
    shifted = np.roll(chroma, 5, axis=1)
    shifted_bass = np.roll(bass, 5, axis=1)
    shifted_logits = model_logits(
        note_model_features(shifted, shifted_bass, shifted, shifted_bass), weights
    )
    np.testing.assert_allclose(
        shifted_logits.reshape(-1, 9, 12), np.roll(logits.reshape(-1, 9, 12), 5, axis=2)
    )


def test_bar_discount_moves_weak_switch_to_downbeat() -> None:
    config = NoteSettings(base=ChordSettings(switch_cost=0.5), bar_discount=0.1, beat_discount=0.5)
    costs = switch_costs(source(), config)
    np.testing.assert_allclose(costs[[1, 2, 8]], [0.5, 0.25, 0.05])
    # A lower switch penalty at the downbeat overcomes a slight local preference
    # for the previous chord instead of waiting for the next cell.
    scores = np.array([[1.0, 0.0]] * 8 + [[0.12, 0.0]] + [[0.0, 1.0]] * 7)
    assert viterbi(scores, 0.5)[8] == 0
    assert viterbi(scores, costs)[8] == 1
    np.testing.assert_array_equal(viterbi(scores, 0.5), viterbi(scores, np.full(16, 0.5)))


def test_seventh_half_diminished_and_extension_refinement() -> None:
    config = NoteSettings(seventh_mass=0.10, extensions=("9",))
    duration = np.ones(4)
    notes = np.zeros((4, 12))
    notes[:, [0, 4, 7, 10]] = 0.25
    bass = np.zeros_like(notes)
    assert refine_symbol(SYMBOLS.index("C"), notes, bass, duration, 2, config) == "C7"
    assert refine_symbol(SYMBOLS.index("C"), notes * 0, bass, duration, 2, config) == "C"
    notes[:, [0, 4, 7, 10, 2]] = 0.2
    assert refine_symbol(SYMBOLS.index("C"), notes, bass, duration, 2, config) == "C9"
    strict_seventh = replace(config, seventh_mass=0.21)
    assert refine_symbol(SYMBOLS.index("C7"), notes, bass, duration, 2, strict_seventh) == "C7"
    independent = replace(strict_seventh, extension_mass=0.14, extension_cells=0.65)
    assert refine_symbol(SYMBOLS.index("C7"), notes, bass, duration, 2, independent) == "C9"
    assert (
        refine_symbol(SYMBOLS.index("C"), notes, bass, duration, 2, replace(config, extensions=()))
        == "C7"
    )
    notes[:] = 0
    notes[:, [1, 4, 7, 11]] = 0.25
    assert refine_symbol(SYMBOLS.index("Dbm"), notes, bass, duration, 2, config) == "Dbm7b5"
    chart = source()
    expanded = np.tile(notes, (4, 1))
    apply_refined_path(
        chart,
        np.full(16, SYMBOLS.index("Dbm")),
        {"chroma": expanded, "note_chroma": expanded, "note_bass": np.zeros_like(expanded)},
        config,
    )
    mark = ScoreMarkings(chart, ScoreClock.from_source(chart, 2)).chords[1][0]
    assert mark.symbol == "C#m7b5"


def test_admitted_seventh_changes_printed_triad_on_same_audio() -> None:
    from tests.test_chord_estimation import tone

    chart = source()
    chart["timeline"] = chart["timeline"][:1]
    chart["key_candidate"] = "C major"
    clock = np.arange(9) / 4
    chroma, bass, strength = HarmonyAudio(tone([48, 64, 67])).features(clock)
    config = NoteSettings(seventh_mass=0.1)
    for added, expected in ((False, "C"), (True, "C7")):
        pitches = [48, 64, 67, 70] if added else [48, 64, 67]
        notes, low = note_features(
            [{"name": "guitar", "model_notes": [note(p, 0, 2) for p in pitches]}], clock
        )
        features = {
            "chroma": chroma,
            "bass": bass,
            "strength": strength,
            "note_chroma": notes,
            "note_bass": low,
        }
        candidate = copy.deepcopy(chart)
        path = decode_with_notes(candidate, features, config)
        apply_refined_path(candidate, path, features, config)
        marks = ScoreMarkings(candidate, ScoreClock.from_source(candidate, 1)).chords[1]
        assert marks[0].symbol == expected


def test_slash_needs_stable_first_beat_bass() -> None:
    notes = np.zeros((4, 12))
    notes[:, [0, 4, 7]] = 1 / 3
    bass = np.zeros_like(notes)
    bass[:, 4] = 1
    config = NoteSettings(slash=True)
    assert refine_symbol(0, notes, bass, np.ones(4), 2, config) == "C/E"
    bass[1] = 0
    bass[1, 7] = 1
    assert refine_symbol(0, notes, bass, np.ones(4), 2, config) == "C"


@pytest.mark.parametrize("kind", ["silence", "sine", "saw", "kick", "kit"])
def test_note_decoder_retains_acoustic_abstention(kind: str) -> None:
    from tests.test_key_estimation import percussion

    time = np.arange(2 * RATE) / RATE
    if kind == "silence":
        audio = np.zeros_like(time)
    elif kind == "sine":
        audio = 0.15 * np.sin(2 * np.pi * 110 * time)
    elif kind == "saw":
        audio = np.asarray(sum(0.25 / h * np.sin(2 * np.pi * 110 * h * time) for h in range(1, 18)))
    else:
        audio = percussion(120, kit=kind == "kit")
    chroma, bass, strength = HarmonyAudio(audio).features(np.arange(9) / 4)
    chart = source()
    chart["timeline"] = chart["timeline"][:1]
    notes = np.zeros_like(chroma)
    notes[:, [0, 4, 7, 10]] = 0.25
    features = {
        "chroma": chroma,
        "bass": bass,
        "strength": strength,
        "note_chroma": notes,
        "note_bass": notes,
    }
    config = NoteSettings(note_blend=1.5, bass_blend=0.7, bar_pool=1, seventh_mass=0.1)
    path = decode_with_notes(chart, features, config)
    assert np.all(path == len(SYMBOLS))


def test_extension_labels_aam_parsing_and_cohort() -> None:
    pytest.importorskip("mir_eval")
    from research.chord_aam import beat_chords, cohort
    from research.chord_accuracy import symbol_label

    assert symbol_label("C#m7b5/G") == "C#:hdim7/b5"
    assert symbol_label("Bb9/F") == "Bb:9/5"
    assert symbol_label("Cadd9") == "C:maj(9)"
    data = "@RELATION a\n0.0,1,1,'Cmaj'\n0.5,1,2,'N.C.'\n1.0,1,3,'F#min'\n"
    assert beat_chords(data, 1.25) == [[0.0, 0.5, "C:maj"], [0.5, 1.0, "N"], [1.0, 1.25, "F#:min"]]
    assert beat_chords(data, 5.0)[-1] == [1.0, 1.5, "F#:min"]
    # Overlapping section annotations can repeat a timestamp with microsecond
    # rounding. Do not create negative or duplicate intervals.
    repeated = data + "0.500001,1,2,'N.C.'\n"
    assert beat_chords(repeated, 1.25) == beat_chords(data, 1.25)
    conflict = data + "0.500001,1,2,'Dmaj'\n"
    assert beat_chords(conflict, 1.25)[1] == [0.5, 1.0, "X"]
    ids = [f"{i:04d}" for i in range(1, 1001)]
    assert cohort(ids) == cohort(list(reversed(ids)))
    assert list(cohort(ids))[:4] == ["0109", "0138", "0962", "0255"]


def test_extension_gate_counts_ninths_in_reference_octave() -> None:
    pytest.importorskip("mir_eval")
    from research.chord_round2 import extension_precision
    from research.chord_tuning import Item

    item = Item(
        {"id": "example"},
        {"reference": [[0.0, 30.0, "C:9"], [30.0, 40.0, "C:7"]]},
        {},
        np.zeros(0),
        np.zeros(0),
        np.zeros(0),
    )
    rows = [{"estimate": [[0.0, 40.0, "C:9"]]}]
    receipt = extension_precision([item], rows)["9"]
    assert receipt["seconds"] == 40
    assert receipt["precision"] == 0.75
    assert receipt["eligible"]


def test_no_note_evidence_keeps_shipped_marks() -> None:
    pytest.importorskip("mir_eval")
    from research.chord_accuracy import markings
    from research.chord_round2 import estimate
    from research.chord_tuning import Item

    chart = source()
    old = {"bar": 1, "step": 0, "through_bar": 2, "symbol": "Bm"}
    shipped = {"bar": 1, "step": 0, "through_bar": 2, "symbol": "C#m7"}
    chart["ensemble_chord_candidates"] = [old]
    item = Item(
        {"id": "example"},
        {"source": chart, "product": {"marks": [shipped]}},
        {"note_chroma": np.zeros((16, 12))},
        np.zeros(0),
        np.zeros(0),
        np.zeros(0),
    )
    expected = markings({**chart, "ensemble_chord_candidates": [shipped]})
    assert (
        estimate(item, NoteSettings(note_blend=1, bar_pool=1), (np.zeros(0), np.zeros(0)))
        == expected
    )
    assert chart["ensemble_chord_candidates"] == [old]


def test_idmt_activation_batch_preserves_global_frame_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from research import chord_idmt_activation as batch

    class FakeSession:
        def run(self, names: list[str], values: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
            assert len(names) == 2
            data = values["serving_default_input_2:0"]
            assert data.shape == (1, batch.WINDOW, 1)
            output = np.full((1, batch.OUTPUT_FRAMES, 1), data[0, 0, 0])
            return output, output + 1

    class FakeModel:
        session = FakeSession()

    monkeypatch.setattr(batch, "BasicPitch", FakeModel)
    padded = np.arange(batch.WINDOW + 3 * batch.ADVANCE, dtype=np.float32)
    path, output = tmp_path / "padded.npy", tmp_path / "activation.npz"
    np.save(path, padded)
    batch.activation_batch(path, 1, 3, output)
    with np.load(output) as arrays:
        count = batch.OUTPUT_FRAMES - 2 * batch.MARGIN
        assert arrays["activity"].shape == (2 * count, 1)
        assert np.all(arrays["activity"][:count] == batch.ADVANCE)
        assert np.all(arrays["activity"][count:] == 2 * batch.ADVANCE)
        np.testing.assert_array_equal(arrays["attacks"], arrays["activity"] + 1)
