from __future__ import annotations

from pathlib import Path

import mido
import numpy as np

from scripts.pre_review import curve_proxy, oracle_case, score_case, write_midi
from scripts.research_model import FRAMES, PITCHES, SR
from scripts.research_service import service_definition
from scripts.simulation_cases import event, process, render
from scripts.simulation_service import definition


def test_reference_heads_decode_a_normal_note_and_expose_short_note_loss() -> None:
    normal = {"notes": [event(0.25, 0.55, 64)], "flags": []}
    short = {"notes": [event(0.25, 0.02, 64)], "flags": []}
    assert oracle_case(normal)["performed"]["50"]["onset"]["f1"] == 1
    failed = oracle_case(short)["performed"]["50"]["onset"]
    assert failed["matched_notes"] == 0 and failed["false_negatives"] == 1


def test_unrepresentable_and_ambiguous_truth_is_explicit() -> None:
    outside = {"notes": [event(0.25, 0.55, 28)], "flags": []}
    assert oracle_case(outside)["status"] == "target_pitch_outside_native_range"
    ambiguous = {"notes": [event(0.25, 0.55, 64)], "flags": ["nonidentifiable_origin"]}
    assert score_case(ambiguous, [[], [], []])["status"] == "unsupported_or_nonidentifiable"


def test_delay_audio_can_be_identical_to_repeated_sample_performance() -> None:
    notes = [event(0.2, 0.18, 64)]
    dry = render(notes, {})
    wet, echo_notes = process(dry, notes, {"delay": 0.3}, np.random.default_rng(1))
    repeated = [{**n, "kind": "performed"} for n in echo_notes]
    replay = render(repeated, {})
    assert np.allclose(wet, replay, atol=1e-6)
    assert [n["kind"] for n in repeated] != [n["kind"] for n in echo_notes]


def test_continuous_proxy_does_not_hide_multiple_guessed_pitches() -> None:
    case = {"curve_active": np.ones(FRAMES, dtype=bool), "curve_midi": np.full(FRAMES, 64.35)}
    probability = np.ones((9, PITCHES, FRAMES), dtype=np.float32)
    result = curve_proxy(case, probability)
    assert result["multiple_pitch_frames"] == FRAMES
    assert result["status"] == "continuous_output_unimplemented"
    assert result["nearest_pitch_median_cents_when_present"] > 34


def test_midi_keeps_overlapping_same_pitch_on_distinct_channels(tmp_path: Path) -> None:
    notes = [event(0.2, 0.6, 64), event(0.3, 0.6, 64)]
    notes[1]["kind"] = "effect_repeat"
    path = tmp_path / "notes.mid"
    assert write_midi(path, notes)
    midi = mido.MidiFile(str(path))
    ons = [m for track in midi.tracks for m in track if m.type == "note_on"]
    assert len(ons) == 2 and len({m.channel for m in ons}) == 2
    fractional = [event(0.2, 0.6, 64.3)]
    assert not write_midi(tmp_path / "fractional.mid", fractional)
    assert not (tmp_path / "fractional.mid").exists()


def test_analytic_contours_are_finite_without_rounding_the_pitch() -> None:
    wave = render([event(0.2, 1.4, 64, curve="bend")], {})
    assert wave.shape == (2 * SR,)
    assert np.isfinite(wave).all() and np.max(np.abs(wave)) > 0


def test_simulation_service_is_separate_from_training_service() -> None:
    simulation = definition()
    training = service_definition()
    assert simulation["Label"] != training["Label"]
    assert simulation["ProgramArguments"][-2:] == ["scripts.pre_review", "--watch"]
    assert simulation["EnvironmentVariables"]["OMP_NUM_THREADS"] == "2"
    assert training["EnvironmentVariables"]["OMP_NUM_THREADS"] == "4"
    assert simulation["KeepAlive"] == {"SuccessfulExit": False}
