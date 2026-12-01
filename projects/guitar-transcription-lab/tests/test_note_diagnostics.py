from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import note_data, note_research
from scripts.event_decoder import decode_events
from scripts.note_diagnostics import aggregate, attribution
from scripts.note_model import NoteNetwork, decode_notes, note_targets
from scripts.note_negative_service import definition
from scripts.research_model import HOP, LOW, PITCHES, SR


def test_activity_edges_without_attack_support_are_not_promoted() -> None:
    probability = np.zeros((3, PITCHES, 101), dtype=np.float32)
    probability[0, 60 - LOW, 10:30] = 1
    assert len(decode_notes(probability, 1.0)) == 1
    assert not decode_events(probability, 1.0)
    assert not decode_events(probability, 1.0, edge_threshold=0.2)
    probability[1, 60 - LOW, 10] = 0.3
    assert len(decode_events(probability, 1.0, edge_threshold=0.2)) == 1
    assert not decode_events(probability, 1.0, edge_threshold=0.4)


def test_short_notes_and_reattacks_survive_supported_decoding() -> None:
    notes = [
        {
            "start_seconds": begin * HOP / SR,
            "end_seconds": end * HOP / SR,
            "midi_pitch": 60,
            "kind": "performed",
        }
        for begin, end in ((10, 12), (14, 15), (17, 20))
    ]
    probability = note_targets(notes, 0, 101)
    assert decode_events(probability, 1.0) == notes
    assert decode_events(probability, 1.0, edge_threshold=0.2) == notes


def test_attribution_separates_supported_and_unsupported_starts() -> None:
    notes = [
        {
            "start_seconds": 10 * HOP / SR,
            "end_seconds": 20 * HOP / SR,
            "midi_pitch": 60,
            "kind": "performed",
        }
    ]
    probability = note_targets(notes, 0, 101)
    probability[0, 65 - LOW, 30:40] = 1
    result = attribution(notes, decode_notes(probability, 1.0), probability)
    assert result["matched:onset_peak"] == 1
    assert result["false_positive:activity_edge"] == 1
    assert result["false_positive:no_reference_pitch_at_time"] == 1


def test_shared_filter_covers_narrow_and_wide_bands(monkeypatch: pytest.MonkeyPatch) -> None:
    bands = []

    def record_band(audio: np.ndarray, low: float, high: float) -> np.ndarray:
        bands.append((low, high))
        return audio

    monkeypatch.setattr(note_data, "bandpass", record_band)
    rng = np.random.default_rng(81)
    audio = np.ones(100, dtype=np.float32)
    for _ in range(100):
        note_data.shared_bandpass(audio, rng)
    assert any(high < 2200 for low, high in bands)
    assert any(high > 5000 for low, high in bands)
    assert all(100 <= low < high <= 6500 for low, high in bands)
    bands.clear()
    note_data.augment(audio, rng, False, True, matched_filter=True)
    note_data.noise(rng, "bandpass", length=100, matched_filter=True)
    assert len(bands) == 2


def test_negative_arms_share_foregrounds_and_targets() -> None:
    config = json.loads(Path("config/note-noise-research.json").read_text())
    records = [
        {"wave": np.sin(2 * np.pi * 330 * np.arange(SR * 5) / SR).astype(np.float32), "notes": []}
    ]
    changed = False
    for step in range(12):
        first = note_data.training_batch(
            records, 71001, step, config | {"matched_noise_filter": False}
        )
        second = note_data.training_batch(
            records, 71001, step, config | {"matched_noise_filter": True}
        )
        np.testing.assert_array_equal(first[0][:4], second[0][:4])
        np.testing.assert_array_equal(first[1], second[1])
        changed |= not np.array_equal(first[0][4:], second[0][4:])
    assert changed


def test_repeated_noise_modes_aggregate_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    notes = [{"start_seconds": 0.1, "end_seconds": 0.2, "midi_pitch": 60, "kind": "performed"}]
    probability = note_targets(notes, 0, 401)
    monkeypatch.setattr(note_data, "predict_recording", lambda *args: probability)
    cases = [
        {
            "id": str(length),
            "wave": np.zeros(SR * length, dtype=np.float32),
            "notes": [],
            "mode": "noise:repeated",
        }
        for length in (2, 4)
    ]
    result = note_data.evaluate(NoteNetwork([1], width=4), cases, "cpu", {"edge_threshold": 0.2})
    assert result["noise_false_notes_per_minute"]["noise:repeated"] == pytest.approx(20)
    assert result["candidate_decoder"]["noise_false_notes_per_minute"][
        "noise:repeated"
    ] == pytest.approx(20)
    assert len(result["cases"]) == 2


def test_equal_rms_controls_change_bandwidth_only() -> None:
    wide, narrow = note_data.controlled_noise(range(81, 82))
    assert wide["id"] == "81-wide" and narrow["id"] == "81-narrow"
    for row in (wide, narrow):
        assert len(row["wave"]) == SR * 4
        assert float(np.sqrt(np.mean(row["wave"] ** 2))) == pytest.approx(
            10 ** (-55 / 20), rel=1e-5
        )
    assert not np.array_equal(wide["wave"], narrow["wave"])


def test_stopped_run_returns_before_hashing_or_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging

    (tmp_path / "STOP").write_text("Stopped\n")
    monkeypatch.setattr(note_research, "prepare", lambda: pytest.fail("Preparation must not run"))
    note_research.work(logging.getLogger("fixture"), run_dir=tmp_path)


def test_service_uses_isolated_negative_experiment() -> None:
    definition_value = definition()
    assert definition_value["Label"].endswith("note-noise-v3")
    assert definition_value["ProgramArguments"][-1] == "scripts.note_negative_research"
    assert "runs/note-noise-v3" in definition_value["StandardOutPath"]


def test_diagnostic_noise_aggregation_is_not_last_case_only() -> None:
    rows = [
        {
            "mode": "matched_noise:narrow",
            "attribution": {},
            "duration_seconds": 4,
            "scores": {"current": {"onset": {"estimated_notes": count}}},
        }
        for count in (2, 6)
    ]
    result = aggregate(rows, "current")
    assert result["noise"]["matched_noise:narrow"]["false_notes_per_minute"] == 60


def test_negative_experiment_summary_keeps_recall_and_noise(tmp_path: Path) -> None:
    config = json.loads(Path("config/note-noise-research.json").read_text())
    (tmp_path / "trials").mkdir()
    for index, arm in enumerate(config["arms"]):
        validation = {
            "groups": {
                mode: {
                    "onset": {"f1": 0.4, "recall": 0.5},
                    "onset_offset": {"f1": 0.2},
                }
                for mode in ("clean", "drive", "bandpass_guitar", "quiet_drive")
            },
            "noise_false_notes_per_minute": {
                mode: 15.0
                for mode in ("noise:bandpass", "noise:controlled_wide", "noise:controlled_narrow")
            },
        }
        row = {"seed": config["seeds"][0], "arm": arm, "validation": validation}
        (tmp_path / "trials" / f"{index}.json").write_text(json.dumps(row))
    note_research.summary(config, tmp_path)
    result = json.loads((tmp_path / "comparison.json").read_text())
    assert result["complete_primary_pairs"] == 1
    assert result["primary_mean_onset_recall"]["matched_negatives"]["quiet_drive"] == 0.5
    assert (
        result["primary_mean_noise_false_notes_per_minute"]["wide_negatives"][
            "noise:controlled_narrow"
        ]
        == 15.0
    )
