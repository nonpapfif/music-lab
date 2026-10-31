from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.note_data import NOISES, noise, training_batch
from scripts.note_model import (
    WINDOW_SAMPLES,
    NoteNetwork,
    decode_notes,
    merge_windows,
    note_features,
    note_targets,
)
from scripts.note_probes import spectral_distance, wet
from scripts.note_research import CONFIG, checkpoint, loss_function
from scripts.prepare_note_data import KNOWN_ERRORS, read_annotations, selected_recordings
from scripts.research_model import HOP, LOW, PITCHES, SR, decode


def note(begin: float, end: float, pitch: int = 60) -> dict:
    return {
        "start_seconds": begin,
        "end_seconds": end,
        "midi_pitch": pitch,
        "kind": "performed",
    }


def test_short_note_oracle_recovers_attacks_lost_by_legacy_decoder() -> None:
    reference = [note(10 * HOP / SR, 12 * HOP / SR)]
    target = note_targets(reference, 0, 100)
    old = np.zeros((9, PITCHES, 100), dtype=np.float32)
    old[:3] = target
    assert decode(old, 0) == []
    assert decode_notes(target, 99 * HOP / SR) == reference


def test_same_pitch_reattacks_and_offset_head() -> None:
    reference = [note(0.1, 0.3), note(0.32, 0.5), note(0.7, 0.72)]
    target = note_targets(reference, 0, 101)
    target[0, 60 - LOW, 11:70] = 1
    predicted = decode_notes(target, 1.0)
    assert len(predicted) == 3
    for expected, observed in zip(reference, predicted, strict=True):
        assert abs(expected["start_seconds"] - observed["start_seconds"]) <= HOP / SR
        assert abs(expected["end_seconds"] - observed["end_seconds"]) <= HOP / SR


def test_onset_without_activity_is_not_a_note() -> None:
    target = np.zeros((3, PITCHES, 100), dtype=np.float32)
    target[1, 60 - LOW, 10] = 1
    target[2, 60 - LOW, 12] = 1
    assert not decode_notes(target, 1.0)


def test_window_merge_preserves_long_note_and_absolute_timing() -> None:
    reference = [note(0.1, 7.8)]
    full = note_targets(reference, 0, 801)
    stitched = merge_windows(
        [(0, full[..., :401]), (200, full[..., 200:601]), (400, full[..., 400:801])], 801
    )
    np.testing.assert_allclose(stitched, full, atol=1e-7)
    assert len(decode_notes(stitched, 8.0)) == 1
    with pytest.raises(ValueError, match="uncovered"):
        merge_windows([(0, full[..., :401])], 801)


@pytest.mark.parametrize("length", [1, 100, SR // 10, SR, WINDOW_SAMPLES])
def test_features_accept_short_finite_audio(length: int) -> None:
    features = note_features(np.zeros(length, dtype=np.float32))
    assert features.shape == (3, 253, length // HOP + 1)
    assert np.isfinite(features).all()


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_features_reject_invalid_audio(value: float) -> None:
    with pytest.raises(ValueError):
        note_features(np.array([value], dtype=np.float32))
    with pytest.raises(ValueError):
        note_features(np.zeros(0, dtype=np.float32))


def test_performance_split_is_disjoint_before_any_augmentation() -> None:
    selection = selected_recordings()
    train = [key for key, value in selection.items() if value == "train"]
    dev = [key for key, value in selection.items() if value == "development"]
    assert len(train) == 24 and len(dev) == 6
    assert {key[:2] for key in train}.isdisjoint({key[:2] for key in dev})
    assert {key[3:-5] for key in train}.isdisjoint({key[3:-5] for key in dev})
    assert not set(selection).intersection(KNOWN_ERRORS)
    assert not any(key.startswith("05_") for key in selection)


def test_source_annotations_keep_fractional_pitch_and_report_contour_disagreement() -> None:
    raw = {
        "annotations": [
            {
                "namespace": "note_midi",
                "annotation_metadata": {"data_source": "0"},
                "data": [{"time": 0.0, "duration": 0.2, "value": 60.25}],
            },
            {
                "namespace": "pitch_contour",
                "annotation_metadata": {"data_source": "0"},
                "data": {
                    "time": [0.0, 0.1],
                    "value": [
                        {"voiced": True, "frequency": 440.0},
                        {"voiced": True, "frequency": 440.0},
                    ],
                },
            },
        ]
    }
    notes, quality = read_annotations(raw)
    assert notes[0]["midi_pitch"] == 60.25
    assert quality["over_75_cent_disagreements"] == 1


def test_paired_arms_share_parameters_and_deterministic_training_draws() -> None:
    config = json.loads(CONFIG.read_text())
    torch.manual_seed(51)
    local = NoteNetwork(config["arms"][0]["dilations"])
    torch.manual_seed(51)
    long = NoteNetwork(config["arms"][1]["dilations"])
    for first, second in zip(local.state_dict().values(), long.state_dict().values(), strict=True):
        assert torch.equal(first, second)
    records = [{"wave": np.zeros(WINDOW_SAMPLES, dtype=np.float32), "notes": [note(0.1, 0.2)]}]
    first = training_batch(records, 99, 1, config)
    second = training_batch(records, 99, 1, config)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)


def test_model_backward_and_checkpoint_round_trip() -> None:
    torch.set_num_threads(2)
    model = NoteNetwork([1, 2, 4, 8, 16, 32], width=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    config = json.loads(CONFIG.read_text()) | {"foreground_batch_size": 1}
    logits = model(torch.zeros(2, 3, 253, 41))
    assert logits.shape == (2, 3, PITCHES, 41)
    target = torch.zeros_like(logits)
    target[0, 0, 24, 10:20] = 1
    loss = loss_function(logits, target, config)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    saved = checkpoint(model, optimizer, 0, 1, 1, "fixture", None)
    clone = NoteNetwork([1, 2, 4, 8, 16, 32], width=4)
    clone.load_state_dict(saved["model"])
    torch.testing.assert_close(clone(torch.zeros(2, 3, 253, 41)), model(torch.zeros(2, 3, 253, 41)))


@pytest.mark.parametrize("name", NOISES)
def test_negative_training_waves_are_finite(name: str) -> None:
    result = noise(np.random.default_rng(51), name)
    assert result.shape == (WINDOW_SAMPLES,)
    assert np.isfinite(result).all()


def test_reconstruction_distance_and_known_effect_scope() -> None:
    time = np.arange(SR) / SR
    reference = np.sin(2 * np.pi * 440 * time).astype(np.float32)
    wrong = np.sin(2 * np.pi * 660 * time).astype(np.float32)
    assert spectral_distance(reference, reference) == pytest.approx(0.0)
    assert spectral_distance(reference, wrong) > 0.5
    assert np.isfinite(wet(reference, "drive")).all()
    with pytest.raises(ValueError, match="Unknown"):
        wet(reference, "unimplemented")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Local service requires MPS")
def test_worker_completes_and_resumes_at_the_next_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import note_research as worker

    config = json.loads(CONFIG.read_text()) | {
        "steps_per_trial": 1,
        "foreground_batch_size": 1,
        "background_batch_size": 1,
        "width": 4,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    run = tmp_path / "runs"
    (run / "trials").mkdir(parents=True)
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(worker, "CONFIG", config_path)
    monkeypatch.setattr(worker, "RUN", run)
    monkeypatch.setattr(worker, "MODELS", models)
    monkeypatch.setattr(worker, "prepare", lambda: None)
    monkeypatch.setattr(worker, "identity", lambda: "fixture")
    monkeypatch.setattr(worker, "load_records", lambda split: [{"id": split}])
    monkeypatch.setattr(worker, "development_cases", lambda records, quick: [])
    monkeypatch.setattr(
        worker,
        "training_batch",
        lambda *args: (
            np.zeros((2, 3, 253, 21), dtype=np.float32),
            np.zeros((2, 3, PITCHES, 21), dtype=np.float32),
        ),
    )

    def finish_trial(*args: object) -> dict:
        worker.STOP.set()
        return {
            "groups": {
                mode: {head: {"f1": 0.0} for head in ("onset", "onset_offset")}
                for mode in ("clean", "drive", "bandpass_guitar", "quiet_drive")
            }
        }

    monkeypatch.setattr(worker, "evaluate", finish_trial)
    try:
        for next_trial in (1, 2):
            worker.STOP.clear()
            worker.work(logging.getLogger("fixture"))
            progress = json.loads((run / "progress.json").read_text())
            assert progress["next_trial"] == next_trial
            assert progress["total_steps"] == next_trial
        assert len(list((run / "trials").glob("*.json"))) == 2
        comparison = json.loads((run / "comparison.json").read_text())
        assert comparison["complete_primary_pairs"] == 1
    finally:
        worker.STOP.clear()
