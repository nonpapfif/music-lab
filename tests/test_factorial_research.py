from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import factorial_research
from scripts.factorial_data import factorial_features, training_batch
from scripts.factorial_research import aggregate, factorial_loss, trial_plan
from scripts.research_model import SR, Bank, chord_shapes
from scripts.research_service import service_definition


@pytest.fixture
def config() -> dict:
    path = Path(__file__).resolve().parents[1] / "config/factorial-research.json"
    return json.loads(path.read_text())


def test_level_channel_keeps_volume_without_changing_spectral_inputs() -> None:
    time = np.arange(2 * SR) / SR
    wave = (0.2 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    enabled = factorial_features(wave, True)
    disabled = factorial_features(wave, False)
    quiet = factorial_features(wave * 0.01, True)
    assert enabled.shape == disabled.shape == (3, 253, 201)
    assert np.array_equal(enabled[:2], disabled[:2])
    assert not disabled[2].any()
    assert float(np.mean(enabled[2] - quiet[2])) == pytest.approx(40 / 30, abs=1e-4)
    assert np.isfinite(factorial_features(np.zeros_like(wave), True)).all()


def test_each_seed_is_paired_across_all_four_arms(config: dict) -> None:
    plans = [trial_plan(i, config) for i in range(12)]
    assert [p["seed"] for p in plans] == [9301] * 4 + [9302] * 4 + [9303] * 4
    assert len({p["arm"]["name"] for p in plans[:4]}) == 4
    assert all(p["block"] == 0 for p in plans)
    assert trial_plan(12, config)["seed"] == 109301
    assert service_definition()["ProgramArguments"][-1] == "scripts.factorial_research"


def test_foregrounds_and_labels_are_identical_across_level_conditions(config: dict) -> None:
    opening = {6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64}
    time = np.arange(SR) / SR
    bank: Bank = {
        (string, fret): np.sin(2 * np.pi * 440 * 2 ** ((pitch + fret - 69) / 12) * time).astype(
            np.float32
        )
        for string, pitch in opening.items()
        for fret in range(13)
    }
    config = {**config, "foreground_batch_size": 2, "background_batch_size": 1}
    shapes = chord_shapes(bank)
    enabled, labels = training_batch(bank, shapes, 9301, 23, True, config)
    disabled, other_labels = training_batch(bank, shapes, 9301, 23, False, config)
    assert np.array_equal(enabled[:, :2], disabled[:, :2])
    assert np.array_equal(labels, other_labels)
    assert labels[:2].sum() > 0
    assert labels[-1].sum() == 0


def test_disabled_negative_loss_does_not_train_on_background(config: dict) -> None:
    config = {**config, "foreground_batch_size": 2, "background_batch_size": 1}
    target = torch.zeros(3, 9, 2, 5)
    disabled = torch.zeros_like(target, requires_grad=True)
    enabled = torch.zeros_like(target, requires_grad=True)
    factorial_loss(disabled, target, False, config).backward()
    factorial_loss(enabled, target, True, config).backward()
    assert disabled.grad is not None and enabled.grad is not None
    assert torch.equal(disabled.grad[:2], enabled.grad[:2])
    assert disabled.grad[-1].abs().sum() == 0
    assert enabled.grad[-1].abs().sum() > 0


def test_summary_uses_complete_paired_seeds_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(factorial_research, "trial_scalars", lambda row: row["metrics"])
    arms = ["baseline", "noise_only", "level_only", "noise_and_level"]
    rows = [
        {"seed": 1, "arm": {"name": arm}, "metrics": {"probe": value}}
        for arm, value in zip(arms, (10, 6, 8, 3), strict=True)
    ]
    rows.append({"seed": 2, "arm": {"name": "baseline"}, "metrics": {"probe": 999}})
    report = aggregate(rows, arms)
    assert report["complete_paired_seeds"] == 1
    assert report["arms"]["baseline"]["probe"]["mean"] == 10
    effects = report["paired_effects"]["probe"]
    assert effects["noise_main_effect"]["mean"] == -4.5
    assert effects["level_main_effect"]["mean"] == -2.5
    assert effects["interaction"]["mean"] == -1
