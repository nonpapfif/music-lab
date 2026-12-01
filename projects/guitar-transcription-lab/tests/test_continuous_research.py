from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.continuous_research import checkpoint_data, save_checkpoint
from scripts.research_model import (
    FRAMES,
    LOW,
    PITCHES,
    SR,
    PitchNetwork,
    chord_shapes,
    features,
    make_example,
    targets,
)
from scripts.research_service import service_definition


def synthetic_bank() -> dict[tuple[int, int], np.ndarray]:
    opening = {6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64}
    time = np.arange(SR) / SR
    return {
        (string, fret): np.sin(2 * np.pi * 440 * 2 ** ((pitch + fret - 69) / 12) * time).astype(
            np.float32
        )
        for string, pitch in opening.items()
        for fret in range(23)
    }


def test_origins_and_delayed_tail_have_distinct_targets() -> None:
    y = targets([(0.2, 0.5, 64, 0), (0.2, 0.5, 76, 1), (0.4, 0.7, 64, 2)])
    assert y[0, 64 - LOW].sum() > 0
    assert y[3, 76 - LOW].sum() > 0
    assert y[6, 64 - LOW].sum() > 0
    assert not np.array_equal(y[0, 64 - LOW], y[6, 64 - LOW])


def test_drive_does_not_add_harmonics_as_played_notes() -> None:
    bank = synthetic_bank()
    shapes = chord_shapes(bank)
    clean = make_example(bank, shapes, np.random.default_rng(4), "clean")
    drive = make_example(bank, shapes, np.random.default_rng(4), "drive")
    assert clean[2] == drive[2]
    assert not np.allclose(clean[0], drive[0])
    assert all(note[3] == 0 for note in drive[2])


def test_octave_has_paired_generated_notes() -> None:
    bank = synthetic_bank()
    _, y, notes, _ = make_example(bank, chord_shapes(bank), np.random.default_rng(5), "octave")
    played = [(s, e, p) for s, e, p, kind in notes if kind == 0]
    generated = [(s, e, p - 12) for s, e, p, kind in notes if kind == 1]
    assert played == generated
    assert y.shape == (9, PITCHES, FRAMES)


def test_spectral_features_keep_tone_location() -> None:
    time = np.arange(SR * 2) / SR
    low = features(np.sin(2 * np.pi * 220 * time).astype(np.float32))
    high = features(np.sin(2 * np.pi * 440 * time).astype(np.float32))
    assert low.shape == high.shape == (2, 253, FRAMES)
    assert np.argmax(high[1].mean(axis=1)) > np.argmax(low[1].mean(axis=1))


def test_stereo_features_do_not_cancel_opposite_phase_channels() -> None:
    time = np.arange(SR * 2) / SR
    wave = np.sin(2 * np.pi * 220 * time).astype(np.float32)
    assert np.allclose(features(wave), features(np.column_stack((wave, -wave))), atol=1e-5)


def test_checkpoint_restores_optimizer_model_and_random_state(tmp_path: Path) -> None:
    torch.set_num_threads(2)
    model = PitchNetwork(4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    rng = np.random.default_rng(3)
    x = torch.randn(1, 2, 253, FRAMES)
    model(x).square().mean().backward()
    optimizer.step()
    path = tmp_path / "latest.pt"
    save_checkpoint(path, checkpoint_data(model, optimizer, rng, 2, 25, 4025, "data", 0.2, None))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    restored = PitchNetwork(4)
    restored.load_state_dict(checkpoint["model"])
    resumed_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.001)
    resumed_optimizer.load_state_dict(checkpoint["optimizer"])
    resumed_rng = np.random.default_rng()
    resumed_rng.bit_generator.state = json.loads(checkpoint["numpy_rng"])
    assert rng.random() == resumed_rng.random()
    assert checkpoint["trial"] == 2 and checkpoint["total_steps"] == 4025
    assert torch.equal(model(x), restored(x))
    assert len(resumed_optimizer.state) == len(optimizer.state)


def test_launch_agent_uses_local_python_and_restart_on_failure() -> None:
    definition = service_definition()
    assert definition["KeepAlive"] == {"SuccessfulExit": False}
    assert definition["ProgramArguments"][:2] == ["/usr/bin/caffeinate", "-i"]
    assert ".venv/bin/python" in definition["ProgramArguments"][2]
    assert definition["ThrottleInterval"] >= 30


def test_unrepresentable_pitch_is_not_silently_dropped() -> None:
    with pytest.raises(ValueError, match="outside"):
        targets([(0.1, 0.2, 127, 0)])
