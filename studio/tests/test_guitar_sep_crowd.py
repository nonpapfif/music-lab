from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from research.guitar_sep_crowd import (
    CrowdProfile,
    band,
    crowd_leak,
    grid,
    learn_profile,
    select,
    stft,
    suppress_crowd,
)
from research.separation_benchmark import RATE, Audio


def crowd(seconds: float, seed: int, level: float = 0.05) -> Audio:
    noise = np.random.default_rng(seed).normal(size=(round(seconds * RATE), 2))
    sos = signal.butter(2, [250, 3400], fs=RATE, btype="bandpass", output="sos")
    data = signal.sosfilt(sos, noise, axis=0)
    return np.asarray(data * level / np.sqrt(np.mean(data**2)))


def tone(seconds: float, level: float = 0.3) -> Audio:
    time = np.arange(round(seconds * RATE)) / RATE
    data = level * np.sin(2 * np.pi * 440 * time) * (time % 0.5 < 0.25)
    return np.repeat(data[:, None], 2, axis=1)


def profile(tracks: int = 2) -> CrowdProfile:
    crowds = [crowd(3, seed) for seed in range(tracks)]
    mixtures = [c + tone(3) for c in crowds]
    return learn_profile(crowds, mixtures, [f"T{seed}" for seed in range(tracks)])


def band_energy(data: Audio) -> float:
    return float(np.sum(np.abs(stft(data)[:, band()]) ** 2))


def test_profile_is_normalized_and_round_trips(tmp_path: Path) -> None:
    learned = profile()
    assert learned.shape[band()].sum() == pytest.approx(1.0)
    assert np.all(learned.ratio > 0) and learned.tracks == ("T0", "T1")
    path = tmp_path / "profile.npz"
    learned.save(path)
    loaded = CrowdProfile.load(path)
    np.testing.assert_array_equal(loaded.shape, learned.shape)
    assert loaded.tracks == learned.tracks
    assert loaded.modulation_hz == learned.modulation_hz


def test_zero_strength_preserves_the_stem() -> None:
    mixture = crowd(2, 7) + tone(2)
    result = suppress_crowd(tone(2), mixture, profile(), strength=0.0, floor=0.5)
    np.testing.assert_allclose(result, tone(2), atol=1e-9)


@pytest.mark.parametrize("estimator", ["mixture-minimum", "mixture-prior", "remainder-minimum"])
def test_suppression_removes_more_crowd_than_guitar(estimator: str) -> None:
    noise, guitar = crowd(3, 11), tone(3)
    mixture = guitar + noise
    remainder = noise if estimator == "remainder-minimum" else None
    learned = profile()

    def kept(stem: Audio) -> float:
        result = suppress_crowd(
            stem,
            mixture,
            learned,
            strength=2.0,
            floor=0.25,
            estimator=estimator,
            remainder=remainder,
        )
        return band_energy(result) / band_energy(stem)

    noise_kept, guitar_kept = kept(noise), kept(guitar)
    assert noise_kept < 0.9 * guitar_kept


def test_invalid_arguments_are_rejected() -> None:
    data, learned = tone(1), profile()
    with pytest.raises(ValueError, match="remainder"):
        suppress_crowd(data, data, learned, strength=1, floor=0.5, estimator="remainder-minimum")
    with pytest.raises(ValueError, match="remainder"):
        suppress_crowd(data, data, learned, strength=1, floor=0.5, remainder=data)
    with pytest.raises(ValueError, match="Unknown"):
        suppress_crowd(data, data, learned, strength=1, floor=0.5, estimator="oracle")
    with pytest.raises(ValueError, match="floor"):
        suppress_crowd(data, data, learned, strength=1, floor=0.0)
    with pytest.raises(ValueError, match="shape"):
        suppress_crowd(data, data[:-1], learned, strength=1, floor=0.5)


def test_grid_is_small_and_unique() -> None:
    names = [setting["name"] for setting in grid()]
    assert len(names) < 40 and len(set(names)) == len(names)


def test_selection_follows_frozen_rule() -> None:
    def row(sdr: float, si: float) -> dict[str, object]:
        return {
            "sdr_db": {"mean": sdr},
            "si_sdr_db": {"mean": si},
            "objective": (sdr + si) / 2,
            "eligible": sdr >= 0 and si >= 0,
        }

    rows = {"a": row(0.2, 0.0), "b": row(1.0, -0.01), "c": row(0.1, 0.2)}
    assert select(rows) == "c"
    assert select({"b": row(1.0, -0.01)}) is None


def test_leak_measures_coherent_crowd() -> None:
    reference, noise = tone(2), crowd(2, 3)
    mixture = reference + noise
    leaky = crowd_leak(reference, noise, mixture, reference + 0.5 * noise)
    clean = crowd_leak(reference, noise, mixture, reference + crowd(2, 4, 0.025))
    assert leaky["coherent_crowd_share_of_error"] > 0.95
    assert clean["coherent_crowd_share_of_error"] < 0.05
