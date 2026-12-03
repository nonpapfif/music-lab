from __future__ import annotations

import numpy as np
import pytest

from research.live_preprocessing import spectral_subtraction
from research.live_separation_conditions import render, rms


@pytest.mark.parametrize(
    "condition", ["clean", "room", "crowd", "bleed", "compression", "mono", "live", "live-opus"]
)
def test_live_conditions_keep_additive_and_overlapping_references(condition: str) -> None:
    rng = np.random.default_rng(5)
    piano = rng.normal(0, 0.1, (44100, 1))
    synth = rng.normal(0, 0.1, (44100, 1))
    guitar = rng.normal(0, 0.1, (44100, 1))
    refs = {"piano": piano, "synth": synth, "guitar": guitar, "keys": piano + synth}
    processed, mix, noise = render(refs, ("piano", "synth", "guitar"), condition)
    assert mix.shape == (44100, 2)
    np.testing.assert_allclose(mix, processed["keys"] + processed["guitar"] + noise, atol=1e-12)
    np.testing.assert_allclose(
        processed["keys"], processed["piano"] + processed["synth"], atol=1e-12
    )
    assert np.max(np.abs(mix)) <= 0.950000000000001
    if condition == "mono":
        np.testing.assert_array_equal(mix[:, 0], mix[:, 1])
    if condition == "crowd":
        music = processed["keys"] + processed["guitar"]
        assert 20 * np.log10(rms(music) / rms(noise)) == pytest.approx(12)
        again = render(refs, ("piano", "synth", "guitar"), condition)
        np.testing.assert_array_equal(again[1], mix)


def test_spectral_subtraction_preserves_clock_and_is_deterministic() -> None:
    rng = np.random.default_rng(18)
    data = rng.normal(0, 0.03, (44100, 2))
    output = spectral_subtraction(data)
    assert output.shape == data.shape
    assert np.isfinite(output).all()
    np.testing.assert_array_equal(output, spectral_subtraction(data))
    assert rms(output) < rms(data)
