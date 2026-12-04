from typing import Any

import numpy as np
import pytest

from research.guitar_sep_residual import Component, parse_variants, residual, select


def declared(*parts: dict[str, Any]) -> dict[str, Any]:
    return {"variants": {"R1": {"subtract": list(parts)}}}


def test_parse_variants_reads_components() -> None:
    result = parse_variants(
        declared(
            {"source": "sw", "stem": "piano", "scale": 1.0},
            {"source": "sw-full", "stem": "drums", "scale": 0.5},
        )
    )
    assert result == {"R1": [Component("sw", "piano", 1.0), Component("sw-full", "drums", 0.5)]}


@pytest.mark.parametrize(
    "part",
    [
        {"source": "sw", "stem": "guitar", "scale": 1.0},
        {"source": "mega", "stem": "electric-guitar", "scale": 1.0},
        {"source": "sw", "stem": "drums", "scale": 1.0},
        {"source": "other-model", "stem": "piano", "scale": 1.0},
        {"source": "sw", "stem": "piano", "scale": 1.5},
        {"source": "sw", "stem": "piano", "scale": 0.0},
    ],
)
def test_parse_variants_rejects_invalid_component(part: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        parse_variants(declared(part))


def test_parse_variants_limits_count_and_repeats() -> None:
    part = {"source": "sw", "stem": "piano", "scale": 1.0}
    with pytest.raises(ValueError):
        parse_variants({"variants": {f"R{i}": {"subtract": [part]} for i in range(4)}})
    with pytest.raises(ValueError):
        parse_variants(declared(part, part))


def test_residual_subtracts_scaled_components() -> None:
    mixture = np.ones((4, 2))
    piano = np.full((4, 2), 0.25)
    other = np.full((4, 2), 0.5)
    result = residual(mixture, [(piano, 1.0), (other, 0.5)])
    np.testing.assert_allclose(result, 0.5)
    np.testing.assert_array_equal(mixture, 1.0)
    with pytest.raises(ValueError):
        residual(mixture, [(np.ones((3, 2)), 1.0)])


def summary(sdr: float, si: float, n: int = 8) -> dict[str, Any]:
    return {
        "sdr_db": {"n": n, "mean_delta_db": sdr},
        "si_sdr_db": {"n": n, "mean_delta_db": si},
    }


def test_select_follows_frozen_rule() -> None:
    assert select({"R1": summary(0.1, 0.1), "R2": summary(0.5, -0.01)}) == "R1"
    assert select({"R1": summary(0.1, 0.1), "R2": summary(0.0, 0.4)}) == "R2"
    assert select({"R1": summary(-0.1, 1.0), "R2": summary(0.2, 0.2, n=7)}) is None
