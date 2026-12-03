from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from research.active_reference_diagnostics import active_frame_diagnostics
from research.real_live_check import agreement, overlap
from research.separation_benchmark import (
    DEFAULT,
    MEGA,
    VIPER,
    evaluate,
    make_estimates,
    priority_estimates,
    si_sdr,
)
from research.summarize_separation import paired


def test_si_sdr_distinguishes_scale_and_noise() -> None:
    ref = np.array([[1.0], [-1.0], [1.0], [-1.0]])
    noise = np.array([[1.0], [1.0], [-1.0], [-1.0]])
    assert si_sdr(ref, ref * 2 + noise) == pytest.approx(10 * np.log10(4))
    assert np.isinf(si_sdr(ref, ref * 2))
    assert np.isnan(si_sdr(np.zeros_like(ref), noise))


def test_fixed_musdb_ensemble_and_other_mappings() -> None:
    sw = dict.fromkeys(("bass", "drums", "vocals", "guitar", "piano", "other"), np.ones((3, 2)))
    mega = dict.fromkeys(("bass", "drums", "vocals", "guitar", "piano"), np.full((3, 2), 2.0))
    viper = {"vocals": np.full((3, 2), 4.0)}
    result = make_estimates(np.full((3, 2), 10.0), {DEFAULT: sw, MEGA: mega, VIPER: viper}, "musdb")
    np.testing.assert_equal(result[DEFAULT]["other"], np.full((3, 2), 3.0))
    np.testing.assert_equal(result[MEGA]["other"], np.full((3, 2), 4.0))
    np.testing.assert_equal(result["average-sw-mega"]["bass"], np.full((3, 2), 1.5))
    np.testing.assert_equal(result["viper-vocal-sw-rest"]["other"], result[DEFAULT]["other"])
    np.testing.assert_allclose(result["average-three-vocals"]["vocals"], 7 / 3)


def test_slakh_residual_excludes_only_labelled_classes() -> None:
    sw = dict.fromkeys(("bass", "drums", "guitar", "piano", "other"), np.ones((3, 2)))
    mega = dict.fromkeys(("bass", "drums", "vocals", "guitar", "piano"), np.full((3, 2), 2.0))
    result = make_estimates(np.full((3, 2), 10.0), {DEFAULT: sw, MEGA: mega}, "slakh")
    np.testing.assert_equal(result[MEGA]["other"], np.full((3, 2), 2.0))
    assert "vocals" not in result[MEGA]


def test_priority_labels_and_fixed_component_mappings() -> None:
    sw = dict.fromkeys(("guitar", "piano", "other"), np.ones((3, 2)))
    mega = dict.fromkeys(
        ("guitar", "acoustic-guitar", "electric-guitar", "piano", "keys", "synth", "organ"),
        np.full((3, 2), 2.0),
    )
    result = priority_estimates({DEFAULT: sw, MEGA: mega})
    np.testing.assert_array_equal(result[DEFAULT]["keys"], sw["piano"])
    np.testing.assert_array_equal(result[DEFAULT]["synth"], sw["other"])
    np.testing.assert_array_equal(result[MEGA]["keys"], mega["keys"])
    np.testing.assert_array_equal(result["mega-keys-components"]["keys"], np.full((3, 2), 6.0))
    np.testing.assert_array_equal(
        result["average-sw-mega-subtypes"]["guitar"], np.full((3, 2), 2.5)
    )


def test_real_overlap_is_aligned_without_ground_truth() -> None:
    signal = np.arange(20, dtype=np.float64)[:, None]
    left, right = overlap(signal[:15], signal[5:], 5)
    np.testing.assert_array_equal(left, right)
    scores = agreement(left, right)
    assert scores["correlation"] == pytest.approx(1)
    assert scores["relative_difference_rms"] == 0


def test_paired_summary_uses_only_common_tracks() -> None:
    result = paired({"A": 2, "B": 3, "unpaired": 99}, {"A": 4, "B": 2, "other": -99})
    assert result["left"]["n"] == 2
    assert result["delta"]["mean"] == 0.5
    assert result["wins"] == 1
    assert set(result["per_track"]) == {"A", "B"}


def test_active_frame_diagnostic_retains_standard_score_separately() -> None:
    ref = np.concatenate((np.ones((44100, 1)) * 1e-15, np.ones((44100, 1)) * 0.01), axis=0)
    result = active_frame_diagnostics(ref, [-280.0, 7.0])
    assert result["below_floor_frames"] == 1
    assert result["active_reference_frames"] == 1
    assert result["active_sdr_db"] == 7


def test_evaluate_passes_standard_window_and_aggregates_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeMuseval:
        @staticmethod
        def evaluate(refs: Any, ests: Any, **kwargs: Any) -> tuple[Any, Any, Any, Any]:
            assert refs.shape == ests.shape == (1, 4, 1)
            assert kwargs == {"win": 44100, "hop": 44100, "mode": "v4", "padding": False}
            return np.array([[1.0, np.nan, 5.0]]), None, None, None

    monkeypatch.setattr(
        "research.separation_benchmark.importlib.import_module", lambda _: FakeMuseval
    )
    signal = np.array([[1.0], [-1.0], [1.0], [-1.0]])
    references = {"bass": signal, "other": np.zeros_like(signal)}
    metrics = evaluate(references, references)
    assert metrics["bass"]["sdr_db"] == 3.0
    assert metrics["bass"]["valid_frames"] == 2
    assert metrics["bass"]["sdr_frames_db"] == [1.0, None, 5.0]
    assert "other" not in metrics
