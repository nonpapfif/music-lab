import unittest
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from numpy.typing import NDArray

from minifreak_lab.match_features import PhraseFeatures, distance, measure
from minifreak_lab.match_refine import Axis, PerceptualMetric, optimize, refine
from minifreak_lab.match_render import (
    MiniFreakRenderer,
    PatchInspection,
    RenderConfig,
    RenderedPhrase,
)
from minifreak_lab.matcher import CachedRender, Candidate
from research.synth_search_eval import accept_refinement, error_value, paired

RATE = 48000
SPANS = ((0.02, 0.15),)


def audio(value: float) -> NDArray[np.float32]:
    t = np.arange(RATE // 4) / RATE
    signal = 0.2 * np.sin(2 * np.pi * (200 + 2000 * value) * t)
    signal *= np.minimum(1, np.maximum(0, (0.22 - t) * 20))
    return np.stack((signal, signal)).astype(np.float32)


def feature(value: float) -> PhraseFeatures:
    return measure(audio(value), RATE, SPANS)


class AdaptiveSearchTest(unittest.TestCase):
    def test_discrete_offers_never_interpolate_and_continuous_stays_bounded(self) -> None:
        discrete = Axis("type", "oscillator", (0.0, 1 / 3, 2 / 3, 1.0))
        self.assertEqual(discrete.offers(1 / 3, 0.2, initial=True), (0, 2 / 3, 1))
        continuous = Axis("cutoff", "filter")
        self.assertEqual(continuous.offers(0.98, 0.2, initial=True), (0.78, 1.0))

    def test_coordinate_recovers_reverse_direction_and_records_sensitivity(self) -> None:
        base = feature(0.5)
        reference = feature(0.72)
        metric = PerceptualMetric(reference, RATE, SPANS, "balanced", noisy=False)
        calls = []

        def probe(edits: Mapping[str, float]) -> PhraseFeatures:
            calls.append(dict(edits))
            return feature(edits.get("Vcf_Cutoff", 0.5))

        points, rows, sensitivity = optimize(
            [Axis("Vcf_Cutoff", "filter")],
            {"Vcf_Cutoff": 0.5},
            base,
            metric,
            probe,
            8,
            0.001,
            0.005,
        )
        self.assertEqual(points[0].edits, {"Vcf_Cutoff": 0.72})
        self.assertLess(points[0].score, metric.score(base))
        self.assertLessEqual(len(rows), 8)
        self.assertEqual(len(calls), len({tuple(c.items()) for c in calls}))
        self.assertTrue(sensitivity["Vcf_Cutoff"]["above_seed_variation"])

    def test_unusable_render_counts_and_does_not_become_finalist(self) -> None:
        base = feature(0.5)
        metric = PerceptualMetric(feature(0.72), RATE, SPANS, "balanced")

        def probe(edits: Mapping[str, float]) -> PhraseFeatures:
            raise ValueError("readback mismatch")

        points, rows, _ = optimize(
            [Axis("Vcf_Cutoff", "filter")],
            {"Vcf_Cutoff": 0.5},
            base,
            metric,
            probe,
            4,
            0.001,
            0.005,
        )
        self.assertEqual(points, [])
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["outcome"] == "unusable" for row in rows))

    def setup_refine(self) -> tuple[Candidate, Mock, PatchInspection]:
        base = Candidate(
            CachedRender(
                "seed", Path("A.wav"), Path("A.vstpreset"), {"Vcf_Cutoff": 0.5}, False, 0.0
            ),
            feature(0.5),
            {"score": 0.5},
        )
        renderer = Mock(spec=MiniFreakRenderer)
        renderer.midi_info = Mock(note_spans=SPANS)
        renderer.config = RenderConfig()
        inspection = PatchInspection("seed", {"Vcf_Cutoff": 0.5}, {}, (), ())
        return base, renderer, inspection

    def test_fresh_finalist_confirmation_and_variation_floor(self) -> None:
        base, renderer, inspection = self.setup_refine()
        reference = feature(0.72)

        def evaluate(edits: dict[str, float]) -> Candidate:
            value = edits["Vcf_Cutoff"]
            actual = feature(value)
            return Candidate(
                CachedRender(
                    str(value),
                    Path("probe.wav"),
                    Path(f"{value}.vstpreset"),
                    {"Vcf_Cutoff": value},
                    False,
                    0.0,
                ),
                actual,
                distance(reference, actual),
            )

        def render(path: Path) -> RenderedPhrase:
            value = 0.5 if path.name == "A.vstpreset" else float(path.stem)
            return RenderedPhrase(audio(value), RATE, b"preset", {"Vcf_Cutoff": value}, "fake")

        renderer.render.side_effect = render
        with patch(
            "minifreak_lab.match_refine.search_axes", return_value=[Axis("Vcf_Cutoff", "filter")]
        ):
            selected, changes, report = refine(
                base, renderer, inspection, reference, 8, [], evaluate, objective="balanced"
            )
        self.assertEqual(changes, {"Vcf_Cutoff": 0.72})
        self.assertEqual(selected.artifacts.settings, changes)
        self.assertEqual(report["reason"], "fresh_gain_above_floor")
        self.assertEqual(report["score_floor"], 0.001)

        # A lucky single render is not enough to publish an edited state.
        def lucky(path: Path) -> RenderedPhrase:
            readback = render(path).raw_readback
            return RenderedPhrase(audio(0.5), RATE, b"preset", readback, "fake")

        renderer.render.side_effect = lucky
        with patch(
            "minifreak_lab.match_refine.search_axes", return_value=[Axis("Vcf_Cutoff", "filter")]
        ):
            selected, changes, report = refine(
                base, renderer, inspection, reference, 8, [], evaluate, objective="balanced"
            )
        self.assertIs(selected, base)
        self.assertEqual(changes, {})
        self.assertEqual(report["reason"], "no_confirmed_gain")

    def test_stochastic_seed_floor_rejects_unresolved_gain(self) -> None:
        base, renderer, inspection = self.setup_refine()
        reference = feature(0.72)
        seed_reopens = iter((0.72, 0.5))

        def render(path: Path) -> RenderedPhrase:
            value = 0.5 if path.name == "A.vstpreset" else float(path.stem)
            signal_value = next(seed_reopens) if path.name == "A.vstpreset" else value
            return RenderedPhrase(
                audio(signal_value), RATE, b"preset", {"Vcf_Cutoff": value}, "fake"
            )

        def evaluate(edits: dict[str, float]) -> Candidate:
            value = edits["Vcf_Cutoff"]
            actual = feature(value)
            artifact = CachedRender(
                str(value),
                Path("probe.wav"),
                Path(f"{value}.vstpreset"),
                {"Vcf_Cutoff": value},
                False,
                0.0,
            )
            return Candidate(artifact, actual, distance(reference, actual))

        renderer.render.side_effect = render
        with patch(
            "minifreak_lab.match_refine.search_axes",
            return_value=[Axis("Vcf_Cutoff", "filter")],
        ):
            selected, changes, report = refine(
                base, renderer, inspection, reference, 8, [], evaluate, objective="balanced"
            )
        self.assertIs(selected, base)
        self.assertEqual(changes, {})
        self.assertGreater(report["score_floor"], 0.001)
        self.assertEqual(report["reason"], "no_confirmed_gain")

    def test_zero_budget_has_no_fresh_render(self) -> None:
        base, renderer, inspection = self.setup_refine()
        selected, changes, report = refine(base, renderer, inspection, feature(0.72), 0, [], Mock())
        self.assertIs(selected, base)
        self.assertEqual(changes, {})
        self.assertEqual(report["reason"], "zero_budget")
        renderer.render.assert_not_called()


class BenchmarkMetricsTest(unittest.TestCase):
    def test_mismatch_not_numeric_distance_for_discrete_values(self) -> None:
        self.assertEqual(error_value("Osc1_Type", 0.2, 0.3), 1.0)
        self.assertAlmostEqual(error_value("Vcf_Cutoff", 0.2, 0.3), 0.1)

    def test_paired_bootstrap_uses_query_differences(self) -> None:
        result = paired([0.1, 0.3, 0.2], [0.05, 0.25, 0.15])
        self.assertAlmostEqual(result["delta"], -0.05)
        self.assertTrue(all(abs(x + 0.05) < 1e-10 for x in result["ci95"]))
        self.assertEqual(result["wins"], 3)

    def test_acceptance_requires_paired_ground_truth_gain_and_usable_finalist(self) -> None:
        metrics = {
            "clean_balanced": {"delta": -0.02, "ci95": [-0.04, -0.01]},
            "clean_baseline": {"delta": -0.01},
            "separated_balanced": {"delta": -0.01},
            "final_validation_failures": 0,
        }
        self.assertTrue(accept_refinement(metrics))
        self.assertFalse(accept_refinement({**metrics, "final_validation_failures": 1}))
        self.assertFalse(
            accept_refinement(
                {
                    **metrics,
                    "clean_balanced": {"delta": -0.02, "ci95": [-0.04, 0.001]},
                }
            )
        )
