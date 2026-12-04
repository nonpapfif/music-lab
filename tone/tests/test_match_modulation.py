import unittest
from collections.abc import Mapping
from dataclasses import fields
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from minifreak_lab.match_features import PhraseFeatures, measure
from minifreak_lab.match_modulation import (
    RATE_CALIBRATION,
    ModulationProfile,
    held_regions,
    lfo_route_keys,
    measure_modulation,
    modulation_distance,
    rate_hz,
    rate_value,
)
from minifreak_lab.match_refine import (
    LFO_WAVES,
    PITCH_CENTS_PER_DEPTH,
    ModulatedPhrase,
    PerceptualMetric,
    Point,
    lfo_stage,
    with_modulation,
)

RATE = 48000
SPANS = ((0.05, 2.55), (2.75, 5.25))
SECONDS = 6.3
NOTES = (220.0, 330.0)
WAVE_NAMES = {value: name for name, value in LFO_WAVES.items()}


def lfo_wave(shape: str, phase: NDArray[np.float64]) -> NDArray[np.float64]:
    cycle = phase % 1.0
    if shape == "Sin":
        return np.sin(2 * np.pi * cycle)
    if shape == "Sqr":
        return np.where(cycle < 0.5, 1.0, -1.0)
    if shape == "Tri":
        return 1 - 4 * np.abs(cycle - 0.5)
    return 2 * cycle - 1


@lru_cache(maxsize=32)
def synth(
    cents: float = 0.0,
    hz: float = 5.5,
    shape: str = "Sin",
    level_db: float = 0.0,
    phase: float = 0.0,
) -> NDArray[np.float32]:
    """Two held sawtooth notes with an optional free-running LFO on pitch or level."""
    t = np.arange(int(SECONDS * RATE)) / RATE
    modulation = lfo_wave(shape, hz * t + phase)
    out = np.zeros_like(t)
    for (start, stop), f0 in zip(SPANS, NOTES, strict=True):
        frequency = f0 * 2 ** (cents * modulation / 1200)
        cycles = np.cumsum(frequency) / RATE
        gate = (t >= start) & (t < stop)
        out += np.where(gate, 2 * (cycles % 1) - 1, 0.0)
    out *= 0.2 * 10 ** (level_db * modulation / 20)
    return np.stack((out, out)).astype(np.float32)


@lru_cache(maxsize=32)
def profile(**kwargs: float | str) -> ModulationProfile:
    result = measure_modulation(synth(**kwargs), RATE, SPANS)
    assert result is not None
    return result


@lru_cache(maxsize=32)
def phrase(**kwargs: float | str) -> ModulatedPhrase:
    audio = synth(**kwargs)
    return with_modulation(measure(audio, RATE, SPANS), audio, RATE, SPANS)


class ModulationMeasurementTest(unittest.TestCase):
    def test_unmodulated_saw_is_not_modulated(self) -> None:
        self.assertFalse(profile().estimate()["modulated"])

    def test_sine_vibrato_reports_pitch_rate_and_depth(self) -> None:
        estimate = profile(cents=30.0).estimate()
        self.assertTrue(estimate["modulated"])
        self.assertEqual(estimate["trace"], "pitch")
        self.assertEqual(estimate["destination"], "pitch")
        self.assertAlmostEqual(estimate["rate_hz"], 5.5, delta=0.15)
        self.assertAlmostEqual(estimate["depth"], 60.0, delta=9.0)

    def test_tremolo_reports_level_rate(self) -> None:
        estimate = profile(level_db=3.0, hz=2.2).estimate()
        self.assertTrue(estimate["modulated"])
        self.assertEqual(estimate["trace"], "level")
        self.assertAlmostEqual(estimate["rate_hz"], 2.2, delta=0.15)
        # The moving-average high-pass overshoots slow cycles; target and candidate share it.
        self.assertAlmostEqual(estimate["depth"], 6.0, delta=1.5)

    def test_wave_shape_changes_harmonic_ratios(self) -> None:
        sine = profile(cents=30.0).estimate()["harmonic_ratios"]
        square = profile(cents=30.0, shape="Sqr").estimate()["harmonic_ratios"]
        saw = profile(cents=30.0, shape="Saw").estimate()["harmonic_ratios"]
        self.assertGreater(square[1], 10 * sine[1])
        self.assertGreater(saw[0], 10 * sine[0])

    def test_distance_tracks_depth_and_rate(self) -> None:
        base = profile(cents=30.0)
        deeper = profile(cents=60.0)
        faster = profile(cents=30.0, hz=7.0)
        self.assertEqual(modulation_distance(base, base), 0.0)
        self.assertGreater(modulation_distance(base, deeper), 0.05)
        self.assertGreater(modulation_distance(base, faster), 0.05)

    def test_distance_ignores_lfo_phase(self) -> None:
        base = profile(cents=30.0)
        shifted = profile(cents=30.0, phase=0.37)
        faster = profile(cents=30.0, hz=7.0)
        self.assertLess(modulation_distance(base, shifted), 0.1 * modulation_distance(base, faster))

    def test_held_regions_skip_short_notes(self) -> None:
        regions = held_regions(((0.0, 0.5), (1.0, 3.0), (2.5, 3.5)))
        self.assertEqual(len(regions), 1)
        start, stop = regions[0]
        self.assertAlmostEqual(start, 1.3)
        self.assertAlmostEqual(stop, 3.45)
        short = ((0.05, 0.6), (0.8, 1.4))
        self.assertEqual(held_regions(short), [])
        self.assertIsNone(measure_modulation(synth(cents=30.0), RATE, short))


class RouteAndRateTest(unittest.TestCase):
    def test_route_keys_follow_matrix_rows(self) -> None:
        self.assertEqual(
            lfo_route_keys(1),
            (
                *(f"Mx_Dot_{index}" for index in range(8, 12)),
                *(f"Mx_AssignDot_{index}" for index in range(18, 27)),
            ),
        )
        self.assertEqual(
            lfo_route_keys(2),
            (
                *(f"Mx_Dot_{index}" for index in range(12, 16)),
                *(f"Mx_AssignDot_{index}" for index in range(27, 36)),
            ),
        )

    def test_rate_value_inverts_rate_hz_and_is_monotonic(self) -> None:
        low = RATE_CALIBRATION[0][0]
        high = RATE_CALIBRATION[-1][0]
        values = np.linspace(low, high, 41)
        frequencies = [rate_hz(float(value)) for value in values]
        self.assertTrue(all(b > a for a, b in zip(frequencies, frequencies[1:], strict=False)))
        for value, frequency in zip(values, frequencies, strict=True):
            self.assertAlmostEqual(rate_value(frequency), float(value), places=6)
        self.assertEqual(rate_value(frequencies[0] / 10), low)
        self.assertEqual(rate_value(frequencies[-1] * 10), high)


class ModulationMetricTest(unittest.TestCase):
    def test_score_adds_weighted_modulation_distance(self) -> None:
        reference = phrase()
        target = profile(cents=30.0)
        plain = PerceptualMetric(reference, RATE, SPANS, "balanced", noisy=False)
        weighted = PerceptualMetric(
            reference,
            RATE,
            SPANS,
            "balanced",
            noisy=False,
            modulation=target,
            modulation_weight=0.5,
        )
        candidate = phrase(cents=60.0)
        assert candidate.modulation is not None
        expected = plain.score(candidate) + 0.5 * modulation_distance(target, candidate.modulation)
        self.assertAlmostEqual(weighted.score(candidate), expected)
        self.assertGreater(weighted.score(candidate), plain.score(candidate))

    def test_missing_candidate_profile_is_rejected(self) -> None:
        metric = PerceptualMetric(
            phrase(),
            RATE,
            SPANS,
            "balanced",
            noisy=False,
            modulation=profile(cents=30.0),
            modulation_weight=0.5,
        )
        bare = measure(synth(), RATE, SPANS)
        with self.assertRaises(ValueError):
            metric.score(bare)
        # Measured but without a held note: the full modulation penalty applies.
        empty = ModulatedPhrase(**{f.name: getattr(bare, f.name) for f in fields(bare)})
        self.assertAlmostEqual(metric.score(empty), metric._spectral(empty) + 0.5)

    def test_zero_weight_keeps_spectral_score(self) -> None:
        metric = PerceptualMetric(
            phrase(), RATE, SPANS, "balanced", noisy=False, modulation=profile(cents=30.0)
        )
        self.assertIsNone(metric.modulation)
        bare = measure(synth(), RATE, SPANS)
        self.assertGreaterEqual(metric.score(bare), 0.0)


def lfo_raw() -> dict[str, float]:
    raw = {key: 0.5 for slot in (1, 2) for key in lfo_route_keys(slot)}
    for slot in (1, 2):
        raw.update(
            {
                f"LFO{slot}_SyncEn": 1.0,
                f"LFO{slot}_Loop": 0.0,
                f"LFO{slot}_Rate": 0.3,
                f"LFO{slot}_Wave": 0.0,
            }
        )
    return raw


class LfoStageTest(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = lfo_raw()
        self.calls: list[dict[str, float]] = []

    def probe(self, edits: Mapping[str, float]) -> PhraseFeatures:
        """Render a vibrato from any free-running LFO with a pitch-column route."""
        self.calls.append(dict(edits))
        state = {**self.raw, **edits}
        # The raw state keeps both LFOs tempo-synced, so only a stage-enabled LFO sounds.
        free = [slot for slot in (1, 2) if state[f"LFO{slot}_SyncEn"] == 0.0]
        if not free:
            return phrase()
        slot = free[0]
        pitch_route = lfo_route_keys(slot)[0]
        depth = state[pitch_route] - 0.5
        if abs(depth) < 1e-6:
            return phrase()
        # Route depth maps to peak-to-peak cents, as the stage assumes.
        return phrase(
            cents=round(depth * PITCH_CENTS_PER_DEPTH / 2, 4),
            hz=round(rate_hz(state[f"LFO{slot}_Rate"]), 4),
            shape=WAVE_NAMES.get(state[f"LFO{slot}_Wave"], "Sin"),
        )

    def metric(self, target: ModulationProfile) -> PerceptualMetric:
        return PerceptualMetric(
            phrase(),
            RATE,
            SPANS,
            "balanced",
            noisy=False,
            modulation=target,
            modulation_weight=1.0,
        )

    def test_stage_fits_vibrato_within_budget(self) -> None:
        target = profile(cents=30.0)
        metric = self.metric(target)
        base = phrase()
        anchor = Point({}, metric.score(base), 0.0, base)
        budget = 8
        points, trials, estimate = lfo_stage(
            self.raw, anchor, target, metric, self.probe, budget, 0.001
        )
        self.assertLessEqual(len(trials), budget)
        self.assertEqual(len(self.calls), len(trials))
        self.assertTrue(trials)
        self.assertTrue(all(row["stage"].startswith("lfo_") for row in trials))
        self.assertIn(estimate["slot"], (1, 2))
        self.assertTrue(points)
        best = min(points, key=lambda point: point.score)
        self.assertLess(best.score, anchor.score)

    def test_unmodulated_target_only_clears_routes(self) -> None:
        target = profile()
        metric = self.metric(target)
        base = phrase()
        anchor = Point({}, metric.score(base), 0.0, base)
        self.raw["Mx_Dot_10"] = 0.7
        points, trials, estimate = lfo_stage(self.raw, anchor, target, metric, self.probe, 8, 0.001)
        self.assertFalse(estimate["modulated"])
        self.assertEqual([row["stage"] for row in trials], ["lfo_clear"])
        self.assertEqual(trials[0]["edits"], {"Mx_Dot_10": 0.5})
        self.assertEqual(len(points), 1)

    def test_unmodulated_target_with_clear_routes_adds_no_trial(self) -> None:
        target = profile()
        metric = self.metric(target)
        base = phrase()
        anchor = Point({}, metric.score(base), 0.0, base)
        points, trials, _ = lfo_stage(self.raw, anchor, target, metric, self.probe, 8, 0.001)
        self.assertEqual((points, trials, self.calls), ([], [], []))


if __name__ == "__main__":
    unittest.main()
