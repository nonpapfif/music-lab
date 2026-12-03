import unittest

import numpy as np

from minifreak_lab.match_features import measure
from minifreak_lab.match_search_features import (
    classify_sound,
    measure_search,
    search_components,
)


class MatchSearchFeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rate = 48000
        self.timeline = np.arange(self.rate) / self.rate
        self.spans = ((0.05, 0.35), (0.45, 0.75))
        gate = ((self.timeline >= 0.05) & (self.timeline < 0.35)) | (
            (self.timeline >= 0.45) & (self.timeline < 0.75)
        )
        self.signal = 0.2 * gate * np.sin(2 * np.pi * 440 * self.timeline)

    def test_identical_and_gain_scaled_profiles(self) -> None:
        reference = measure(self.signal, self.rate, self.spans)
        scaled = measure(0.25 * self.signal, self.rate, self.spans)
        components = search_components(
            reference, scaled, measure_search(reference), measure_search(scaled)
        )
        for key, value in components.items():
            self.assertLess(value, 1e-7, key)
        self.assertNotIn("width", components)

    def test_shared_activity_ignores_noise_during_gap_but_not_wrong_pitch(self) -> None:
        # Same note timbre, untranslated accompaniment in the silent region.
        gap = (self.timeline > 0.8) & (self.timeline < 0.99)
        contaminated = self.signal + 0.25 * gap * np.sin(2 * np.pi * 1500 * self.timeline)
        target = measure(contaminated, self.rate, self.spans)
        right = measure(self.signal, self.rate, self.spans)
        wrong = measure(
            self.signal * np.cos(2 * np.pi * 260 * self.timeline), self.rate, self.spans
        )
        target_profile = measure_search(target)
        correct = search_components(target, right, target_profile, measure_search(right))
        incorrect = search_components(target, wrong, target_profile, measure_search(wrong))
        self.assertLess(correct["shared"], correct["baseline"])
        self.assertLess(correct["shared"], incorrect["shared"])
        self.assertLess(correct["coverage"], incorrect["coverage"])

    def test_motion_and_width_change(self) -> None:
        target = measure(np.stack((self.signal, self.signal)), self.rate, self.spans)
        modulated = self.signal * (0.6 + 0.4 * np.sin(2 * np.pi * 6 * self.timeline))
        altered = measure(np.stack((modulated, -modulated)), self.rate, self.spans)
        components = search_components(
            target, altered, measure_search(target), measure_search(altered)
        )
        self.assertGreater(components["motion"], 0)
        self.assertGreater(components["width"], 0.1)

    def test_short_phrase_is_finite(self) -> None:
        features = measure(np.full(512, 0.1), 48000, ((0.001, 0.008),))
        profile = measure_search(features)
        values = search_components(features, features, profile, profile)
        self.assertTrue(all(np.isfinite(value) for value in values.values()))
        self.assertTrue(all(abs(value) < 1e-7 for value in values.values()))

    def test_class_distances_use_acoustic_neighbors(self) -> None:
        def values(distance: float) -> dict[str, float]:
            return dict.fromkeys(("broad", "cepstral", "envelope", "motion"), distance)

        components = {
            "a": values(0.2),
            "b": values(0.25),
            "c": values(0.8),
            "d": values(0.9),
            "e": values(0.45),
            "f": values(0.5),
        }
        labels = {"a": "pad", "b": "pad", "c": "pad", "d": "pad", "e": "lead", "f": "lead"}
        classification = classify_sound(components, labels)
        self.assertLess(classification["pad"], classification["lead"])


if __name__ == "__main__":
    unittest.main()
