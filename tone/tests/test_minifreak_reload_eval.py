import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.evaluate_minifreak_reload import (
    baseline_rms,
    partition_rates,
    proposed_rms,
    select_paths,
    volume_edit,
)


class EvaluationTest(unittest.TestCase):
    def test_sample_excludes_tuning_names_and_duplicate_settings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = {
                "a.vstpreset": ("Celestial", 0.0),
                "b.vstpreset": ("Test one", 0.2),
                "c.vstpreset": ("Duplicate", 0.2),
                "d.vstpreset": ("Test two", 0.8),
            }
            for filename in library:
                (root / filename).touch()

            def state(path: Path) -> SimpleNamespace:
                name, value = library[path.name]
                return SimpleNamespace(name=name, values={"Preset_Volume": value})

            with patch("scripts.evaluate_minifreak_reload.read_preset", side_effect=state):
                paths = select_paths(root, 10, 42)
                self.assertEqual(paths, select_paths(root, 10, 42))
                self.assertEqual({p.name for p in paths}, {"b.vstpreset", "d.vstpreset"})

    def test_volume_edits_are_exactly_six_discrete_steps(self) -> None:
        for index in range(29):
            with self.subTest(index=index):
                result = volume_edit(index / 28)
                self.assertGreaterEqual(result, 0)
                self.assertLessEqual(result, 1)
                self.assertAlmostEqual(abs(result * 28 - index), 6)

    def test_partition_metrics_for_perfectly_stable_signal(self) -> None:
        for rule in (baseline_rms, proposed_rms):
            with self.subTest(rule=rule):
                self.assertEqual(
                    partition_rates([-30.0] * 10, rule),
                    {
                        "false_failure": 0.0,
                        "miss_3db": 0.0,
                        "miss_6db": 0.0,
                        "miss_one_6db": 1.0,
                    },
                )

    def test_historical_celestial_pool_partition(self) -> None:
        # Rounded from a partition of the historical 20-take unchanged pool.
        before = [-31.201, -31.477, -30.525, -31.343, -30.964]
        after = [-31.411, -32.736, -32.309, -33.236, -32.756]
        self.assertFalse(baseline_rms(before, after))
        self.assertTrue(proposed_rms(before, after))
        self.assertFalse(proposed_rms(before, [v - 3 for v in after]))

    def test_large_pre_save_outlier_does_not_mask_group_change(self) -> None:
        self.assertFalse(proposed_rms([0.0] * 4 + [60.0], [-6.0] * 5))


if __name__ == "__main__":
    unittest.main()
