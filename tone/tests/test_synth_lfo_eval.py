import copy
import unittest
from typing import Any

from minifreak_lab.match_modulation import rate_hz, rate_value
from research.synth_lfo_eval import accept_lfo, lfo_errors

TRUTH = {
    "kind": "lfo",
    "slot": 2,
    "destination": "timbre",
    "wave": "Saw",
    "rate": 0.4,
    "route": "Mx_Dot_14",
    "amount": 0.35,
    "depth": 0.3,
}


def lfo(slot: int, route: int, amount: float, **extra: float) -> dict[str, float]:
    settings = {f"Mx_Dot_{key}": 0.5 for key in range(4, 20)}
    settings.update(
        {
            f"Mx_Dot_{route}": amount,
            f"LFO{slot}_Rate": 0.4,
            f"LFO{slot}_Wave": 2 / 8,
            f"LFO{slot}_SyncEn": 0.0,
        }
    )
    settings.update({f"LFO{slot}_{key}": value for key, value in extra.items()})
    return settings


class LfoErrorsTest(unittest.TestCase):
    def assertErrors(self, actual: dict[str, float], expected: dict[str, float]) -> None:
        self.assertEqual(actual.keys(), expected.keys())
        for key, value in expected.items():
            self.assertAlmostEqual(actual[key], value, places=9, msg=key)

    def test_exact_route_on_either_slot_has_no_error(self) -> None:
        zero = dict.fromkeys(
            ("rate_error", "destination_error", "wave_error", "depth_error", "lfo_error"), 0.0
        )
        self.assertErrors(lfo_errors(lfo(2, 14, 0.35), TRUTH), zero)
        self.assertErrors(lfo_errors(lfo(1, 10, 0.65), TRUTH), zero)

    def test_rate_error_uses_log_frequency(self) -> None:
        doubled = rate_value(2 * rate_hz(0.4))
        errors = lfo_errors(lfo(2, 14, 0.35, Rate=doubled), TRUTH)
        self.assertAlmostEqual(errors["rate_error"], 0.5, places=6)

    def test_wrong_destination_costs_true_depth(self) -> None:
        errors = lfo_errors(lfo(2, 15, 0.4), TRUTH)
        self.assertEqual(errors["destination_error"], 1.0)
        self.assertAlmostEqual(errors["depth_error"], 0.3)
        self.assertAlmostEqual(errors["lfo_error"], 0.325)

    def test_absent_route_is_full_error(self) -> None:
        # The Envelope row (Mx_Dot_4..7) is not an LFO route.
        settings = lfo(2, 14, 0.504)
        settings["Mx_Dot_6"] = 0.9
        errors = lfo_errors(settings, TRUTH)
        self.assertEqual(
            [errors[k] for k in ("rate_error", "destination_error", "wave_error")], [1.0] * 3
        )
        self.assertAlmostEqual(errors["depth_error"], 0.3)
        self.assertAlmostEqual(errors["lfo_error"], 0.825)

    def test_synced_lfo_has_full_rate_error(self) -> None:
        errors = lfo_errors(lfo(2, 14, 0.35, SyncEn=1.0), TRUTH)
        self.assertEqual(errors["rate_error"], 1.0)
        self.assertAlmostEqual(errors["lfo_error"], 0.25)

    def test_unmodulated_reports_strongest_spurious_depth(self) -> None:
        none = {"kind": "none"}
        settings = lfo(1, 9, 0.6)
        settings["Mx_Dot_13"] = 0.45
        settings["Mx_Dot_5"] = 1.0
        self.assertAlmostEqual(lfo_errors(settings, none)["spurious_depth"], 0.2)
        self.assertEqual(lfo_errors({}, none), {"spurious_depth": 0.0})


def stat(delta: float, upper: float) -> dict[str, Any]:
    return {"delta": delta, "ci95": [delta - 0.01, upper]}


PASSING: dict[str, Any] = {
    "lfo": {
        "lfo_error": stat(-0.1, -0.02),
        "clean_modaware": stat(-0.05, -0.01),
        "clean_balanced": stat(0.0, 0.005),
    },
    "none": {"clean_balanced": stat(0.001, 0.008), "clean_modaware": stat(0.002, 0.009)},
    "final_validation_failures": 0,
}


class AcceptLfoTest(unittest.TestCase):
    def test_passing_comparison_is_accepted(self) -> None:
        self.assertTrue(accept_lfo(PASSING))

    def test_each_failure_branch_rejects(self) -> None:
        cases: list[tuple[tuple[str, ...], Any]] = [
            (("lfo", "lfo_error", "delta"), 0.0),
            (("lfo", "lfo_error", "ci95"), [-0.2, 0.0]),
            (("lfo", "clean_modaware", "delta"), 0.0),
            (("lfo", "clean_modaware", "ci95"), [-0.2, 0.001]),
            (("lfo", "clean_balanced", "ci95"), [-0.1, 0.01]),
            (("none", "clean_balanced", "delta"), 0.0021),
            (("none", "clean_balanced", "ci95"), [0.0, 0.01]),
            (("none", "clean_modaware", "delta"), 0.0021),
            (("none", "clean_modaware", "ci95"), [0.0, 0.01]),
            (("final_validation_failures",), 1),
        ]
        for path, value in cases:
            with self.subTest(path=path):
                comparison = copy.deepcopy(PASSING)
                target = comparison
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                self.assertFalse(accept_lfo(comparison))

    def test_missing_subset_rejects(self) -> None:
        self.assertFalse(accept_lfo({k: v for k, v in PASSING.items() if k != "none"}))


if __name__ == "__main__":
    unittest.main()
