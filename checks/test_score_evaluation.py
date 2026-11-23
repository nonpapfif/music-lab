"""Verify real score evidence metrics and the native candidate boundary."""

import unittest

from musiccopy.verification import check_real_score as evaluator


def notes(duration: float = 0.1) -> list[dict]:
    return [
        {"pitch": 60 + index, "start_seconds": index / 2, "end_seconds": index / 2 + duration}
        for index in range(10)
    ]


class ScoreComparisonTests(unittest.TestCase):
    def test_release_gate_rejects_long_notes_with_correct_onsets(self) -> None:
        result = evaluator.comparison(notes(5), notes(), details=False)
        self.assertEqual(result["precision"], 1)
        self.assertEqual(result["recall"], 1)
        self.assertEqual(result["median_onset_error_ms"], 0)
        self.assertEqual(result["median_release_error_ms"], 4900)
        self.assertFalse(result["passed"])

    def test_required_role_rejects_missing_riff_despite_passing_recall(self) -> None:
        candidate = notes()[:6]
        self.assertTrue(evaluator.comparison(candidate, notes(), details=True)["passed"])
        result = evaluator.comparison(
            candidate, notes(), details=True, essential_roles={"riff": [[6, 7], [8, 9]]}
        )
        self.assertEqual(result["missing_essential_roles"], ["riff"])
        self.assertFalse(result["passed"])

    def test_essential_role_accepts_a_frozen_alternative(self) -> None:
        result = evaluator.comparison(
            notes()[:6], notes(), details=True, essential_roles={"riff": [[6, 7], [4, 5]]}
        )
        self.assertTrue(result["passed"])
        self.assertTrue(result["essential_roles_reviewed"])
