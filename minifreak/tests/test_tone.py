import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from minifreak_lab.__main__ import write_json
from minifreak_lab.experiments import DEFAULT_LIBRARY, PROJECT, freeze, read_json
from minifreak_lab.tone import assess, generate


class ToneTests(unittest.TestCase):
    def test_no_artifacts_on_ambiguous_intent_or_calibration_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch(
                "minifreak_lab.experiments.plugin_identity",
                return_value={"version": "4.0.2.6369"},
            ):
                plan = freeze(DEFAULT_LIBRARY, PROJECT / "recipes", root / "plan")
            calibration = root / "calibration.json"
            write_json(calibration, {"plan_sha256": "changed"})
            with patch("minifreak_lab.tone.invoke_worker") as plugin:
                for prompt, expected in (
                    ("dark bright bass", "needs_clarification"),
                    ("dark bass", "invalid_evidence"),
                ):
                    out = root / expected
                    self.assertEqual(generate(plan, calibration, prompt, out), expected)
                    self.assertEqual(read_json(out / "manifest.json")["status"], expected)
                    self.assertEqual(
                        {path.name for path in out.iterdir()}, {"intent.json", "manifest.json"}
                    )
                plugin.assert_not_called()

    def test_combined_candidate_must_pass_every_axis_at_both_pitches(self) -> None:
        baseline = {"complete": True, "min": 10, "max": 12}
        notes = {str(note): {"baseline": baseline} for note in (36, 48)}
        selection = {
            "brightness": {"metric": "centroid", "direction": "lower", "notes": notes},
            "release": {"metric": "release", "direction": "higher", "notes": notes},
        }
        rows = {
            note: [
                {
                    "status": "ok",
                    "metrics": {
                        "centroid": {"status": "ok", "value": 8},
                        "release": {"status": "ok", "value": 15 if note == 36 else 11},
                    },
                }
                for _ in range(3)
            ]
            for note in (36, 48)
        }
        result = assess(selection, rows, 3)
        self.assertTrue(result["brightness"]["passed"])
        self.assertTrue(result["release"]["notes"]["36"]["passed"])
        self.assertFalse(result["release"]["passed"])
