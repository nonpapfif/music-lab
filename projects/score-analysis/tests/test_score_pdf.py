import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).with_name("fixtures")


class ScorePdfTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def analyze(self, name: str, *, midi: bool = False) -> dict[str, Any]:
        output = self.root / name
        command = [
            sys.executable,
            "-m",
            "score_pdf",
            "analyze",
            str(FIXTURES / f"{name}.musicxml"),
            "--output",
            str(output),
        ]
        subprocess.run(
            [*command, *(["--midi"] if midi else [])], capture_output=True, check=True
        )
        result = json.loads((output / "xml-analysis.json").read_bytes())
        self.assertEqual(
            result["source"]["sha256"],
            hashlib.sha256((FIXTURES / f"{name}.musicxml").read_bytes()).hexdigest(),
        )
        return result

    def test_analysis_preserves_voices_and_offsets(self) -> None:
        part = self.analyze("voice_gap")["parts"][0]
        self.assertEqual(part["measure_count"], 1)
        self.assertEqual(
            [(event["voice"], event["offset_in_measure"]) for event in part["events"]],
            [("1", 0.0), ("2", 0.0)],
        )

    def test_mixed_chord_ties_keep_evidence_and_block_midi(self) -> None:
        result = self.analyze("partial_chord_ties", midi=True)
        self.assertIn("mixed_chord_ties", {issue["kind"] for issue in result["issues"]})
        self.assertEqual(result["midi"]["status"], "blocked")
        self.assertFalse((self.root / "partial_chord_ties/draft.mid").exists())

    def test_key_and_clef_changes_keep_their_measure_offsets(self) -> None:
        context = self.analyze("mid_measure_context")["parts"][0]["context_changes"]
        self.assertEqual(
            [(change["field"], change["offset_in_measure"]) for change in context],
            [("clef", 0.0), ("key", 0.0), ("time", 0.0), ("clef", 2.0), ("key", 2.0)],
        )

    def test_draft_midi_preserves_unverified_playback_status(self) -> None:
        result = self.analyze("repeat", midi=True)
        self.assertEqual(result["midi"]["status"], "draft")
        self.assertEqual(
            result["midi"]["playback_order"], "library-expanded; mapping not verified"
        )
        self.assertEqual((self.root / "repeat/draft.mid").read_bytes()[:4], b"MThd")

    def test_omr_rejects_mismatched_crop_before_starting_the_worker(self) -> None:
        image = self.root / "crop.png"
        image.write_bytes(b"test")
        image.with_suffix(".source.json").write_text(
            json.dumps({"image": {"sha256": "0" * 64}}), encoding="utf-8"
        )
        output = self.root / "omr"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "score_pdf",
                "omr",
                str(image),
                "--output",
                str(output),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Crop sidecar does not match", completed.stderr)
        self.assertFalse(output.exists())
