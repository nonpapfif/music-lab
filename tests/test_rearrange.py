import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from arrangement.domain import Record
from rearrange import arrange, midi, parts, score_xml

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def load(name: str) -> Record:
    return json.loads((EXAMPLES / f"{name}.json").read_text())


class ArrangementTest(unittest.TestCase):
    def test_profiles(self) -> None:
        source = load("passage")
        for name, lead in (("two-guitars", "Guitar 1"), ("two-keys", "Keys 1")):
            profile = load(name)
            rows = arrange(source, profile)
            indexed = {row["phrase"]: row for row in rows}
            self.assertEqual(indexed["opening"]["player"], lead)
            self.assertEqual(indexed["tail"]["status"], "missing_evidence")
            self.assertTrue(all(r["status"] == "assigned" for r in rows if r["required"]))
            tracks = list(parts(source, profile, rows))
            xml = ET.fromstring(score_xml(source["title"], source["tempo"], tracks, rows))
            self.assertEqual(len(xml.findall("part")), 3)
            self.assertEqual(len(xml.findall("part/measure")), 24)
            words = xml.findall(".//direction-type/words")
            self.assertEqual([word.text for word in words], ["Unverified: harmony (tail)"])
            self.assertIsNotNone(xml.find("part/measure[@number='2']/direction"))
            self.assertEqual(indexed["harmony-4"]["status"], "source_rest")
            for measure in xml.findall("part/measure"):
                self.assertEqual(
                    sum(
                        int(note.findtext("duration", "0"))
                        for note in measure.findall("note")
                        if note.find("chord") is None
                    ),
                    4,
                )
            self.assertEqual(
                midi(source["tempo"], tracks)[:14], bytes.fromhex("4d54686400000006000100030060")
            )

    def test_required_priority_and_uncertainty(self) -> None:
        source = load("passage")
        profile = load("two-guitars")
        profile["players"] = [profile["players"][2]]
        color = next(p for p in source["phrases"] if p["id"] == "color")
        source["phrases"].remove(color)
        source["phrases"].insert(0, color)
        source["phrases"].append(dict(color, id="silence", cells=[[], [], [], []]))
        rows = arrange(source, profile)
        statuses = {row["phrase"]: row["status"] for row in rows}
        tracks = list(parts(source, profile, rows))
        xml = ET.fromstring(score_xml(source["title"], source["tempo"], tracks, rows))
        words = xml.findall("part/measure[@number='1']/direction/direction-type/words")
        self.assertEqual([w.text for w in words], ["Required phrase omitted: pulse (pulse)"])
        self.assertEqual(statuses["opening"], "assigned")
        self.assertEqual(statuses["color"], "player_busy")
        self.assertEqual(statuses["pulse"], "no_capable_player")
        self.assertEqual(statuses["silence"], "source_rest")

    def test_invalid_input_cli(self) -> None:
        for field, value in (
            ("required", "false"),
            ("cells", [[11], [], [], []]),
            ("level", True),
            ("cells", [[{}], [], [], []]),
        ):
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as tmp:
                source = load("passage")
                source["phrases"][0][field] = value
                path = Path(tmp) / "source.json"
                path.write_text(json.dumps(source))
                result = subprocess.run(
                    [
                        sys.executable,
                        str(EXAMPLES.parent / "rearrange.py"),
                        str(path),
                        str(EXAMPLES / "two-keys.json"),
                        str(Path(tmp) / "out"),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(source["phrases"][0]["id"], result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_cli_failures_share_audit_outside_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = directory / "source.json"
            profile = directory / "profile.json"
            output = directory / "artifacts"
            for phase in (
                "read_source",
                "read_profile",
                "validate_arrangement",
                "render_arrangement",
            ):
                if phase == "read_profile":
                    source.write_text((EXAMPLES / "passage.json").read_text())
                    profile.write_text("{")
                if phase == "validate_arrangement":
                    profile.write_text("{}")
                if phase == "render_arrangement":
                    profile.write_text((EXAMPLES / "two-keys.json").read_text())
                    output.write_text("occupied")
                result = subprocess.run(
                    [
                        sys.executable,
                        str(EXAMPLES.parent / "rearrange.py"),
                        str(source),
                        str(profile),
                        str(output),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(result.returncode, 0)
                records = [
                    json.loads(line)
                    for line in (directory / "audit.jsonl").read_text().splitlines()
                ]
                self.assertEqual(records[-1]["operation"], phase)
                self.assertEqual(records[-1]["status"], "failed")
                self.assertIn(records[-1]["job"], result.stderr)
                self.assertNotIn(str(directory), records[-1]["message"])
                self.assertFalse(output.is_dir())
            self.assertEqual(len({r["job"] for r in records}), 4)
