import json
import unittest
from pathlib import Path

from arrangement.domain import Record
from rearrange import arrange

STUDIO = Path(__file__).resolve().parents[1]


def source() -> Record:
    data = json.loads((STUDIO / "examples" / "passage.json").read_text())
    for phrase in data["phrases"]:
        if phrase["id"] == "pulse":
            phrase["role"] = "bass"
            phrase["cells"] = [[36], [], [43], []] + phrase["cells"][4:]
        if phrase["id"] == "color":
            phrase["cells"] = [[36, 60, 64], [], [43, 59, 62], []] + phrase["cells"][4:]
    return data


def profile(with_bass: bool) -> Record:
    data = json.loads((STUDIO / "profiles" / "five-piece.json").read_text())
    data["players"] = [p for p in data["players"] if with_bass or p["instrument"] != "bass"]
    return data


def keys_bar(rows: list[Record], bar: int) -> Record:
    return next(r for r in rows if r["instrument"] == "keys" and r["bar"] == bar)


class KeysBassDoublingTest(unittest.TestCase):
    def test_bass_player_removes_doubled_low_notes(self) -> None:
        row = keys_bar(arrange(source(), profile(True)), 1)
        self.assertEqual(row["cells"][:4], [[60, 64], [], [59, 62], []])
        self.assertEqual(row["technique"][0]["hands"], [[], [60, 64]])
        self.assertIn("bass doubling removed", row["changes"])

    def test_no_bass_player_keeps_low_notes(self) -> None:
        row = keys_bar(arrange(source(), profile(False)), 1)
        self.assertEqual(row["cells"][:4], [[36, 60, 64], [], [43, 59, 62], []])
        self.assertNotIn("bass doubling removed", row["changes"])

    def test_only_doubled_note_is_kept(self) -> None:
        data = source()
        for phrase in data["phrases"]:
            if phrase["id"] == "color":
                phrase["cells"] = [[36], [], [43], []] + phrase["cells"][4:]
        row = keys_bar(arrange(data, profile(True)), 1)
        self.assertEqual(row["cells"][:4], [[36], [], [43], []])
