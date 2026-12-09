import argparse
import tempfile
import unittest
from pathlib import Path

import pypdfium2 as pdfium

import score_parts


def rule(y: float) -> score_parts.Box:
    return (50.0, y, 500.0, y + 0.5)


def staff(top: float, lines: int) -> list[score_parts.Box]:
    return [rule(top + 3 * i) for i in range(lines)]


class ScorePartsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def blank_pdf(self) -> Path:
        path = self.root / "blank.pdf"
        document = pdfium.PdfDocument.new()
        document.new_page(595, 842)
        document.save(path)
        return path

    def test_staves_group_close_lines(self) -> None:
        boxes = [*staff(100, 5), *staff(200, 6), (10.0, 0.0, 20.0, 50.0)]
        found = score_parts.staves(boxes)
        self.assertEqual([s[2] for s in found], [5, 6])
        self.assertEqual(found[1][0], 200.0)
        self.assertEqual(found[1][1], 200.0 + 15 + 1)

    def test_systems_split_after_each_bass_staff(self) -> None:
        st = [
            (0.0, 10.0, 5),
            (20.0, 30.0, 6),
            (40.0, 50.0, 4),
            (100.0, 110.0, 5),
            (120.0, 130.0, 6),
            (140.0, 150.0, 4),
        ]
        found = score_parts.systems(st)
        self.assertEqual([len(s) for s in found], [3, 3])
        self.assertEqual(found[1][0], st[3])

    def test_groups_name_guitar_and_bass_pairs(self) -> None:
        system = [
            (0.0, 10.0, 5),
            (20.0, 30.0, 6),
            (40.0, 50.0, 5),
            (60.0, 70.0, 6),
            (80.0, 90.0, 4),
            (95.0, 99.0, 1),
        ]
        found = score_parts.groups(system)
        self.assertEqual([g[2] for g in found], ["E.G.1", "E.G.2", "g4", "g5"])
        self.assertEqual(found[0][:2], (0.0, 30.0))

    def test_groups_bass_pair(self) -> None:
        found = score_parts.groups([(0.0, 10.0, 5), (20.0, 30.0, 4)])
        self.assertEqual(found, [(0.0, 30.0, "E.B.")])

    def test_blank_pdf_has_no_systems(self) -> None:
        args = argparse.Namespace(
            pdf=self.blank_pdf(), output=self.root / "out", part=None, title=None
        )
        with self.assertRaisesRegex(ValueError, "No band-score systems with tablature found"):
            score_parts.parts(args)
        self.assertFalse(args.output.exists())

    def test_existing_output_is_refused(self) -> None:
        output = self.root / "out"
        output.mkdir()
        args = argparse.Namespace(pdf=self.blank_pdf(), output=output, part=None, title=None)
        with self.assertRaises(FileExistsError):
            score_parts.parts(args)


if __name__ == "__main__":
    unittest.main()
