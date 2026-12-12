import argparse
import itertools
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

    def test_systems_follow_system_lines(self) -> None:
        st = [
            (0.0, 10.0, 5),
            (20.0, 30.0, 6),
            (40.0, 50.0, 4),
            (100.0, 110.0, 5),
            (120.0, 130.0, 1),
        ]
        found = score_parts.systems(st, [(0.0, 50.0), (100.0, 131.0)])
        self.assertEqual(found, [st[:3], st[3:]])

    def test_system_bounds_keep_outer_lines(self) -> None:
        boxes = [(52.0, 0.0, 52.5, 100.0), (52.0, 20.0, 52.5, 90.0), (52.0, 200.0, 52.5, 300.0)]
        self.assertEqual(score_parts.system_bounds(boxes, 52.0), [(0.0, 100.0), (200.0, 300.0)])

    def test_system_bounds_keep_one_of_near_duplicates(self) -> None:
        boxes = [(52.0, 100.0, 52.5, 200.0), (52.0, 100.2, 52.5, 200.2)]
        self.assertEqual(score_parts.system_bounds(boxes, 52.0), [(100.0, 200.0)])

    def test_system_bounds_keep_one_of_chained_near_duplicates(self) -> None:
        for step, k, keep in ((0.2, 2, (100.4, 200.8)), (0.4, 1, (100.0, 200.0))):
            boxes = [(52.0, 100.0 + d * step, 52.5, 200.0 + d * step * k) for d in range(3)]
            for order in itertools.permutations(boxes):
                self.assertEqual(score_parts.system_bounds(list(order), 52.0), [keep])

    def test_chained_duplicates_with_shorter_middle_line_make_one_system(self) -> None:
        lines = [(100.0, 200.0), (100.4, 200.3), (100.8, 200.8)]
        boxes = [(52.0, top, 52.5, bottom) for top, bottom in lines]
        bounds = score_parts.system_bounds(boxes, 52.0)
        staves = [(105.0, 120.0, 5), (155.0, 170.0, 5)]
        self.assertEqual(score_parts.systems(staves, bounds), [staves])

    def test_short_line_inside_a_duplicate_cluster_is_dropped(self) -> None:
        lines = [(100.0, 200.2), (99.6, 199.7), (99.3, 170.0)]
        boxes = [(52.0, top, 52.5, bottom) for top, bottom in lines]
        self.assertEqual(score_parts.system_bounds(boxes, 52.0), [(100.0, 200.2)])

    def test_groups_join_staves_by_nearest_label(self) -> None:
        system = [(0.0, 10.0, 5), (20.0, 30.0, 5), (40.0, 50.0, 6), (60.0, 70.0, 5)]
        labels = [(5.0, "Vo."), (35.0, "Gt. I"), (65.0, "Dr.")]
        found, names = score_parts.groups(system, labels)
        self.assertEqual(names, ["Vo.", "Gt. I", "Dr."])
        self.assertEqual(
            [(g[0], g[1], g[3]) for g in found], [(0.0, 10.0, 1), (20.0, 50.0, 2), (60.0, 70.0, 1)]
        )
        self.assertEqual([g[2] for g in found], ["G0", "G1", "G2"])

    def test_roles_accept_unread_glyphs(self) -> None:
        self.assertEqual(
            [
                score_parts.role(n)
                for n in ["E.G.1", "Gt. II", "?ey.3", "Pf.", "Perc.", "Drs.", "Vo."]
            ],
            ["guitar", "guitar", "keys", "keys", "drums", "drums", ""],
        )

    def test_default_parts_combine_guitars_keys_and_drums(self) -> None:
        names = ["Vo.", "Key.1", "Key.2", "E.G.1", "E.G.2", "E.B.", "Perc.", "Drs."]
        self.assertEqual(
            score_parts.default_parts(names),
            [
                ("E.G.1", [3]),
                ("E.G.2", [4]),
                ("Guitars", [3, 4]),
                ("E.B.", [5]),
                ("Keys", [1, 2]),
                ("Drums", [6, 7]),
            ],
        )

    def test_requested_parts_accept_presets_and_joins(self) -> None:
        names = ["Vo.", "Gt. I", "Gt. II", "Pf.", "Ba."]
        self.assertEqual(
            score_parts.requested_parts(names, ["keys", "Gt. II+Ba."]),
            [("Keys", [3]), ("Gt. II+Ba.", [2, 4])],
        )
        with self.assertRaises(ValueError):
            score_parts.requested_parts(names, ["Gt. III"])

    def test_requested_parts_merge_repeats_and_refuse_file_clashes(self) -> None:
        names = ["Gt. I", "Gt. II", "G.t. I"]
        self.assertEqual(
            score_parts.requested_parts(names, ["guitars", "Guitars", "Gt. I", "Gt. I"]),
            [("Guitars", [0, 1]), ("Gt. I", [0])],
        )

    def test_layout_names_stay_unique(self) -> None:
        page = argparse.Namespace(names=[["A", "A", "A"]], number=0, systems=1)
        self.assertEqual(score_parts.band_layout([page]), (3, ["A", "A (2)", "A (3)"]))  # type: ignore[list-item]

    def test_blank_pdf_has_no_systems(self) -> None:
        args = argparse.Namespace(
            pdf=self.blank_pdf(), output=self.root / "out", part=None, title=None
        )
        with self.assertRaisesRegex(ValueError, "No band-score systems found"):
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
