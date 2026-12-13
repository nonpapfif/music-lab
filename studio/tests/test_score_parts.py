import argparse
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from pypdf import PdfReader
from reportlab.pdfgen.canvas import Canvas  # type: ignore[import-untyped]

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
        found = score_parts.band_layout([page])  # type: ignore[list-item]
        self.assertEqual(found, (3, ["A", "A (2)", "A (3)"], ["A", "A", "A"]))

    def test_system_bounds_reject_short_wide_and_interior_marks(self) -> None:
        boxes = [
            (60.0, 10.0, 60.5, 70.0),  # Exactly 60 points: not a full-system bar.
            (60.0, 90.0, 63.0, 190.0),  # A wide brace.
            (68.0, 280.0, 68.5, 380.0),  # Too far right of the stave origin.
            (67.9, 425.0, 68.4, 510.0),
        ]
        self.assertEqual(score_parts.system_bounds(boxes, 60.0), [(425.0, 510.0)])

    def test_two_point_staff_tolerance_is_inclusive_at_both_ends(self) -> None:
        staves = [(98.0, 111.0, 5), (130.0, 146.0, 6), (192.0, 202.0, 4)]
        self.assertEqual(score_parts.systems(staves, [(100.0, 200.0)]), [staves])
        self.assertEqual(score_parts.systems(staves, [(100.1, 200.0)]), [staves[1:]])
        self.assertEqual(score_parts.systems(staves, [(100.0, 199.9)]), [staves[:2]])
        self.assertEqual(score_parts.systems(staves, [(100.1, 199.9)]), [])

    def test_unlabelled_system_keeps_each_staff_separate(self) -> None:
        groups, names = score_parts.groups([(0.0, 13.0, 5), (56.0, 72.0, 6)], [])
        self.assertEqual(names, ["", ""])
        self.assertEqual(groups, [(0.0, 13.0, "G0", 1), (56.0, 72.0, "G1", 1)])

    def form_pdf(self, labels: tuple[str, str], *, nested: bool = False) -> Path:
        path = self.root / "form.pdf"
        canvas = Canvas(str(path), pagesize=(595, 842), invariant=1)
        canvas.beginForm("system")
        canvas.setFont("Helvetica", 8)
        canvas.rect(60, 500, 0.5, 222, stroke=0, fill=1)
        for label, y, cue in zip(labels, (722, 512), ("upper", "lower")):
            for i in range(5):
                canvas.rect(60, y - 3 * i - 0.3, 470, 0.3, stroke=0, fill=1)
            canvas.drawRightString(55, y - 9, label)
            canvas.drawString(180, y - 9, cue)
        canvas.endForm()
        if nested:
            canvas.beginForm("wrapper")
            canvas.doForm("system")
            canvas.endForm()
        canvas.doForm("wrapper" if nested else "system")
        canvas.showPage()
        canvas.save()
        return path

    def test_fragmented_labels_and_dynamics_stay_with_the_correct_part(self) -> None:
        pdf = self.root / "duo.pdf"
        canvas = Canvas(str(pdf), pagesize=(595, 842), invariant=1)
        canvas.setFont("Helvetica", 8)
        canvas.rect(60, 500, 0.5, 222, stroke=0, fill=1)
        for y in (722, 540, 512):
            for i in range(5):
                canvas.rect(60, y - 3 * i - 0.3, 470, 0.3, stroke=0, fill=1)
        canvas.drawString(6, 713, "99")  # Outside the left-label region.
        canvas.drawString(39, 713, "Gt.")
        canvas.drawString(54, 713, "I")
        canvas.rect(36, 531, 3, 5, stroke=0, fill=1)  # Unrecognized first glyph of "Key."
        canvas.drawString(41, 531, "ey.")
        canvas.drawString(222, 683, "lyric")
        canvas.drawString(238, 683, "s")
        canvas.rect(225, 680, 18, 0.5, stroke=0, fill=1)
        canvas.drawString(300, 520, "mf")  # Between the two keyboard staves.
        canvas.drawString(110, 491, "dim")  # Just below the bottom staff.
        canvas.drawString(250, 38, "Footer")
        canvas.showPage()
        canvas.save()

        output = self.root / "duo"
        score_parts.parts(argparse.Namespace(pdf=pdf, output=output, part=None, title=None))
        manifest = json.loads((output / "manifest.json").read_bytes())
        self.assertEqual(manifest["layout"], ["Gt. I", "?ey."])
        self.assertEqual([p["part"] for p in manifest["parts"]], ["Gt. I", "Keys"])
        guitar = PdfReader(output / "GtI.pdf").pages[0].extract_text()
        keys = PdfReader(output / "Keys.pdf").pages[0].extract_text()
        self.assertIn("lyric", guitar)
        self.assertNotIn("lyric", keys)
        for dynamic in ("mf", "dim"):
            self.assertIn(dynamic, keys)
            self.assertNotIn(dynamic, guitar)
        self.assertNotIn("Footer", guitar + keys)

    def system_pdf(self, pages: list[tuple[str, str]]) -> Path:
        path = self.root / "systems.pdf"
        canvas = Canvas(str(path), pagesize=(595, 842), invariant=1)
        for number, labels in enumerate(pages, 1):
            canvas.setFont("Helvetica", 8)
            canvas.rect(60, 500, 0.5, 222, stroke=0, fill=1)
            for label, y, cue in zip(labels, (722, 512), ("guitar", "bass")):
                for i in range(5):
                    canvas.rect(60, y - 3 * i - 0.3, 470, 0.3, stroke=0, fill=1)
                canvas.drawRightString(55, y - 9, label)
                canvas.drawString(180, y - 9, f"{cue}{number}")
            canvas.showPage()
        canvas.save()
        return path

    def run_parts(self, pdf: Path, part: list[str] | None = None) -> tuple[Path, dict[str, Any]]:
        output = self.root / "out"
        score_parts.parts(argparse.Namespace(pdf=pdf, output=output, part=part, title=None))
        return output, json.loads((output / "manifest.json").read_bytes())

    def page_text(self, path: Path) -> str:
        return "".join(p.extract_text() for p in PdfReader(path).pages)

    def test_labels_printed_only_on_the_first_page_name_every_system(self) -> None:
        pdf = self.system_pdf([("Gt. I", "Ba."), ("", ""), ("", "")])
        output, manifest = self.run_parts(pdf)
        self.assertEqual(manifest["layout"], ["Gt. I", "Ba."])
        self.assertEqual(
            [(p["part"], p["systems"]) for p in manifest["parts"]], [("Gt. I", 3), ("Ba.", 3)]
        )
        self.assertEqual(manifest["skipped_systems"], [])
        guitar = self.page_text(output / "GtI.pdf")
        bass = self.page_text(output / "Ba.pdf")
        for n in (1, 2, 3):
            self.assertIn(f"guitar{n}", guitar)
            self.assertNotIn(f"bass{n}", guitar)
            self.assertIn(f"bass{n}", bass)

    def test_system_with_swapped_labels_is_skipped(self) -> None:
        pdf = self.system_pdf([("Gt. I", "Ba."), ("Gt. I", "Ba."), ("Ba.", "Gt. I")])
        output, manifest = self.run_parts(pdf, ["Gt. I"])
        guitar = self.page_text(output / "GtI.pdf")
        self.assertIn("guitar1", guitar)
        self.assertIn("guitar2", guitar)
        self.assertNotIn("guitar3", guitar)
        self.assertNotIn("bass", guitar)
        self.assertEqual(manifest["parts"][0]["systems"], 2)
        self.assertEqual(
            manifest["skipped_systems"], [{"page": 3, "system": 1, "groups": ["Ba.", "Gt. I"]}]
        )

    def test_fuller_or_unread_labels_still_fit_the_layout(self) -> None:
        bases = ["Gt. I", "Ba."]
        fit = score_parts.fits
        self.assertTrue(fit(["Electric Guitar", "?a."], bases))
        self.assertTrue(fit(["", "Ba."], bases))
        self.assertFalse(fit(["Ba.", "Gt. I"], bases))
        self.assertFalse(fit(["Gt. I"], bases))

    def test_no_default_instrument_does_not_create_empty_output(self) -> None:
        pdf = self.form_pdf(("Vo.", "Cho."))
        output = self.root / "out"
        with self.assertRaisesRegex(ValueError, "No guitar, bass, keys or drums"):
            score_parts.parts(argparse.Namespace(pdf=pdf, output=output, part=None, title=None))
        self.assertFalse(output.exists())

    def test_form_strips_remove_the_other_instrument(self) -> None:
        pdf = self.form_pdf(("Gt. I", "Ba."))
        output = self.root / "out"
        score_parts.parts(argparse.Namespace(pdf=pdf, output=output, part=["Ba."], title=None))
        text = PdfReader(output / "Ba.pdf").pages[0].extract_text()
        self.assertIn("lower", text)
        self.assertNotIn("upper", text)
        self.assertNotIn("Gt. I", text)

    def test_deeply_nested_form_is_refused_before_publication(self) -> None:
        pdf = self.form_pdf(("Gt. I", "Ba."), nested=True)
        output = self.root / "out"
        with self.assertRaisesRegex(ValueError, "Form nesting"):
            score_parts.parts(argparse.Namespace(pdf=pdf, output=output, part=None, title=None))
        self.assertFalse(output.exists())

    def test_distinct_labels_with_colliding_file_names_do_not_overwrite(self) -> None:
        pdf = self.form_pdf(("Gt. I", "Gt I"))
        output = self.root / "out"
        with self.assertRaisesRegex(ValueError, "Parts share an output file name"):
            score_parts.parts(argparse.Namespace(pdf=pdf, output=output, part=None, title=None))
        self.assertFalse(output.exists())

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
