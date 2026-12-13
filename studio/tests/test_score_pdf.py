import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from reportlab.pdfgen.canvas import Canvas  # type: ignore[import-untyped]

FIXTURES = Path(__file__).with_name("fixtures")


class ScorePdfTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def band_pdf(self) -> Path:
        """Write two full systems, an appendix, and two pages without music."""
        path = self.root / "Rehearsal.pdf"
        canvas = Canvas(str(path), pagesize=(595, 842), invariant=1)

        def system(top: int, chord: str, rows: list[tuple[int, int, str, str]]) -> None:
            canvas.setFont("Helvetica", 8)
            # One left barline, a slightly displaced duplicate and an inner segment.
            for start, end in [(0, 222), (0.3, 222.3), (10, 215)]:
                canvas.rect(60, 842 - top - end, 0.5, end - start, stroke=0, fill=1)
            canvas.drawString(140, 842 - top + 12, chord)
            for offset, lines, label, marker in rows:
                y = 842 - top - offset
                for i in range(lines):
                    canvas.rect(60, y - 3 * i - 0.3, 470, 0.3, stroke=0, fill=1)
                if label:
                    canvas.drawRightString(55, y - 9, label)
                canvas.drawString(180, y - 9, marker)

        canvas.drawString(40, 720, "Cover")
        canvas.showPage()
        system(
            70, "Cmaj7", [(0, 5, "Gt. I", "leadA"), (36, 6, "", "tabA"), (210, 4, "Ba.", "bassA")]
        )
        system(430, "Dmin7", [(0, 6, "Gt. I", "leadB"), (210, 5, "Ba.", "bassB")])
        canvas.showPage()
        system(
            70, "Fmaj7", [(0, 5, "Vo.", "voice"), (95, 6, "Gt. I", "extra"), (210, 4, "Ba.", "end")]
        )
        canvas.showPage()
        canvas.showPage()
        canvas.save()
        return path

    def run_parts(self, pdf: Path, output: Path, *options: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "score_pdf",
                "parts",
                str(pdf),
                "--output",
                str(output),
                *options,
            ],
            check=False,
            capture_output=True,
            text=True,
        )

    def test_prepare_refuses_zero_dpi_before_writing_a_preview(self) -> None:
        output = self.root / "preview"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "score_pdf",
                "prepare",
                str(self.band_pdf()),
                "--dpi",
                "0",
                "--output",
                str(output),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Expected a positive integer", result.stderr)
        self.assertFalse(output.exists())

    def test_parts_keep_only_selected_staves_and_chords_with_provenance(self) -> None:
        pdf = self.band_pdf()
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        output = self.root / "parts"
        result = self.run_parts(pdf, output, "--title", "Quartet")
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = json.loads((output / "manifest.json").read_bytes())
        self.assertEqual(manifest["source"], {"path": str(pdf.resolve()), "sha256": digest})
        self.assertEqual(hashlib.sha256(pdf.read_bytes()).hexdigest(), digest)
        self.assertEqual(manifest["title"], "Quartet")
        self.assertEqual(manifest["layout"], ["Gt. I", "Ba."])
        self.assertEqual(manifest["review_status"], "not_reviewed")
        self.assertEqual(manifest["skipped_pages"], [1, 4])
        self.assertEqual(
            manifest["skipped_systems"],
            [{"page": 3, "system": 1, "groups": ["Vo.", "Gt. I", "Ba."]}],
        )
        self.assertEqual([entry["part"] for entry in manifest["parts"]], ["Gt. I", "Ba."])
        markers = {"Gt. I": ["leadA", "tabA", "leadB"], "Ba.": ["bassA", "bassB"]}
        for entry in manifest["parts"]:
            name = entry["part"]
            path = output / entry["file"]
            self.assertEqual(entry["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(entry["groups"], [name])
            self.assertEqual(entry["systems"], 2)
            pages = PdfReader(path).pages
            self.assertEqual(entry["pages"], len(pages))
            text = "\n".join(page.extract_text() for page in pages)
            self.assertIn(f"Quartet - {name}", text)
            self.assertLess(text.index("Cmaj7"), text.index("Dmin7"))
            for part, cues in markers.items():
                for cue in cues:
                    self.assertEqual(text.count(cue), int(part == name), (name, cue))
            for skipped in ("Cover", "Fmaj7", "extra"):
                self.assertNotIn(skipped, text)

    def test_parts_join_uses_requested_order_and_default_title(self) -> None:
        pdf = self.band_pdf()
        output = self.root / "joined"
        result = self.run_parts(pdf, output, "--part", "Ba.+Gt. I")
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = json.loads((output / "manifest.json").read_bytes())
        self.assertEqual(manifest["title"], pdf.stem)
        (entry,) = manifest["parts"]
        self.assertEqual(entry["groups"], ["Ba.", "Gt. I"])
        text = "\n".join(page.extract_text() for page in PdfReader(output / entry["file"]).pages)
        self.assertIn("Rehearsal - Ba.+Gt. I", text)
        order = ["Cmaj7", "bassA", "leadA", "tabA", "Dmin7", "bassB", "leadB"]
        positions = [text.index(cue) for cue in order]
        self.assertEqual(positions, sorted(positions))

    def test_parts_unknown_join_member_does_not_publish_partial_output(self) -> None:
        output = self.root / "invalid"
        result = self.run_parts(self.band_pdf(), output, "--part", "Gt. I", "--part", "Ba.+Vo.")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Part not found: Ba.+Vo.", result.stderr)
        self.assertFalse(output.exists())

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
        subprocess.run([*command, *(["--midi"] if midi else [])], capture_output=True, check=True)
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

    def test_duplicate_measure_numbers_use_actual_containing_measure(self) -> None:
        source = (FIXTURES / "mid_measure_context.musicxml").read_text()
        start = source.index("<measure ")
        end = source.index("</measure>") + len("</measure>")
        second = source[start:end].replace('number="1"', 'number="1a"')
        (self.root / "duplicate_numbers.musicxml").write_text(source[:end] + second + source[end:])
        output = self.root / "duplicate-out"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "score_pdf",
                "analyze",
                str(self.root / "duplicate_numbers.musicxml"),
                "--output",
                str(output),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        keys = json.loads((output / "xml-analysis.json").read_bytes())["parts"][0]["key_signatures"]
        self.assertEqual(
            [(k["measure_index"], k["offset_in_measure"]) for k in keys],
            [(1, 0.0), (1, 2.0), (2, 0.0), (2, 2.0)],
        )

    def test_draft_midi_preserves_unverified_playback_status(self) -> None:
        result = self.analyze("repeat", midi=True)
        self.assertEqual(result["midi"]["status"], "draft")
        self.assertEqual(result["midi"]["playback_order"], "library-expanded; mapping not verified")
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

    def test_omr_publishes_musicxml_and_worker_log(self) -> None:
        image = self.root / "input.png"
        crop = b"fixture crop"
        image.write_bytes(crop)
        image_info = {"path": str(image.resolve()), "sha256": hashlib.sha256(crop).hexdigest()}
        source = {"page": 2, "image": image_info}
        image.with_suffix(".source.json").write_text(json.dumps(source), encoding="utf-8")
        xml = '<score-partwise version="4.0"/>\n'
        worker = self.root / "fake-homr"
        worker.write_text(
            "#!/bin/sh\n"
            f"printf '%s\\n' '{xml.rstrip()}' "
            '> "${3%.png}.musicxml"\n'
            "printf '%s\\n' 'fake worker finished' >&2\n",
            encoding="utf-8",
        )
        worker.chmod(0o700)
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
                "--homr-python",
                str(worker),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        manifest_path = output / "manifest.json"
        self.assertEqual(completed.stdout.strip(), str(manifest_path))
        manifest = json.loads(manifest_path.read_text())
        self.assertEqual(manifest["status"], "not_reviewed")
        self.assertEqual(manifest["image"], image_info)
        self.assertEqual(manifest["pdf_crop"], source)
        self.assertEqual((output / "crop.png").read_bytes(), crop)
        self.assertEqual(
            manifest["musicxml"],
            {"path": "crop.musicxml", "sha256": hashlib.sha256(xml.encode()).hexdigest()},
        )
        self.assertEqual((output / "crop.musicxml").read_text(), xml)
        self.assertEqual(manifest["log"], "homr.log")
        self.assertEqual((output / "homr.log").read_text(), "fake worker finished\n")
