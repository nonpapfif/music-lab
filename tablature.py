"""Export the allocator's verified string/fret pairs as individual tab parts."""

from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from arrangement_domain import Record
from notation import element
from score_clock import ScoreClock


def tab_xml(score: bytes, instrument: str) -> bytes:
    root = ET.fromstring(score)
    name = root.find("part-list/score-part/part-name")
    assert name is not None
    name.text = f"{name.text} TAB"
    attrs = root.find("part/measure/attributes")
    assert attrs is not None
    clef = attrs.find("clef")
    assert clef is not None
    clef.clear()
    element(clef, "sign", "TAB")
    element(clef, "line", 5 if instrument == "guitar" else 3)
    details = ET.SubElement(attrs, "staff-details")
    tuning = [("E", 2), ("A", 2), ("D", 3), ("G", 3), ("B", 3), ("E", 4)]
    if instrument == "bass":
        tuning = [("E", 1), ("A", 1), ("D", 2), ("G", 2)]
    element(details, "staff-lines", len(tuning))
    for index, (step, octave) in enumerate(tuning, 1):
        string = ET.SubElement(details, "staff-tuning", line=str(index))
        element(string, "tuning-step", step)
        element(string, "tuning-octave", octave)
    for measure in root.findall("part/measure"):
        for note in measure.findall("note"):
            if note.find("pitch") is not None and note.find("notations/technical/string") is None:
                if note.find("chord") is not None:
                    measure.remove(note)
                    continue
                for child in list(note):
                    if child.tag in {"chord", "pitch", "tie", "notations"}:
                        note.remove(child)
                note.insert(0, ET.Element("rest"))
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def tab_pdf(
    source: Record, player: Record, decisions: list[Record], clock: ScoreClock, destination: Path
) -> None:
    from reportlab.lib.pagesizes import A4  # type: ignore[import-untyped]
    from reportlab.pdfgen.canvas import Canvas  # type: ignore[import-untyped]

    rows = {r["bar"]: r for r in decisions if r["player"] == player["id"]}
    width, height = A4
    strings = (
        ["e", "B", "G", "D", "A", "E"] if player["instrument"] == "guitar" else ["G", "D", "A", "E"]
    )
    cv: Any = Canvas(str(destination), pagesize=A4)
    cv.setTitle(f"{source['title']} - {player['id']} TAB")
    per_page = 8
    total = len(clock.cell_lengths)
    for first in range(0, total, per_page):
        cv.setFont("Helvetica-Bold", 15)
        cv.drawString(36, height - 32, source["title"])
        cv.setFont("Helvetica", 10)
        cv.drawString(
            36, height - 51, f"{player['id']} TAB  |  {source['tempo']} BPM  |  {clock.beats}/4"
        )
        cv.drawString(
            36,
            height - 68,
            "Grid columns show timing. Dash = rest; parentheses = held fret.",
        )
        for index in range(first, min(first + per_page, total)):
            row = rows.get(index + 1)
            y = height - 103 - (index - first) * 86
            cv.setFont("Helvetica-Bold", 9)
            cv.drawString(36, y + 11, f"Bar {index + 1}")
            if row and row["instrument"] != player["instrument"]:
                cv.drawString(100, y + 11, f"Switch to {row['instrument']} - see staff part")
                continue
            x0 = 58
            right = width - 36
            for i, name in enumerate(strings):
                yy = y - i * 8
                cv.setFont("Helvetica", 8)
                cv.drawString(41, yy - 3, name)
                cv.line(x0, yy, right, yy)
            count = len(clock.cell_lengths[index])
            for step in range(count):
                x = x0 + (step + 0.5) * (right - x0) / count
                shapes = row["technique"][step]["string_fret"] if row else []
                if not shapes:
                    cv.drawCentredString(x, y + 6, "-")
                for note_index, (number, fret) in enumerate(shapes):
                    pitch = row["cells"][step][note_index] if row else None
                    held = (
                        row is not None
                        and row["continuations"]
                        and pitch in row["continuations"][step]
                    )
                    yy = y - 8 * (number - 1)
                    cv.setFillColorRGB(1, 1, 1)
                    cv.rect(x - 6, yy - 4, 12, 8, stroke=0, fill=1)
                    cv.setFillColorRGB(0, 0, 0)
                    cv.setFont("Helvetica-Bold", 9)
                    cv.drawCentredString(x, yy - 3, f"({fret})" if held else str(fret))
        cv.setFont("Helvetica", 9)
        cv.drawRightString(
            width - 36, 24, f"{first // per_page + 1} / {(total + per_page - 1) // per_page}"
        )
        cv.showPage()
    cv.save()
