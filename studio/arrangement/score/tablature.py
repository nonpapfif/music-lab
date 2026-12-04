"""Export the allocator's verified string/fret pairs as individual tab parts."""

from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from arrangement.domain import Record
from arrangement.percussion_parts import performed_bars
from arrangement.score.clock import ScoreClock
from arrangement.score.guitar_marks import guitar_marks
from arrangement.score.markings import ScoreMarkings
from arrangement.score.notation import element


def empty_tab_warning(
    root: ET.Element, instrument: str, instrument_bars: set[int] | None = None
) -> str | None:
    """Check the actual written pitches that can appear in a TAB projection."""
    if any(
        note.find("pitch") is not None and note.find("notations/technical/string") is not None
        for measure in root.findall("part/measure")
        if instrument_bars is None or int(measure.attrib["number"]) in instrument_bars
        for note in measure.findall("note")
    ):
        return None
    return f"WARNING: No {instrument} notes in this TAB."


def tab_xml(score: bytes, instrument: str, *, instrument_bars: set[int] | None = None) -> bytes:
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
        selected = instrument_bars is None or int(measure.attrib["number"]) in instrument_bars
        for note in measure.findall("note"):
            if note.find("pitch") is not None and (
                not selected or note.find("notations/technical/string") is None
            ):
                if note.find("chord") is not None:
                    measure.remove(note)
                    continue
                for child in list(note):
                    if child.tag in {"chord", "pitch", "tie"}:
                        note.remove(child)
                    elif child.tag == "notations":
                        for marking in list(child):
                            if marking.tag != "fermata":
                                child.remove(marking)
                        if not len(child):
                            note.remove(child)
                note.insert(0, ET.Element("rest"))
    warning = empty_tab_warning(root, instrument)
    if warning:
        first_measure = root.find("part/measure")
        assert first_measure is not None
        direction = ET.Element("direction", placement="above")
        element(ET.SubElement(direction, "direction-type"), "words", warning)
        first_measure.insert(list(first_measure).index(attrs) + 1, direction)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def tab_pdf(
    source: Record,
    player: Record,
    decisions: list[Record],
    clock: ScoreClock,
    destination: Path,
    staff_xml: bytes,
) -> None:
    from reportlab.lib.pagesizes import A4  # type: ignore[import-untyped]
    from reportlab.lib.utils import simpleSplit  # type: ignore[import-untyped]
    from reportlab.pdfgen.canvas import Canvas  # type: ignore[import-untyped]

    rows = {bar: r for (name, bar), r in performed_bars(decisions).items() if name == player["id"]}
    width, height = A4
    strings = (
        ["e", "B", "G", "D", "A", "E"] if player["instrument"] == "guitar" else ["G", "D", "A", "E"]
    )
    cv: Any = Canvas(str(destination), pagesize=A4)
    cv.setTitle(f"{source['title']} - {player['id']} TAB")
    marks = ScoreMarkings(source, clock)
    root = ET.fromstring(staff_xml)
    measures = root.findall("part/measure")
    instrument_bars = {
        bar for bar, row in rows.items() if row["instrument"] == player["instrument"]
    }
    warning = empty_tab_warning(root, player["instrument"], instrument_bars)
    mixed = any(clock.meter(i) != clock.meter(0) for i in range(len(measures)))
    mapped = any("beats_per_bar" in b for b in source.get("timeline", []))
    meter_heading = "Mixed meter" if mixed else f"{clock.meter(0)}/4"
    phrases = {p["id"]: p for p in source["phrases"]}
    pages: list[list[tuple[int, list[str], float]]] = [[]]
    y = height - 100
    for index, measure in enumerate(measures):
        number = index + 1
        labels = list(marks.sections.get(number, []))
        if mixed:
            labels.append(f"{clock.meter(index)}/4")
        key_text = marks.key_label(number)
        if key_text:
            labels.append(key_text)
        labels.extend(
            f"Step {c.step + 1}: {c.symbol}{'?' if c.estimated else ''}"
            for c in marks.chords.get(number, [])
        )
        labels.extend(
            w.text
            for w in measure.findall("direction/direction-type/words")
            if w.text and w.text != key_text
        )
        row = rows.get(number)
        fermatas = marks.fermatas.get(number, set())
        if row:
            phrase = phrases[row["phrase"]]
            fermatas = fermatas | set(phrase.get("fermatas", []))
            for (step, _), technique_labels in guitar_marks(
                phrase,
                row,
                clock.cell_lengths[index],
                enabled=source.get("guitar_palm_mute") is True,
                pull_off_enabled=source.get("guitar_pull_off") is True,
            ).items():
                string = row["technique"][step]["string_fret"][0][0]
                labels.append(f"Step {step + 1} / string {string}: {' '.join(technique_labels)}")
        labels.extend(f"Step {step + 1}: fermata" for step in sorted(fermatas))
        cue_lines = simpleSplit("  |  ".join(labels), "Helvetica", 8, width - 115) if labels else []
        block = 80 + max(0, len(cue_lines) - 1) * 10
        if y - block < 24 and pages[-1]:
            pages.append([])
            y = height - 100
        pages[-1].append((index, cue_lines, y))
        y -= block
    for page_number, page in enumerate(pages, 1):
        cv.setFont("Helvetica-Bold", 15)
        cv.drawString(36, height - 32, source["title"])
        cv.setFont("Helvetica", 10)
        cv.drawString(
            36, height - 51, f"{player['id']} TAB  |  {source['tempo']} BPM  |  {meter_heading}"
        )
        cv.drawString(
            36,
            height - 68,
            warning or "Grid columns show timing. Dash = rest; parentheses = held fret.",
        )
        for index, cue_lines, title_y in page:
            row = rows.get(index + 1)
            y = title_y - max(0, len(cue_lines) - 1) * 10
            cv.setFont("Helvetica-Bold", 9)
            cv.drawString(36, title_y + 11, f"Bar {index + 1}")
            cv.setFont("Helvetica", 8)
            for line, words in enumerate(cue_lines):
                cv.drawString(89, title_y + 11 - line * 10, words)
            if row and row["instrument"] != player["instrument"]:
                cv.drawString(58, y - 4, f"Play {row['instrument']} - see staff part")
                continue
            x0 = 58
            right = width - 36
            for i, name in enumerate(strings):
                yy = y - i * 8
                cv.setFont("Helvetica", 8)
                cv.drawString(41, yy - 3, name)
                cv.line(x0, yy, right, yy)
            count = len(clock.cell_lengths[index])
            spacing = (right - x0) / count
            # Long measures have narrower columns. Keep adjacent held frets distinct.
            fret_size = (
                min(9, (spacing - 2) / cv.stringWidth("(24)", "Helvetica-Bold", 1))
                if mapped or mixed
                else 9
            )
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
                    glyph = f"({fret})" if held else str(fret)
                    mask_width = 12
                    if fret_size < 9:
                        mask_width = min(
                            spacing - 1, cv.stringWidth(glyph, "Helvetica-Bold", fret_size) + 1
                        )
                    cv.rect(x - mask_width / 2, yy - 4, mask_width, 8, stroke=0, fill=1)
                    cv.setFillColorRGB(0, 0, 0)
                    cv.setFont("Helvetica-Bold", fret_size)
                    cv.drawCentredString(x, yy - 3, glyph)
        cv.setFont("Helvetica", 9)
        cv.drawRightString(width - 36, 24, f"{page_number} / {len(pages)}")
        cv.showPage()
    cv.save()
