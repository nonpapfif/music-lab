"""Concert-pitch MusicXML notation and PDF engraving."""

import io
from importlib.resources import files
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from arrangement_domain import Cells, Record
from performance import Tracks, sounding_events
from score_clock import ScoreClock

PITCH = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def element(parent: ET.Element, tag: str, value: object) -> ET.Element:
    child = ET.SubElement(parent, tag)
    child.text = str(value)
    return child


def annotate(measure: ET.Element, text: str) -> None:
    direction = ET.SubElement(measure, "direction", placement="above")
    element(ET.SubElement(direction, "direction-type"), "words", text)


def rhythmic_spans(
    bar: Cells,
    steps: int,
    offset: int,
    ties: dict[tuple[int, int], list[str]],
    durations: list[int],
    fingering: dict[tuple[int, int], list[int]] | None,
    partial: bool,
) -> list[tuple[int, int, str]]:
    """Group beat-aligned rests or a fully held voicing without crossing attacks or barlines."""
    if not any(bar) and not partial:
        return [(0, len(bar), "whole")]
    note_types = {16: "whole", 8: "half", 4: "quarter", 2: "eighth", 1: "16th"}
    spans = []
    start = 0
    while start < len(bar):
        end = start + 1
        while not partial and end < len(bar) and bar[end] == bar[start]:
            if durations[end] != durations[start] or any(
                "stop" not in ties.get((offset + end, n), [])
                or (
                    fingering
                    and fingering.get((offset + end, n)) != fingering.get((offset + start, n))
                )
                for n in bar[end]
            ):
                break
            end += 1
        size = 1
        while size * 2 <= end - start and size * 2 <= 4 * steps and start % (size * 2) == 0:
            size *= 2
        spans.append((start, size, note_types[size * 4 // steps]))
        start += size
    return spans


def bar_notes(
    measure: ET.Element,
    bar: Cells,
    steps: int,
    instrument: str,
    offset: int,
    ties: dict[tuple[int, int], list[str]],
    durations: list[int],
    staff: int | None = None,
    fingering: dict[tuple[int, int], list[int]] | None = None,
) -> None:
    partial = measure.get("implicit") == "yes"
    for start, length, note_type in rhythmic_spans(
        bar, steps, offset, ties, durations, fingering, partial
    ):
        position = offset + start
        for j, n in enumerate(bar[start] or [None]):
            note = ET.SubElement(measure, "note")
            if j:
                ET.SubElement(note, "chord")
            if n is None:
                attributes = {"measure": "yes"} if length == len(bar) and not partial else {}
                ET.SubElement(note, "rest", attributes)
            elif instrument == "drums":
                unpitched = ET.SubElement(note, "unpitched")
                drum_position = {
                    35: ("F", 4),
                    36: ("F", 4),
                    38: ("C", 5),
                    40: ("C", 5),
                    42: ("G", 5),
                    46: ("A", 5),
                }
                step, octave = drum_position.get(n, (PITCH[n % 12][0], n // 12 - 1))
                element(unpitched, "display-step", step)
                element(unpitched, "display-octave", octave)
            else:
                pitch = ET.SubElement(note, "pitch")
                name = PITCH[n % 12]
                element(pitch, "step", name[0])
                if len(name) == 2:
                    element(pitch, "alter", 1)
                element(pitch, "octave", n // 12 - 1)
            element(note, "duration", sum(durations[start : start + length]))
            types = []
            if n is not None:
                if "stop" in ties.get((position, n), []):
                    types.append("stop")
                if "start" in ties.get((position + length - 1, n), []):
                    types.append("start")
            for kind in types:
                ET.SubElement(note, "tie", type=kind)
            if staff is not None:
                element(note, "voice", staff)
            element(note, "type", note_type)
            if instrument == "drums" and n in (42, 46, 49, 51):
                element(note, "notehead", "x")
            if staff is not None:
                element(note, "staff", staff)
            string_fret = fingering.get((position, n)) if fingering and n is not None else None
            if types or string_fret:
                notation = ET.SubElement(note, "notations")
                for kind in types:
                    ET.SubElement(notation, "tied", type=kind)
                if string_fret:
                    technical = ET.SubElement(notation, "technical")
                    element(technical, "string", string_fret[0])
                    element(technical, "fret", string_fret[1])


def score_xml(
    title: str,
    tempo: float,
    tracks: Tracks,
    decisions: list[Record],
    source: Record | None = None,
    part_only: bool = False,
) -> bytes:
    src = source or {"tempo": tempo}
    clock = ScoreClock.from_source(src, len(tracks[0][1]))
    markers: dict[int, list[str]] = {}
    selected_names = {player["id"] for player, _ in tracks}
    divisions = 9600 if src.get("timeline") else clock.steps
    compact = bool(src.get("tracks")) or len(tracks[0][1]) > 16
    sections = {
        section.get("start_bar"): section.get("name") for section in src.get("sections", [])
    }
    systems_per_page = 1 if len(tracks) >= 5 else 2 if len(tracks) > 1 else 4
    bars_per_system = 3 if clock.steps > 1 else 4
    assignments = {}
    for row in decisions:
        if row["status"] == "assigned":
            assignments[row["player"], row["bar"]] = row
        if part_only and row["player"] not in selected_names:
            continue
        if row["status"] == "assigned" and "unknown" in (row.get("cell_states") or []):
            unknown = ", ".join(
                str(i + 1) for i, state in enumerate(row["cell_states"]) if state == "unknown"
            )
            markers.setdefault(row["bar"], []).append(f"Unverified {row['role']}: steps {unknown}")
        if row["status"] == "missing_evidence":
            prefix = "Unverified required phrase" if row["required"] else "Unverified"
        elif row["required"] and row["status"] in ("no_capable_player", "player_busy"):
            prefix = "Required phrase omitted"
        else:
            continue
        markers.setdefault(row["bar"], []).append(f"{prefix}: {row['role']} ({row['phrase']})")
    root = ET.Element("score-partwise", version="4.0")
    element(ET.SubElement(root, "work"), "work-title", title)
    roster = ET.SubElement(root, "part-list")
    for index, (player, bars) in enumerate(tracks, 1):
        part_id = f"P{index}"
        entry = ET.SubElement(roster, "score-part", id=part_id)
        element(entry, "part-name", player["id"])
        part = ET.SubElement(root, "part", id=part_id)
        instrument = player["instrument"]
        grand = (
            source is not None
            and instrument in ("keys", "synth")
            and all(alt["instrument"] in ("keys", "synth") for alt in player.get("alternates", []))
        )
        offset = 0
        ties: dict[tuple[int, int], list[str]] = {}
        for event in sounding_events(player, bars, decisions, clock):
            for pos in range(event.start, event.stop):
                ties[pos, event.pitch] = (["stop"] if pos > event.start else []) + (
                    ["start"] if pos < event.stop - 1 else []
                )
        last_tempo = None
        for number, bar in enumerate(bars, 1):
            measure = ET.SubElement(part, "measure", number=str(number))
            if number > 1 and (number - 1) % bars_per_system == 0:
                page_break = (number - 1) % (bars_per_system * systems_per_page) == 0
                ET.SubElement(measure, "print", {"new-page" if page_break else "new-system": "yes"})
            if number == 1:
                attrs = ET.SubElement(measure, "attributes")
                element(attrs, "divisions", divisions)
                time = ET.SubElement(attrs, "time")
                element(time, "beats", clock.beats)
                element(time, "beat-type", 4)
                if grand:
                    element(attrs, "staves", 2)
                clef = ET.SubElement(attrs, "clef", {"number": "1"} if grand else {})
                sign = {"bass": "F", "drums": "percussion"}.get(instrument, "G")
                element(clef, "sign", sign)
                element(clef, "line", {"F": 4, "percussion": 2, "G": 2}[sign])
                if instrument in ("guitar", "bass"):
                    element(clef, "clef-octave-change", -1)
                if grand:
                    lower_clef = ET.SubElement(attrs, "clef", number="2")
                    element(lower_clef, "sign", "F")
                    element(lower_clef, "line", 4)
            times = clock.cell_lengths[number - 1]
            durations = [divisions // clock.steps] * len(times)
            partial = len(times) < clock.beats * clock.steps
            if partial:
                cumulative = 0.0
                boundary = 0
                for i, seconds in enumerate(times):
                    cumulative += seconds * tempo / 60
                    next_boundary = max(boundary + 1, round(cumulative * divisions))
                    durations[i] = next_boundary - boundary
                    boundary = next_boundary
                measure.set("implicit", "yes")
            if index == 1:
                for beat in range(len(times)):
                    us = (
                        round(60_000_000 / tempo)
                        if partial
                        else clock.microseconds_per_beat(number - 1, beat)
                    )
                    if number == 1 and beat == 0:
                        direction = ET.SubElement(measure, "direction", placement="above")
                        metronome = ET.SubElement(
                            ET.SubElement(direction, "direction-type"), "metronome"
                        )
                        element(metronome, "beat-unit", "quarter")
                        element(metronome, "per-minute", round(float(tempo), 1))
                    if last_tempo != us:
                        sound = ET.SubElement(measure, "sound", tempo=str(60_000_000 / us))
                        if beat:
                            element(sound, "offset", sum(durations[:beat]))
                        last_tempo = us
            if index == 1:
                labels = markers.get(number, [])
                if labels:
                    annotate(measure, "Review *" if compact else " / ".join(labels))
                if sections.get(number):
                    direction = ET.SubElement(measure, "direction", placement="above")
                    element(
                        ET.SubElement(direction, "direction-type"), "rehearsal", sections[number]
                    )
            assignment = assignments.get((player["id"], number))
            if assignment and assignment["instrument"] != instrument:
                annotate(measure, f"Switch to {assignment['instrument']}")
                instrument = assignment["instrument"]
            active = bar[: len(times)]
            shapes = assignment["technique"] if assignment else []
            if grand:
                left = [shapes[i]["hands"][0] if shapes else [] for i in range(len(active))]
                right = [shapes[i]["hands"][1] if shapes else [] for i in range(len(active))]
                bar_notes(measure, right, clock.steps, instrument, offset, ties, durations, staff=1)
                element(ET.SubElement(measure, "backup"), "duration", sum(durations))
                bar_notes(measure, left, clock.steps, instrument, offset, ties, durations, staff=2)
            else:
                fingers = (
                    {
                        (offset + i, n): shape
                        for i, cell in enumerate(active)
                        for n, shape in zip(cell, shapes[i].get("string_fret", []))
                    }
                    if shapes
                    else {}
                )
                bar_notes(
                    measure,
                    active,
                    clock.steps,
                    instrument,
                    offset,
                    ties,
                    durations,
                    fingering=fingers if len(tracks) == 1 else None,
                )
            offset += len(times)
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


class PdfEngraver:
    def __init__(self) -> None:
        import verovio

        self.toolkit: Any = verovio.toolkit(False)
        self.toolkit.setResourcePath(str(files("verovio") / "data"))
        self.toolkit.setOptions(
            {
                "pageWidth": 2100,
                "pageHeight": 2970,
                "scale": 40,
                "adjustPageHeight": False,
                "breaks": "encoded",
                "header": "none",
                "footer": "none",
            }
        )

    def render(self, score: bytes, destination: Path) -> None:
        import resvg_py
        from reportlab.lib.pagesizes import A4  # type: ignore[import-untyped]
        from reportlab.lib.utils import ImageReader  # type: ignore[import-untyped]
        from reportlab.pdfgen.canvas import Canvas  # type: ignore[import-untyped]

        tree = ET.fromstring(score)
        title = tree.findtext("work/work-title", "Rehearsal score")
        names = tree.findall("part-list/score-part/part-name")
        part = names[0].text if len(names) == 1 else "Full score"
        bpm = tree.findtext(".//metronome/per-minute", "")
        for measure in tree.findall("part/measure"):
            for direction in measure.findall("direction"):
                if direction.find("direction-type/metronome") is not None:
                    measure.remove(direction)
        self.toolkit.setOptions(
            {"breaks": "encoded" if tree.find(".//print") is not None else "auto"}
        )
        if not self.toolkit.loadData(ET.tostring(tree, encoding="unicode")):
            raise ValueError(f"Cannot engrave {destination.name}: invalid MusicXML")
        pages = self.toolkit.getPageCount()
        if pages < 1:
            raise ValueError(f"Cannot engrave {destination.name}: empty score")
        canvas = Canvas(str(destination), pagesize=A4)
        canvas.setTitle(title)
        width, height = A4
        for page in range(1, pages + 1):
            svg = self.toolkit.renderToSVG(page)
            png = resvg_py.svg_to_bytes(svg_string=svg, width=2480, background="#ffffff")
            canvas.drawImage(
                ImageReader(io.BytesIO(png)),
                18,
                34,
                width - 36,
                height - 100,
                preserveAspectRatio=True,
                anchor="n",
            )
            canvas.setFont("Helvetica-Bold", 15)
            canvas.drawString(32, height - 31, title)
            canvas.setFont("Helvetica", 10)
            canvas.drawString(32, height - 48, f"{part}  |  {bpm} BPM")
            canvas.drawRightString(width - 32, 18, f"{page} / {pages}")
            canvas.showPage()
        canvas.save()
