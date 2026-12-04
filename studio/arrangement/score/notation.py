"""Concert-pitch MusicXML notation and PDF engraving."""

import io
import re
from contextlib import ExitStack
from functools import cached_property
from importlib.resources import files
from pathlib import Path
from typing import IO, Any
from xml.etree import ElementTree as ET

from arrangement.domain import Cells, Record
from arrangement.percussion_parts import performed_bars
from arrangement.playability import allocation_family, source_family
from arrangement.score.clock import ScoreClock
from arrangement.score.guitar_marks import guitar_marks
from arrangement.score.live_effects import measured_cues
from arrangement.score.markings import ChordMark, ScoreMarkings, key_signature
from arrangement.score.performance import Tracks, sounding_events
from arrangement.score.raster import page_worker, rasterize_page, receive, send

PITCH = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def element(parent: ET.Element, tag: str, value: object) -> ET.Element:
    child = ET.SubElement(parent, tag)
    child.text = str(value)
    return child


def annotate(measure: ET.Element, text: str, placement: str = "above") -> None:
    direction = ET.SubElement(measure, "direction", placement=placement)
    element(ET.SubElement(direction, "direction-type"), "words", text)


def write_harmony(measure: ET.Element, chord: ChordMark, duration: int) -> None:
    match = re.fullmatch(
        r"([A-G])([b#]?)(m|5|7|m7|maj7|sus4|sus2|dim|aug|\(no3\))?(?:/([A-G])([b#]?))?",
        chord.symbol,
    )
    if not match:
        annotate(measure, chord.symbol + (" (estimate)" if chord.estimated else ""))
        direction = measure[-1]
        if duration:
            element(direction, "offset", duration)
        return
    root, alter, quality, bass, bass_alter = match.groups()
    harmony = ET.SubElement(measure, "harmony", type="implied" if chord.estimated else "explicit")
    root_note = ET.SubElement(harmony, "root")
    element(root_note, "root-step", root)
    if alter:
        element(root_note, "root-alter", 1 if alter == "#" else -1)
    kinds = {
        "m": "minor",
        "5": "power",
        "7": "dominant",
        "m7": "minor-seventh",
        "maj7": "major-seventh",
        "sus4": "suspended-fourth",
        "sus2": "suspended-second",
        "dim": "diminished",
        "aug": "augmented",
    }
    kind = element(harmony, "kind", kinds.get(quality or "", "major"))
    kind.set("text", (quality or "") + ("?" if chord.estimated else ""))
    if bass:
        bass_note = ET.SubElement(harmony, "bass")
        element(bass_note, "bass-step", bass)
        if bass_alter:
            element(bass_note, "bass-alter", 1 if bass_alter == "#" else -1)
    if quality == "(no3)":
        degree = ET.SubElement(harmony, "degree", {"print-object": "no"})
        element(degree, "degree-value", 3)
        element(degree, "degree-alter", 0)
        element(degree, "degree-type", "subtract")
    if duration:
        element(harmony, "offset", duration)


def rhythmic_spans(
    bar: Cells,
    steps: int,
    offset: int,
    ties: dict[tuple[int, int], list[str]],
    durations: list[int],
    fingering: dict[tuple[int, int], list[int]] | None,
    partial: bool,
    fermatas: set[int],
) -> list[tuple[int, int, str]]:
    """Group beat-aligned rests or a fully held voicing without crossing attacks or barlines."""
    if not any(bar) and not partial and not fermatas:
        return [(0, len(bar), "whole")]
    note_types = {16: "whole", 8: "half", 4: "quarter", 2: "eighth", 1: "16th"}
    spans = []
    start = 0
    while start < len(bar):
        end = start + 1
        while not partial and end < len(bar) and bar[end] == bar[start]:
            if (
                end - 1 in fermatas
                or durations[end] != durations[start]
                or any(
                    "stop" not in ties.get((offset + end, n), [])
                    or (
                        fingering
                        and fingering.get((offset + end, n)) != fingering.get((offset + start, n))
                    )
                    for n in bar[end]
                )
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
    fermatas: set[int] | None = None,
    lyrics: list[str | None] | None = None,
    flats: bool = False,
    part_id: str = "",
    guitar_articulations: dict[tuple[int, int], list[str]] | None = None,
) -> None:
    partial = measure.get("implicit") == "yes"
    for start, length, note_type in rhythmic_spans(
        bar, steps, offset, ties, durations, fingering, partial, fermatas or set()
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
                names = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
                name = (names if flats else PITCH)[n % 12]
                element(pitch, "step", name[0])
                if len(name) == 2:
                    element(pitch, "alter", -1 if name[1] == "b" else 1)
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
            if instrument == "drums" and n is not None:
                ET.SubElement(note, "instrument", id=f"{part_id}-D{n}")
            if staff is not None:
                element(note, "voice", staff)
            element(note, "type", note_type)
            if instrument == "drums" and n in (42, 46, 49, 51):
                element(note, "notehead", "x")
            if staff is not None:
                element(note, "staff", staff)
            string_fret = fingering.get((position, n)) if fingering and n is not None else None
            fermata = not j and fermatas and start + length - 1 in fermatas
            articulations = (
                guitar_articulations.get((start, n), [])
                if guitar_articulations and n is not None and "stop" not in types
                else []
            )
            if types or string_fret or fermata or articulations:
                notation = ET.SubElement(note, "notations")
                for kind in types:
                    ET.SubElement(notation, "tied", type=kind)
                if string_fret or articulations:
                    technical = ET.SubElement(notation, "technical")
                    if string_fret:
                        element(technical, "string", string_fret[0])
                        element(technical, "fret", string_fret[1])
                    for label in articulations:
                        element(technical, "other-technical", label)
                if fermata:
                    ET.SubElement(notation, "fermata")
            if not j and n is not None and lyrics and lyrics[start]:
                element(ET.SubElement(note, "lyric"), "text", lyrics[start])


def score_xml(
    title: str,
    tempo: float,
    tracks: Tracks,
    decisions: list[Record],
    source: Record | None = None,
    part_only: bool = False,
    *,
    share_layers: bool = False,
) -> bytes:
    src = source or {"tempo": tempo}
    clock = ScoreClock.from_source(src, len(tracks[0][1]))
    markers: dict[int, list[str]] = {}
    selected_names = {player["id"] for player, _ in tracks}
    divisions = 9600 if src.get("timeline") else clock.steps
    compact = bool(src.get("tracks")) or len(tracks[0][1]) > 16
    marks = ScoreMarkings(src, clock)
    phrases = {p["id"]: p for p in src.get("phrases", [])}
    fx_by_part: dict[tuple[str, int], list[str]] = {}
    for cue in measured_cues(decisions):
        fx_by_part.setdefault((cue.player, cue.bar), []).append(
            f"Possible {cue.effect} ({cue.value:g} {cue.unit})"
        )
    systems_per_page = 1 if len(tracks) >= 5 else 2 if len(tracks) > 1 else 4
    bars_per_system = 3 if clock.steps > 1 else 4
    # Keep the old system breaks on uniform clocks. A long meter needs more
    # horizontal space than one ordinary bar even when its cell count is valid.
    breaks: dict[int, str] = {}
    system = count = beat_count = 0
    for i in range(len(clock.cell_lengths)):
        meter = clock.meter(i)
        if count and (
            count >= bars_per_system or beat_count + meter > bars_per_system * clock.beats
        ):
            system += 1
            breaks[i + 1] = "new-page" if system % systems_per_page == 0 else "new-system"
            count = beat_count = 0
        count += 1
        beat_count += meter
    assignments = performed_bars(decisions)
    covers: dict[tuple[str, int], list[Record]] = {}
    layers: dict[tuple[str, int], list[Record]] = {}
    for row in decisions:
        if row["status"] == "assigned" and row.get("cover_sound"):
            covers.setdefault((row["player"], row["bar"]), []).append(row)
        elif (
            row["status"] == "assigned"
            and row.get("shared_layers")
            and not row.get("layer_performance")
        ):
            layers.setdefault((row["player"], row["bar"]), []).append(row)
    for row in decisions:
        if part_only and row["player"] not in selected_names:
            continue
        if row["status"] == "assigned" and "unknown" in (row.get("cell_states") or []):
            unknown = ", ".join(
                str(i + 1) for i, state in enumerate(row["cell_states"]) if state == "unknown"
            )
            markers.setdefault(row["bar"], []).append(f"Unverified {row['role']}: steps {unknown}")
        if row["status"] == "missing_evidence":
            prefix = "Unverified required phrase" if row["required"] else "Unverified"
        elif row["status"] in ("no_capable_player", "player_busy") and (
            row.get("base_role") == "backing"
            and source_family(row.get("source_instrument")) == "vocals"
        ):
            prefix = "Backing vocal unassigned"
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
        drum_pitches = sorted(
            {
                pitch
                for number, bar in enumerate(bars, 1)
                if assignments.get((player["id"], number), {}).get(
                    "instrument", player["instrument"]
                )
                == "drums"
                for cell in bar
                for pitch in cell
            }
        )
        for pitch_number in drum_pitches:
            sound_id = f"{part_id}-D{pitch_number}"
            name = {
                36: "Kick",
                38: "Snare",
                42: "Closed hi-hat",
                46: "Open hi-hat",
                49: "Crash",
                51: "Ride",
            }.get(pitch_number, f"Percussion {pitch_number}")
            element(ET.SubElement(entry, "score-instrument", id=sound_id), "instrument-name", name)
        for pitch_number in drum_pitches:
            mapping = ET.SubElement(entry, "midi-instrument", id=f"{part_id}-D{pitch_number}")
            element(mapping, "midi-channel", 10)
            element(mapping, "midi-unpitched", pitch_number + 1)
        part = ET.SubElement(root, "part", id=part_id)
        instrument = player["instrument"]
        drum_only = instrument == "drums" and all(
            alt["instrument"] == "drums" for alt in player.get("alternates", [])
        )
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
        last_source = None
        last_voicing = None
        last_cover: tuple[str, ...] = ()
        last_layer: tuple[str, ...] = ()
        flats = False
        for number, bar in enumerate(bars, 1):
            measure = ET.SubElement(part, "measure", number=str(number))
            if number in breaks:
                ET.SubElement(measure, "print", {breaks[number]: "yes"})
            key_change = not drum_only and number in marks.key_changes
            meter = clock.meter(number - 1)
            time_change = number == 1 or meter != clock.meter(number - 2)
            if time_change or key_change:
                attrs = ET.SubElement(measure, "attributes")
                if number == 1:
                    element(attrs, "divisions", divisions)
                if key_change:
                    key_name = marks.key_changes[number]
                    signature = key_signature(key_name) if key_name else (0, "none")
                    if signature:
                        flats = signature[0] < 0
                        key = ET.SubElement(attrs, "key")
                        element(key, "fifths", signature[0])
                        element(key, "mode", signature[1])
            if time_change:
                time = ET.SubElement(attrs, "time")
                element(time, "beats", meter)
                element(time, "beat-type", 4)
            if number == 1:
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
            partial = len(times) < meter * clock.steps
            time_warped = partial and not clock.declared(number - 1)
            if time_warped:
                cumulative = 0.0
                boundary = 0
                for i, seconds in enumerate(times):
                    cumulative += seconds * tempo / 60
                    next_boundary = max(boundary + 1, round(cumulative * divisions))
                    durations[i] = next_boundary - boundary
                    boundary = next_boundary
            if partial:
                measure.set("implicit", "yes")
            if index == 1:
                for beat in range(len(times)):
                    us = (
                        round(60_000_000 / tempo)
                        if time_warped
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
            ratio = clock.swing(number - 1)
            if (number == 1 and ratio > 0.5) or (number > 1 and ratio != clock.swing(number - 2)):
                annotate(
                    measure,
                    f"Swing eighths ({ratio / (1 - ratio):.2g}:1)"
                    if ratio > 0.5
                    else "Straight eighths",
                )
            if index == 1:
                labels = markers.get(number, [])
                if labels:
                    annotate(
                        measure,
                        "Review *" if compact else " / ".join(labels),
                        "below" if compact else "above",
                    )
                key_text = marks.key_label(number)
                if not drum_only and marks.key_estimated and key_text:
                    annotate(measure, key_text)
                for rehearsal in marks.sections.get(number, []):
                    direction = ET.SubElement(measure, "direction", placement="above")
                    element(ET.SubElement(direction, "direction-type"), "rehearsal", rehearsal)
                for chord in marks.chords.get(number, []):
                    write_harmony(measure, chord, sum(durations[: chord.step]))
            assignment = assignments.get((player["id"], number))
            if assignment and assignment["instrument"] != instrument:
                annotate(measure, f"Switch to {assignment['instrument']}")
                instrument = assignment["instrument"]
            phrase = phrases.get(assignment["phrase"], {}) if assignment else {}
            source_name = phrase.get("instrument")
            if (
                source_name
                and source_name != last_source
                and allocation_family(source_name, share_layers) != instrument
            ):
                annotate(measure, f"Arranged from: {source_name}")
            last_source = source_name
            borrowed = covers.get((player["id"], number), [])
            cover_labels = tuple(f"{r['source_instrument']} ({r['cover_sound']})" for r in borrowed)
            if cover_labels and (cover_labels != last_cover or number in marks.sections):
                annotate(measure, "Cover: " + ", ".join(cover_labels))
            last_cover = cover_labels
            layered = layers.get((player["id"], number), [])
            layer_labels = tuple(str(r["source_instrument"]) for r in layered)
            if layer_labels and (layer_labels != last_layer or number in marks.sections):
                annotate(measure, "Layer: " + ", ".join(layer_labels))
            last_layer = layer_labels
            voicing = assignment.get("arranged_voice") if assignment else None
            if voicing and voicing != last_voicing:
                annotate(measure, f"{voicing.title()} live voicing of one guitar source")
            last_voicing = voicing
            effects = assignment.get("effects") if assignment else None
            if isinstance(effects, list) and effects:
                annotate(measure, "Source cue: " + ", ".join(map(str, effects)))
            for cue_text in fx_by_part.get((player["id"], number), []):
                annotate(measure, cue_text)
            fermatas = marks.fermatas.get(number, set()) | set(phrase.get("fermatas", []))
            if assignment and assignment.get("shared_percussion"):
                for phrase_id in assignment["shared_percussion"]:
                    if phrase_id == assignment["phrase"]:
                        continue
                    extra = phrases.get(phrase_id, {})
                    fermatas.update(extra.get("fermatas", []))
                    if isinstance(extra.get("effects"), list) and extra["effects"]:
                        annotate(measure, "Source cue: " + ", ".join(map(str, extra["effects"])))
            for covered in (*borrowed, *layered):
                fermatas.update(phrases.get(covered["phrase"], {}).get("fermatas", []))
            lyrics = phrase.get("lyrics") if instrument == "vocals" else None
            active = bar[: len(times)]
            shapes = assignment["technique"] if assignment else []
            if grand:
                left = [shapes[i]["hands"][0] if shapes else [] for i in range(len(active))]
                right = [shapes[i]["hands"][1] if shapes else [] for i in range(len(active))]
                lower_marks = {i for i in fermatas if not right[i] and left[i]}
                bar_notes(
                    measure,
                    right,
                    clock.steps,
                    instrument,
                    offset,
                    ties,
                    durations,
                    staff=1,
                    fermatas=fermatas - lower_marks,
                    flats=flats,
                )
                element(ET.SubElement(measure, "backup"), "duration", sum(durations))
                bar_notes(
                    measure,
                    left,
                    clock.steps,
                    instrument,
                    offset,
                    ties,
                    durations,
                    staff=2,
                    fermatas=lower_marks,
                    flats=flats,
                )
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
                    fermatas=fermatas,
                    lyrics=lyrics,
                    flats=flats,
                    part_id=part_id,
                    guitar_articulations=guitar_marks(
                        phrase,
                        assignment,
                        times,
                        enabled=src.get("guitar_palm_mute") is True,
                        pull_off_enabled=src.get("guitar_pull_off") is True,
                    ),
                )
            offset += len(times)
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


class PdfEngraver:
    def __init__(self, resources: ExitStack) -> None:
        import verovio

        self._resources = resources
        self.toolkit: Any = verovio.toolkit(False)
        self.toolkit.setResourcePath(str(files("verovio") / "data"))
        self.toolkit.setOptions(
            {
                "pageWidth": 2100,
                "pageHeight": 2970,
                "scale": 40,
                "adjustPageHeight": False,
                "breaks": "encoded",
                "svgAdditionalAttribute": ["staff@n"],
                "header": "none",
                "footer": "none",
            }
        )

    @cached_property
    def _worker(self) -> tuple[IO[bytes], IO[bytes]]:
        return self._resources.enter_context(page_worker())

    def _page_svg(self, page: int, drum_staves: set[str]) -> str:
        svg: str = self.toolkit.renderToSVG(page)
        if drum_staves:
            # Verovio promotes a MusicXML key change to all staves in its internal score.
            page_svg = ET.fromstring(svg)
            for staff_svg in page_svg.findall(".//*[@class='staff']"):
                if staff_svg.get("data-n") in drum_staves:
                    for parent in staff_svg.iter():
                        for signature in parent.findall("./*[@class='keySig']"):
                            parent.remove(signature)
            svg = ET.tostring(page_svg, encoding="unicode")
        return svg

    def render(self, score: bytes, destination: Path) -> None:
        from reportlab.lib.pagesizes import A4  # type: ignore[import-untyped]
        from reportlab.lib.utils import ImageReader  # type: ignore[import-untyped]
        from reportlab.pdfgen.canvas import Canvas  # type: ignore[import-untyped]

        tree = ET.fromstring(score)
        title = tree.findtext("work/work-title", "Rehearsal score")
        names = tree.findall("part-list/score-part/part-name")
        part = names[0].text if len(names) == 1 else "Full score"
        bpm = tree.findtext(".//metronome/per-minute", "")
        drum_staves = set()
        staff_number = 1
        for xml_part in tree.findall("part"):
            if (
                xml_part.findtext(".//clef/sign") == "percussion"
                and xml_part.find(".//pitch") is None
            ):
                drum_staves.add(str(staff_number))
            staff_number += int(xml_part.findtext(".//attributes/staves", "1"))
        for measure in tree.findall("part/measure"):
            # Rasterizers may substitute unrelated glyphs for the SMuFL chord accidentals.
            # Keep semantic harmony in the exported XML and engrave portable chord labels.
            for harmony in measure.findall("harmony"):
                accidentals = {"-1": "b", "1": "#"}
                root = harmony.findtext("root/root-step", "") + accidentals.get(
                    harmony.findtext("root/root-alter", ""), ""
                )
                kind = harmony.find("kind")
                quality = kind.get("text", "").removesuffix("?") if kind is not None else ""
                bass = harmony.findtext("bass/bass-step", "") + accidentals.get(
                    harmony.findtext("bass/bass-alter", ""), ""
                )
                label = root + quality + ("/" + bass if bass else "")
                direction = ET.Element("direction", placement="above")
                words = element(
                    ET.SubElement(direction, "direction-type"),
                    "words",
                    label + ("?" if harmony.get("type") == "implied" else ""),
                )
                words.set("font-weight", "bold")
                if harmony.find("offset") is not None:
                    element(direction, "offset", harmony.findtext("offset"))
                index = list(measure).index(harmony)
                measure.remove(harmony)
                measure.insert(index, direction)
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
        if drum_staves and tree.find(".//key") is None:
            drum_staves.clear()
        worker = self._worker if pages > 1 else None
        if worker is not None:
            send(worker[0], self._page_svg(1, drum_staves))
        for page in range(1, pages + 1):
            next_error = None
            if worker is None:
                png = rasterize_page(self._page_svg(page, drum_staves))
            else:
                png = receive(worker[1])
                if page < pages:
                    # Rasterize one page ahead while ReportLab embeds this page.
                    try:
                        send(worker[0], self._page_svg(page + 1, drum_staves))
                    except Exception as exc:  # noqa: BLE001 - report in page order
                        next_error = exc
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
            if next_error is not None:
                raise next_error
        canvas.save()
