"""Prepare score PDFs and inspect draft MusicXML without asserting recognition accuracy."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any


def source_info(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }


def write_json(path: Path, data: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def prepare(args: argparse.Namespace) -> None:
    import pdfplumber

    if args.output.exists():
        raise FileExistsError(args.output)
    with pdfplumber.open(args.pdf) as document:
        pages = []
        for number, page in enumerate(document.pages, 1):
            stem = f"page-{number:02d}"
            pages.append((number, page, stem))
        args.output.mkdir(parents=True, exist_ok=False)
        page_results = []
        for number, page, stem in pages:
            page.to_image(resolution=args.dpi).save(args.output / f"{stem}.png")
            text = page.extract_text() or ""
            (args.output / f"{stem}.txt").write_text(text, encoding="utf-8")
            glyphs = [
                {
                    key: char.get(key)
                    for key in ("text", "fontname", "x0", "top", "x1", "bottom")
                }
                for char in page.chars
            ]
            geometry = {
                "page": number,
                "coordinates": "PDF points, origin at upper left",
                "words": page.extract_words(),
                "glyphs": glyphs,
                "lines": page.lines,
                "curves": page.curves,
                "rectangles": page.rects,
            }
            write_json(args.output / f"{stem}-geometry.json", geometry)
            page_results.append(
                {
                    "page": number,
                    "size_points": [page.width, page.height],
                    "characters": len(page.chars),
                    "images": len(page.images),
                    "lines": len(page.lines),
                    "curves": len(page.curves),
                    "rectangles": len(page.rects),
                    "fonts": dict(Counter(char["fontname"] for char in page.chars)),
                    "preview": f"{stem}.png",
                    "text": f"{stem}.txt",
                    "geometry": f"{stem}-geometry.json",
                    "review_status": "not_reviewed",
                }
            )
    write_json(
        args.output / "manifest.json",
        {
            "source": source_info(args.pdf),
            "page_count": len(page_results),
            "preview_dpi": args.dpi,
            "pages": page_results,
            "status": "prepared",
            "notice": "Text and geometry are evidence, not decoded musical events.",
        },
    )
    print(args.output / "manifest.json")


def crop(args: argparse.Namespace) -> None:
    import pdfplumber

    if args.output.exists() or args.output.with_suffix(".source.json").exists():
        raise FileExistsError(args.output)
    with pdfplumber.open(args.pdf) as document:
        if not 1 <= args.page <= len(document.pages):
            raise ValueError("Page number is outside the PDF")
        page = document.pages[args.page - 1]
        x0, top, x1, bottom = args.box
        if not (0 <= x0 < x1 <= page.width and 0 <= top < bottom <= page.height):
            raise ValueError("Crop box must be inside the page in PDF points")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        page.crop(tuple(args.box)).to_image(resolution=args.dpi).save(args.output)
    write_json(
        args.output.with_suffix(".source.json"),
        {
            "source": source_info(args.pdf),
            "page": args.page,
            "box_points": args.box,
            "coordinates": "PDF points, origin at upper left",
            "dpi": args.dpi,
            "image": source_info(args.output),
            "review_status": "not_reviewed",
        },
    )
    print(args.output)


def omr(args: argparse.Namespace) -> None:
    from homr_offline import HOMR_VERSION

    original = args.image.resolve(strict=True)
    if original.suffix.lower() != ".png" or not original.is_file():
        raise ValueError("OMR input must be a PNG crop")
    image_info = source_info(original)
    sidecar = original.with_suffix(".source.json")
    crop_source = None
    if sidecar.is_file():
        with sidecar.open(encoding="utf-8") as stream:
            crop_source = json.load(stream)
        recorded_image = (
            crop_source.get("image") if isinstance(crop_source, dict) else None
        )
        if (
            not isinstance(recorded_image, dict)
            or recorded_image.get("sha256") != image_info["sha256"]
        ):
            raise ValueError("Crop sidecar does not match the input PNG")

    output = args.output.absolute()
    output.mkdir(parents=True)
    image = output / "crop.png"
    shutil.copyfile(original, image)
    if crop_source is not None:
        shutil.copyfile(sidecar, image.with_suffix(".source.json"))
    log = output / "homr.log"
    worker = Path(__file__).with_name("homr_offline.py").absolute()
    command = [
        str(args.homr_python.expanduser().absolute()),
        "-I",
        str(worker),
        str(image),
    ]
    if args.tempo is not None:
        command.extend(["--output-tempo", str(args.tempo)])
    with log.open("x", encoding="utf-8") as stream:
        result = subprocess.run(
            command,
            cwd=output,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
            env={
                **os.environ,
                "HOMR_COREML_MODEL_CACHE_DIR": str(output / "coreml-cache"),
            },
        )
    if result.returncode:
        raise RuntimeError(f"homr exited with status {result.returncode}. See {log}.")
    xml = image.with_suffix(".musicxml")
    if not xml.is_file() or not xml.stat().st_size:
        raise RuntimeError(f"homr produced no MusicXML. See {log}.")
    manifest = output / "manifest.json"
    write_json(
        manifest,
        {
            "status": "not_reviewed",
            "engine": {"id": "homr", "version": HOMR_VERSION},
            "image": image_info,
            "pdf_crop": crop_source,
            "musicxml": {"path": xml.name, "sha256": source_info(xml)["sha256"]},
            "log": log.name,
        },
    )
    print(manifest)


def _tie_data(event: Any) -> list[dict[str, Any]]:
    from music21 import note

    if event.isRest:
        return []
    notes = list(event.notes) if hasattr(event, "notes") else [event]
    result = []
    for item in notes:
        pitch = getattr(item, "pitch", None)
        record: dict[str, Any] = {
            "pitch": pitch.nameWithOctave if pitch else None,
            "type": item.tie.type if item.tie else None,
        }
        if isinstance(item, note.Unpitched):
            record["display_pitch"] = f"{item.displayStep}{item.displayOctave}"
        result.append(record)
    return result


def _context_changes(measure: Any) -> list[dict[str, Any]]:
    from music21 import clef, instrument, key, meter

    changes = []
    classes = (clef.Clef, key.KeySignature, meter.TimeSignature, instrument.Instrument)
    for item in measure.recurse().getElementsByClass(classes):
        value: dict[str, Any]
        if isinstance(item, clef.Clef):
            value = {"class": type(item).__name__, "sign": item.sign, "line": item.line}
            field = "clef"
        elif isinstance(item, key.KeySignature):
            value = {"sharps": item.sharps}
            field = "key"
        elif isinstance(item, meter.TimeSignature):
            value = {"ratio": item.ratioString}
            field = "time"
        else:
            value = {
                "class": type(item).__name__,
                "name": item.instrumentName,
                "transposition_semitones": (
                    item.transposition.semitones if item.transposition else 0
                ),
            }
            field = "instrument"
        changes.append(
            {
                "field": field,
                "offset_in_measure": float(item.getOffsetInHierarchy(measure)),
                "value": value,
            }
        )
    return changes


def _part_instrument(part: Any) -> dict[str, Any] | None:
    item = part.getInstrument(returnDefault=False)
    if item is None:
        return None
    return {
        "class": type(item).__name__,
        "name": item.instrumentName,
        "transposition_semitones": item.transposition.semitones
        if item.transposition
        else None,
        "status": "not_reviewed" if item.instrumentName else "not_specified",
    }


def inspect_score(args: argparse.Namespace) -> None:
    from music21 import (
        articulations,
        converter,
        harmony,
        key,
        meter,
        note,
        percussion,
        spanner,
        stream,
    )

    score = converter.parse(str(args.musicxml))
    if not isinstance(score, stream.Score):
        raise ValueError("Expected a MusicXML score")  # noqa: TRY004
    args.output.mkdir(parents=True, exist_ok=False)
    parts = []
    issues = []
    pitched_count = 0
    for index, part in enumerate(score.parts, 1):
        events = []
        pitches: list[float] = []
        durations = []
        techniques: Counter[str] = Counter()
        harmonies = []
        measures = list(part.getElementsByClass(stream.Measure))
        event_ids: dict[int, str] = {}
        for position, measure in enumerate(measures):
            for event_index, event in enumerate(measure.recurse().notesAndRests, 1):
                event_ids[id(event)] = f"p{index}-m{position + 1}-e{event_index}"
        for position, measure in enumerate(measures):
            signature = measure.timeSignature or measure.getContextByClass(
                meter.TimeSignature
            )
            actual = float(measure.highestTime)
            expected = float(signature.barDuration.quarterLength) if signature else None
            if expected is None or abs(actual - expected) > 0.00001:
                issues.append(
                    {
                        "part": index,
                        "measure": measure.number,
                        "measure_index": position + 1,
                        "kind": "missing_meter"
                        if expected is None
                        else "measure_duration_mismatch",
                        "quarter_length": actual,
                        "expected_quarter_length": expected,
                        "boundary_measure": position in (0, len(measures) - 1),
                        "status": "needs_review",
                    }
                )
            for symbol in measure.recurse().getElementsByClass(harmony.ChordSymbol):
                harmonies.append(
                    {
                        "measure": measure.number,
                        "offset_in_measure": float(
                            symbol.getOffsetInHierarchy(measure)
                        ),
                        "figure": symbol.figure,
                    }
                )
            for event in measure.recurse().notesAndRests:
                if isinstance(event, harmony.Harmony):
                    continue
                event_pitches = list(event.pitches)
                pitched_count += len(event_pitches)
                pitches.extend(float(pitch.midi) for pitch in event_pitches)
                duration = float(event.duration.quarterLength)
                if event_pitches and duration > 0:
                    durations.append(duration)
                names = [
                    type(item).__name__
                    for item in (*event.articulations, *event.expressions)
                ]
                techniques.update(names)
                kind = "rest" if event.isRest else "pitched"
                if isinstance(event, note.Unpitched):
                    kind = "unpitched"
                if isinstance(event, percussion.PercussionChord):
                    kind = "percussion_chord"
                voice = event.getContextByClass(stream.Voice)
                individual_ties = _tie_data(event)
                tie_types = {item["type"] for item in individual_ties}
                if len(individual_ties) > 1 and len(tie_types) > 1:
                    issues.append(
                        {
                            "event_id": event_ids[id(event)],
                            "kind": "mixed_chord_ties",
                            "status": "needs_review",
                        }
                    )
                if hasattr(event, "notes"):
                    note_objects = list(event.notes)
                elif event_pitches or isinstance(event, note.Unpitched):
                    note_objects = [event]
                else:
                    note_objects = []
                pitch_details = []
                for note_object in note_objects:
                    note_pitch = getattr(note_object, "pitch", None)
                    pitch_detail: dict[str, Any] = {
                        "pitch": note_pitch.nameWithOctave if note_pitch else None,
                        "tie": note_object.tie.type if note_object.tie else None,
                        "string": [
                            item.number
                            for item in note_object.articulations
                            if isinstance(item, articulations.StringIndication)
                        ]
                        or None,
                        "fret": [
                            item.number
                            for item in note_object.articulations
                            if isinstance(item, articulations.FretIndication)
                        ]
                        or None,
                    }
                    if isinstance(note_object, note.Unpitched):
                        pitch_detail["display_pitch"] = (
                            f"{note_object.displayStep}{note_object.displayOctave}"
                        )
                    pitch_details.append(pitch_detail)
                string_values = [
                    item.number
                    for item in event.articulations
                    if isinstance(item, articulations.StringIndication)
                ]
                fret_values = [
                    item.number
                    for item in event.articulations
                    if isinstance(item, articulations.FretIndication)
                ]
                events.append(
                    {
                        "event_id": event_ids[id(event)],
                        "measure": measure.number,
                        "measure_index": position + 1,
                        "offset_in_measure": float(event.getOffsetInHierarchy(measure)),
                        "voice": str(voice.id) if voice else None,
                        "staff_number": getattr(event, "staffNumber", None),
                        "staff_status": "available"
                        if getattr(event, "staffNumber", None) is not None
                        else "not_exposed_by_music21_event",
                        "quarter_length": duration,
                        "kind": kind,
                        "pitches": [pitch.nameWithOctave for pitch in event_pitches],
                        "midi_pitches": [float(pitch.midi) for pitch in event_pitches],
                        "grace": event.duration.isGrace,
                        "tie": event.tie.type if event.tie else None,
                        "ties": individual_ties,
                        "pitch_details": pitch_details,
                        "string": string_values or None,
                        "fret": fret_values or None,
                        "notations": names,
                    }
                )
        slurs = []
        for item in part.spannerBundle:
            spanned = list(item.getSpannedElements())
            slurs.append(
                {
                    "type": type(item).__name__,
                    "start_event_id": event_ids.get(id(spanned[0]))
                    if spanned
                    else None,
                    "end_event_id": event_ids.get(id(spanned[-1])) if spanned else None,
                    "status": "not_reviewed"
                    if isinstance(item, spanner.Slur)
                    else "unsupported_type_preserved",
                }
            )
        parts.append(
            {
                "part_index": index,
                "name": part.partName,
                "measure_count": len(measures),
                "written_pitch_range_midi": [min(pitches), max(pitches)]
                if pitches
                else None,
                "shortest_pitched_quarter_length": min(durations)
                if durations
                else None,
                "notations": dict(techniques),
                "key_signatures": [
                    {
                        "measure": item.measureNumber,
                        "measure_index": next(
                            (
                                i + 1
                                for i, m in enumerate(measures)
                                if m.number == item.measureNumber
                            ),
                            None,
                        ),
                        "offset_in_measure": float(
                            item.getOffsetInHierarchy(
                                next(
                                    (
                                        m
                                        for m in measures
                                        if m.number == item.measureNumber
                                    ),
                                    part,
                                )
                            )
                        ),
                        "sharps": item.sharps,
                    }
                    for item in part.recurse().getElementsByClass(key.KeySignature)
                ],
                "context_changes": [
                    {"measure_index": i + 1, "measure": measure.number, **change}
                    for i, measure in enumerate(measures)
                    for change in _context_changes(measure)
                ],
                "part_instrument": _part_instrument(part),
                "staff_identity_status": "event staffNumber when available; otherwise not exposed",
                "written_harmonies": harmonies,
                "events": events,
                "spanners": slurs,
            }
        )
    mixed_ties = any(issue["kind"] == "mixed_chord_ties" for issue in issues)
    result = {
        "source": source_info(args.musicxml),
        "status": "needs_review" if issues else "not_reviewed",
        "parts": parts,
        "issues": issues,
        "notice": "Musical values come from the draft XML, not independent PDF verification.",
        "pitch_reference": "Written XML pitches; verify tuning and transposition before playback.",
    }
    if pitched_count >= 4:
        inferred = score.analyze("key")
        result["global_key_estimate"] = {
            "tonic": inferred.tonic.name,
            "mode": inferred.mode,
            "correlation": inferred.correlationCoefficient,
            "status": "inferred",
            "notice": "Global estimate can conceal modulation; correlation is not accuracy.",
        }
    midi_requested = bool(args.midi)
    if midi_requested:
        result["midi"] = {"status": "pending"}
    analysis_path = args.output / "xml-analysis.json"
    write_json(analysis_path, result)
    if midi_requested:
        if mixed_ties:
            result["midi"] = {
                "status": "blocked",
                "reason": "mixed chord ties require independent MIDI review",
            }
        else:
            midi_path = args.output / "draft.mid"
            try:
                score.write("midi", fp=str(midi_path))
            except Exception as error:  # noqa: BLE001
                if midi_path.exists():
                    midi_path.unlink()
                result["midi"] = {
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            else:
                result["midi"] = {
                    "path": str(midi_path.resolve()),
                    "status": "draft",
                    "playback_order": "library-expanded; mapping not verified",
                }
        with analysis_path.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(args.output / "xml-analysis.json")


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser(
        "prepare", help="Render pages and extract positioned text"
    )
    prepare_parser.add_argument("pdf", type=Path)
    prepare_parser.add_argument("--output", type=Path, required=True)
    prepare_parser.add_argument("--dpi", type=positive_int, default=130)
    prepare_parser.set_defaults(run=prepare)
    crop_parser = commands.add_parser(
        "crop", help="Render a source-linked region for recognition"
    )
    crop_parser.add_argument("pdf", type=Path)
    crop_parser.add_argument("--page", type=positive_int, required=True)
    crop_parser.add_argument("--box", nargs=4, type=float, required=True)
    crop_parser.add_argument("--output", type=Path, required=True)
    crop_parser.add_argument("--dpi", type=positive_int, default=300)
    crop_parser.set_defaults(run=crop)
    omr_parser = commands.add_parser(
        "omr", help="Recognize a PNG crop locally with homr"
    )
    omr_parser.add_argument("image", type=Path)
    omr_parser.add_argument("--output", type=Path, required=True)
    omr_parser.add_argument("--homr-python", type=Path, default=Path(sys.executable))
    omr_parser.add_argument("--tempo", type=positive_int)
    omr_parser.set_defaults(run=omr)
    analyze_parser = commands.add_parser(
        "analyze", help="Inspect draft XML and optionally export MIDI"
    )
    analyze_parser.add_argument("musicxml", type=Path)
    analyze_parser.add_argument("--output", type=Path, required=True)
    analyze_parser.add_argument("--midi", action="store_true")
    analyze_parser.set_defaults(run=inspect_score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
