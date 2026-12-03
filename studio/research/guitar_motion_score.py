"""Score frozen motion candidates and actual TAB without changing note identity."""

import argparse
import json
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

from acoustic.features import RATE
from acoustic.file_identity import file_sha256
from acoustic.guitar_motion import MOTION_METHOD, Motion, motion_marks, motions
from acoustic.guitar_string_evidence import add_string_evidence
from acoustic.guitar_techniques import project
from acoustic.note_model import BasicPitch, NoteSpan
from acoustic.source_evidence import SourceEvidence
from acoustic.structure import rank_phrases
from acoustic.transcription import GridTranscriber
from acoustic.transcription_media import decode
from arrangement.allocation import arrange, parts
from arrangement.score.notation import score_xml
from arrangement.score.tablature import tab_xml
from research.guitar_legato_eval import window_count
from research.guitar_technique import count, load, pairs, summarize
from research.guitar_technique_score import (
    CachedBasicPitch,
    block_counts,
    bootstrap,
    fixed_grid,
    tab_notes,
)

Record = dict[str, Any]
KINDS = ("bend", "slide", "hammer_on", "pull_off", "vibrato")


def classify(label: str) -> str | None:
    if label == "Vib.":
        return "vibrato"
    for prefix, kind in (
        ("Bend ", "bend"),
        ("Slide ", "slide"),
        ("H from fret ", "hammer_on"),
        ("P from fret ", "pull_off"),
    ):
        if label.startswith(prefix):
            return kind
    return None


def candidate_marks(item: Record) -> list[Record]:
    notes = [NoteSpan(**n) for n in item["raw_notes"]]
    return motion_marks((Motion(NoteSpan(**r["note"]), r["values"]) for r in item["motion"]), notes)


def build_source(item: Record, saved: Path | None, tabcnn: bool) -> tuple[Record, Record]:
    notes = [NoteSpan(**n) for n in item["raw_notes"]]
    if saved:
        source = json.loads(saved.read_text())
        if (
            source["title"] != item["id"]
            or abs(source["timeline"][-1]["end"] - item["seconds"]) > 1e-6
        ):
            raise ValueError("Saved source mismatch")
        for p in source["phrases"]:
            p["guitar_technique_evidence"] = [
                m for m in p.get("guitar_technique_evidence", []) if m["method"] != MOTION_METHOD
            ]
        baseline = deepcopy(source)
        baseline.pop("guitar_pull_off", None)
        source["guitar_pull_off"] = True
        project(source["phrases"], source["timeline"], notes, candidate_marks(item))
        return baseline, source
    x = decode(Path(item["audio"]))
    timeline = fixed_grid(item["seconds"])
    cached = (Motion(NoteSpan(**r["note"]), r["values"]) for r in item["motion"])
    with patch("acoustic.guitar_techniques.motions", return_value=cached):
        result = GridTranscriber(
            CachedBasicPitch(notes), dedicated_guitar=True, guitar_pull_off=True
        ).transcribe("guitar", "user_supplied", x, timeline, 4, 4)
    evidence = SourceEvidence(x, timeline)
    evidence.add_track(result)
    phrases = evidence.phrases
    if tabcnn:
        add_string_evidence(Path(item["audio"]), phrases, timeline)
    rank_phrases(phrases, timeline)
    source = {
        "title": item["id"],
        "tempo": 120,
        "beats_per_bar": 4,
        "steps_per_beat": 4,
        "timeline": timeline,
        "phrases": phrases,
        "guitar_pull_off": True,
    }
    baseline = deepcopy(source)
    baseline.pop("guitar_pull_off", None)
    for p in baseline["phrases"]:
        p["guitar_technique_evidence"] = [
            m for m in p.get("guitar_technique_evidence", []) if m["method"] != MOTION_METHOD
        ]
    return baseline, source


def strip_marks(xml: bytes) -> bytes:
    root = ET.fromstring(xml)
    for note in root.findall(".//note"):
        for notations in note.findall("notations"):
            for tech in notations.findall("technical"):
                for label in tech.findall("other-technical"):
                    if label.text and classify(label.text):
                        tech.remove(label)
                if not len(tech):
                    notations.remove(tech)
            if not len(notations):
                note.remove(notations)
    ET.indent(root)
    return ET.tostring(root)


def render(
    item: Record, profile: Record, output: Path, saved: Path | None, tabcnn: bool
) -> list[Record]:
    base, source = build_source(item, saved, tabcnn)
    rows = arrange(source, profile)
    assert rows == arrange(base, profile), "Motion marks changed allocation"
    output.mkdir(parents=True, exist_ok=True)
    (output / "source.json").write_text(json.dumps(source, indent=2))
    written = []
    for j, track in enumerate(parts(source, profile, rows)):
        if track[0]["instrument"] != "guitar":
            continue
        xml = tab_xml(score_xml(item["id"], 120, [track], rows, source, True), "guitar")
        control = tab_xml(score_xml(item["id"], 120, [track], rows, base, True), "guitar")
        assert strip_marks(xml) == strip_marks(control), (
            "Pitch, durations, ties, fingerings or PM changed"
        )
        (output / f"P{j}.tab.musicxml").write_bytes(xml)
        (output / f"P{j}.base.tab.musicxml").write_bytes(control)
        written.extend(tab_notes(xml, classify))
    return [n for n in written if n["kinds"]]


def synthetic_subtypes(item: Record, predictions: list[Record]) -> Record:
    result = {}
    for kind in ("bend", "slide"):
        refs = [r for r in item["reference"] if kind in r["kinds"] and "exact" in r]
        marks = [r for r in predictions if r["kind"] == kind]
        match = pairs(refs, marks, 0.05)
        exact = 0
        for i, j in match:
            ref, mark = refs[i], marks[j]
            if kind == "bend":
                correct = mark["amount"] == (1 if ref["exact"] == "bend_half" else 2) and mark[
                    "release"
                ] == (ref["exact"] == "bend_release")
            else:
                correct = mark["target_pitch"] - mark["pitch"] == (
                    2 if ref["exact"] == "slide_up" else -2
                )
            exact += int(correct)
        result[kind] = {"matched": len(match), "exact_subtype": exact, "reference": len(refs)}
    return result


def evaluate(
    items: list[Record],
    output: Path,
    profile: Record | None,
    saved: Path | None,
    tabcnn: bool,
    tolerance: float,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    blocks: dict[tuple[str, str, str], list[Record]] = defaultdict(list)
    for item in items:
        marks = candidate_marks(item)
        pred = {"raw": [{**m, "kinds": [m["kind"]]} for m in marks]}
        if profile is not None:
            pred["tab"] = (
                render(
                    item,
                    profile,
                    output / "scores" / item["id"],
                    saved / item["id"] / "source.json" if saved else None,
                    tabcnn,
                )
                if marks
                else []
            )
        row = {"id": item["id"], "seconds": item["seconds"], "predictions": pred, "results": {}}
        if "player" in item:
            row["player"] = item["player"]
        if any("exact" in r for r in item.get("reference", [])):
            row["synthetic_subtypes"] = synthetic_subtypes(item, marks)
        for endpoint, predictions in pred.items():
            row["results"][endpoint] = {}
            for kind in KINDS:
                if "beats" in item:
                    expanded = [{**r, "kind": k} for r in predictions for k in r["kinds"]]
                    result = {"window": window_count(item, expanded, kind)}
                elif "category" in item:
                    positive = item["category"] == kind
                    present = any(kind in r["kinds"] for r in predictions)
                    result = {
                        "clip": {
                            "tp": int(present and positive),
                            "fp": int(present and not positive),
                            "fn": int(not present and positive),
                            "seconds": item["seconds"],
                        }
                    }
                else:
                    result = {
                        rule: count(item, predictions, kind, tol, interval)
                        for rule, tol, interval in (
                            ("onset", tolerance, False),
                            ("interval", tolerance, True),
                            ("onset50", 0.05, False),
                            ("interval50", 0.05, True),
                        )
                    }
                    for rule, tol, interval in (
                        ("onset", tolerance, False),
                        ("interval", tolerance, True),
                        ("onset50", 0.05, False),
                        ("interval50", 0.05, True),
                    ):
                        blocks[endpoint, kind, rule].extend(
                            block_counts(item, predictions, kind, tol, interval)
                        )
                row["results"][endpoint][kind] = result
        rows.append(row)
        print(item["id"], {k: len(v) for k, v in pred.items()}, flush=True)
    summary: Record = {}
    for endpoint in rows[0]["results"] if rows else []:
        summary[endpoint] = {}
        for kind in KINDS:
            summary[endpoint][kind] = {}
            for rule in rows[0]["results"][endpoint][kind]:
                values = [r["results"][endpoint][kind][rule] for r in rows]
                f1 = [summarize([v])["f1"] for v in values]
                m = {
                    **summarize(values),
                    "macro_f1": float(np.mean(f1)),
                    "sd_f1": float(np.std(f1)),
                    "paired95": bootstrap(values),
                    "baseline_f1": 0.0,
                }
                if (endpoint, kind, rule) in blocks:
                    m["paired16s95"] = bootstrap(blocks[endpoint, kind, rule])
                if rule == "window":
                    groups: dict[str, list[Record]] = defaultdict(list)
                    for row, value in zip(rows, values):
                        groups[row["player"]].append(value)
                    by_player = {
                        player: {k: sum(v[k] for v in vals) for k in ("tp", "fp", "fn", "seconds")}
                        for player, vals in groups.items()
                    }
                    m["by_player"] = {k: summarize([v]) for k, v in by_player.items()}
                    m["paired_player95"] = bootstrap(list(by_player.values()))
                summary[endpoint][kind][rule] = m
    (output / "per-item.json").write_text(json.dumps(rows, indent=2))
    (output / "summary.json").write_text(json.dumps(summary, indent=2))


def extract_directory(data: Path, output: Path, fixture: bool) -> None:
    model = BasicPitch()
    output.mkdir(parents=True, exist_ok=True)
    for path in sorted(data.rglob("*.wav")):
        dest = output / (path.stem + ".json")
        if dest.exists():
            continue
        x = decode(path)
        notes = model.predict(x, family="guitar")
        item: Record = {
            "id": path.stem,
            "audio": str(path),
            "audio_sha256": file_sha256(path),
            "seconds": len(x) / RATE,
            "raw_notes": [asdict(n) for n in notes],
            "motion": [asdict(m) for m in motions(x, notes)],
        }
        if fixture:
            item["reference"] = json.loads((data / "references.json").read_text())
        else:
            item["category"] = {"hammer-on": "hammer_on", "pull-off": "pull_off"}.get(
                path.parent.name, path.parent.name
            )
        dest.write_text(json.dumps(item, allow_nan=False) + "\n")
        print(path.stem, len(item["motion"]), flush=True)


def separation_replay(root: Path, output: Path) -> None:
    """Existing separator outputs; no new model job or fabricated technique labels."""
    model = BasicPitch()
    output.mkdir(parents=True, exist_ok=True)
    rows: list[Record] = []
    for track in sorted((root / "rendered/test").iterdir()):
        paths = {
            "reference": track / "guitar.wav",
            "bs_roformer": root
            / "runs/test"
            / track.name
            / "bs-roformer-sw-fixed-installed/guitar.wav",
            "mega53": root / "runs/test" / track.name / "mvsep-mega-53/guitar.wav",
        }
        for condition, path in paths.items():
            if not path.is_file():
                continue
            x = decode(path)
            notes = model.predict(x, family="guitar")
            marks = motion_marks(motions(x, notes), notes)
            row: Record = {
                "id": track.name,
                "condition": condition,
                "path": str(path),
                "sha256": file_sha256(path),
                "seconds": len(x) / RATE,
                "candidate_marks": marks,
                "enabled_marks": [],
            }
            rows.append(row)
            print(track.name, condition, len(marks), flush=True)
    (output / "per-item.json").write_text(json.dumps(rows, indent=2))
    summary = {}
    for condition in ("reference", "bs_roformer", "mega53"):
        cohort = [r for r in rows if r["condition"] == condition]
        seconds = sum(r["seconds"] for r in cohort)
        summary[condition] = {
            "seconds": seconds,
            "tracks": len(cohort),
            "candidate_counts": {
                k: sum(m["kind"] == k for r in cohort for m in r["candidate_marks"]) for k in KINDS
            },
            "enabled_counts": {k: 0 for k in KINDS},
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--saved", type=Path)
    parser.add_argument("--tabcnn", action="store_true")
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--extract", choices=("clips", "fixture"))
    parser.add_argument("--separation-replay", action="store_true")
    a = parser.parse_args()
    if a.separation_replay:
        separation_replay(a.input, a.output)
    elif a.extract:
        extract_directory(a.input, a.output, a.extract == "fixture")
    else:
        evaluate(
            load(a.input),
            a.output,
            json.loads(a.profile.read_text()) if a.profile else None,
            a.saved,
            a.tabcnn,
            a.tolerance,
        )
