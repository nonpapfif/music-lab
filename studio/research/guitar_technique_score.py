"""Paired raw and actual TAB technique scoring on a fixed, label-free grid."""

import argparse
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from acoustic.features import RATE, Audio
from acoustic.guitar_technique_features import Candidate
from acoustic.guitar_techniques import technique_scores
from acoustic.note_model import BasicPitch, NoteSpan
from acoustic.source_evidence import SourceEvidence
from acoustic.structure import rank_phrases
from acoustic.transcription import GridTranscriber
from acoustic.transcription_media import decode
from arrangement.allocation import arrange, parts
from arrangement.score.guitar_marks import LABELS
from arrangement.score.notation import score_xml
from arrangement.score.tablature import tab_xml
from research.guitar_technique import KINDS, count, load, pairs, summarize

Record = dict[str, Any]


class CachedBasicPitch(BasicPitch):
    """Reuse the measured current default's raw candidates, not oracle notes."""

    def __init__(self, notes: list[NoteSpan]):
        self.notes = notes

    def predict(self, x: Audio, *, family: str | None = None) -> list[NoteSpan]:
        assert family == "guitar"
        return self.notes


def raw_marks(item: Record) -> list[Record]:
    marks = []
    for row in item["candidates"]:
        note = NoteSpan(**row["note"])
        scores = technique_scores(Candidate(note, tuple(row["features"])))
        if scores:
            marks.append({**asdict(note), "kinds": sorted(scores)})
    return marks


def fixed_grid(seconds: float) -> list[Record]:
    # 120 BPM, 4/4, 16th notes. No label-derived alignment or tempo.
    timeline = []
    for index, start in enumerate(np.arange(0, seconds, 2.0), 1):
        end = min(float(start + 2), seconds)
        ticks = [float(t) for t in np.arange(start, end - 1e-8, 0.125)]
        if not ticks:
            continue
        timeline.append(
            {
                "bar": index,
                "start": float(start),
                "end": end,
                "beats": ticks[::4],
                "cell_starts": ticks,
            }
        )
    return timeline


def tab_notes(xml: bytes) -> list[Record]:
    """Read printed note intervals, chord onsets and ties from actual TAB XML."""
    root = ET.fromstring(xml)
    divisions = int(root.findtext("./part/measure/attributes/divisions", "1"))
    labels = {v: k for k, v in LABELS.items()}
    cursor = 0.0
    open_notes: dict[int, Record] = {}
    notes: list[Record] = []
    previous_start = 0.0
    for measure in root.findall("./part/measure"):
        # On this fixed grid every duration is a quarter-note fraction at 120 BPM.
        for note in measure.findall("note"):
            duration = int(note.findtext("duration", "0")) / divisions * 0.5
            if note.find("chord") is None:
                previous_start = cursor
                cursor += duration
            start = previous_start
            pitch_el = note.find("pitch")
            if pitch_el is None:
                continue
            pitch = (
                12 * (int(pitch_el.findtext("octave", "0")) + 1)
                + {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[
                    pitch_el.findtext("step", "")
                ]
                + int(pitch_el.findtext("alter", "0"))
            )
            tie = {el.get("type") for el in note.findall("tie")}
            kinds = [
                labels[el.text]
                for el in note.findall("notations/technical/other-technical")
                if el.text in labels
            ]
            if "stop" in tie and pitch in open_notes:
                previous = open_notes[pitch]
                previous["end"] = start + duration
                previous["kinds"].extend(k for k in kinds if k not in previous["kinds"])
            else:
                previous = {"pitch": pitch, "start": start, "end": start + duration, "kinds": kinds}
                notes.append(previous)
            if "start" in tie:
                open_notes[pitch] = previous
            else:
                open_notes.pop(pitch, None)
    return notes


def score_item(item: Record, profile: Record, output: Path) -> list[Record]:
    x = decode(Path(item["audio"]))
    timeline = fixed_grid(len(x) / RATE)
    result = GridTranscriber(
        CachedBasicPitch([NoteSpan(**n) for n in item["raw_notes"]])
    ).transcribe("guitar", "user_supplied", x, timeline, 4, 4)
    evidence = SourceEvidence(x, timeline)
    evidence.add_track(result)
    phrases = evidence.phrases
    rank_phrases(phrases, timeline)
    source = {
        "title": item["id"],
        "tempo": 120,
        "beats_per_bar": 4,
        "steps_per_beat": 4,
        "timeline": timeline,
        "phrases": phrases,
    }
    base = deepcopy(source)
    for p in base["phrases"]:
        p.pop("guitar_technique_evidence", None)
    rows = arrange(source, profile)
    assert rows == arrange(base, profile), "Technique evidence changed arrangement"
    tracks = list(parts(source, profile, rows))
    output.mkdir(parents=True, exist_ok=True)
    (output / "source.json").write_text(json.dumps(source, indent=2))
    notes = []
    for index, track in enumerate(tracks):
        if track[0]["instrument"] != "guitar":
            continue
        xml = tab_xml(score_xml(item["id"], 120, [track], rows, source, True), "guitar")
        baseline = tab_xml(score_xml(item["id"], 120, [track], rows, base, True), "guitar")
        written = tab_notes(xml)
        control = tab_notes(baseline)
        assert not any(n["kinds"] for n in control)
        assert [{**n, "kinds": []} for n in written] == control
        (output / f"P{index + 1}.tab.musicxml").write_bytes(xml)
        (output / f"P{index + 1}.base.tab.musicxml").write_bytes(baseline)
        notes.extend(written)
    return [n for n in notes if n["kinds"]]


def bootstrap(rows: list[Record], samples: int = 2000) -> Record:
    """Recording-paired interval for absolute F1 change from no technique marks."""
    if not rows:
        return {"micro": [0.0, 0.0], "macro": [0.0, 0.0]}
    rng = np.random.default_rng(20261203)
    micros, macros = [], []
    for _ in range(samples):
        cohort = [rows[i] for i in rng.integers(0, len(rows), size=len(rows))]
        micros.append(summarize(cohort)["f1"])
        macros.append(float(np.mean([summarize([i])["f1"] for i in cohort])))
    return {
        "micro": np.quantile(micros, [0.025, 0.975]).tolist(),
        "macro": np.quantile(macros, [0.025, 0.975]).tolist(),
    }


def block_counts(
    item: Record, estimated: list[Record], kind: str, tolerance: float, interval: bool
) -> list[Record]:
    """Fixed 16-second blocks preserve globally paired events and FP attribution."""
    cuts = max(1, int(np.ceil(item["seconds"] / 16)))
    rows: list[Record] = [
        {"tp": 0, "fp": 0, "fn": 0, "seconds": min(16.0, item["seconds"] - 16 * j)}
        for j in range(cuts)
    ]
    ref = [n for n in item["reference"] if kind in n["kinds"]]
    est = [n for n in estimated if kind in n["kinds"]]
    matched = pairs(ref, est, tolerance, interval)
    ri, ei = {a for a, _ in matched}, {b for _, b in matched}
    for i, r in enumerate(ref):
        j = min(cuts - 1, max(0, int(r["start"] // 16)))
        rows[j]["tp" if i in ri else "fn"] += 1
    for i, e in enumerate(est):
        if i not in ei:
            j = min(cuts - 1, max(0, int(e["start"] // 16)))
            rows[j]["fp"] += 1
    return rows


def evaluate(items: list[Record], output: Path, tolerance: float, profile: Record | None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    per_item = []
    blocks: dict[tuple[str, str, str], list[Record]] = {}
    for item in items:
        marks = raw_marks(item)
        endpoints = {"raw": marks}
        if profile is not None:
            endpoints["tab"] = score_item(item, profile, output / "scores" / item["id"])
        row: Record = {"id": item["id"], "seconds": item["seconds"], "endpoints": {}}
        for endpoint, predictions in endpoints.items():
            row["endpoints"][endpoint] = {
                kind: {
                    "onset": count(item, predictions, kind, tolerance),
                    "interval": count(item, predictions, kind, tolerance, True),
                }
                for kind in KINDS
            }
            for rule in ("onset", "interval"):
                per_kind = [
                    block_counts(item, predictions, kind, tolerance, rule == "interval")
                    for kind in KINDS
                ]
                for kind, counts in zip(KINDS, per_kind):
                    blocks.setdefault((endpoint, kind, rule), []).extend(counts)
                joint = [
                    {k: sum(c[k] for c in cells) for k in ("tp", "fp", "fn")}
                    | {"seconds": cells[0]["seconds"]}
                    for cells in zip(*per_kind)
                ]
                blocks.setdefault((endpoint, "all", rule), []).extend(joint)
        per_item.append(row)
        print(item["id"], {e: len(p) for e, p in endpoints.items()}, flush=True)
    results: Record = {}
    for endpoint in per_item[0]["endpoints"] if per_item else []:
        results[endpoint] = {}
        for kind in (*KINDS, "all"):
            results[endpoint][kind] = {}
            for rule in ("onset", "interval"):
                if kind == "all":
                    rows = []
                    for item in per_item:
                        c = item["endpoints"][endpoint]
                        rows.append(
                            {k: sum(c[tech][rule][k] for tech in KINDS) for k in ("tp", "fp", "fn")}
                            | {"seconds": item["seconds"]}
                        )
                else:
                    rows = [i["endpoints"][endpoint][kind][rule] for i in per_item]
                f1 = [summarize([r])["f1"] for r in rows]
                results[endpoint][kind][rule] = {
                    **summarize(rows),
                    "macro_f1": float(np.mean(f1)),
                    "sd_f1": float(np.std(f1)),
                    "paired95": bootstrap(rows),
                    "paired16s95": bootstrap(blocks[endpoint, kind, rule]),
                    "baseline": summarize(
                        [{**r, "tp": 0, "fp": 0, "fn": r["tp"] + r["fn"]} for r in rows]
                    ),
                }
    (output / "per-item.json").write_text(json.dumps(per_item, indent=2))
    (output / "summary.json").write_text(json.dumps(results, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tolerance", type=float, required=True)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text()) if args.profile else None
    evaluate(load(args.features), args.output, args.tolerance, profile)


if __name__ == "__main__":
    main()
