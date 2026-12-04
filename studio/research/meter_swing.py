"""Frozen annotation-transfer and oracle-note quantization benchmarks (no audio inference)."""

import argparse
import csv
import itertools
import json
import statistics
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from acoustic.clock_features import RATE
from acoustic.file_identity import file_sha256
from acoustic.note_grid import NearestNoteGrid
from acoustic.note_model import NoteSpan
from acoustic.rhythm import recording_grid, source_timeline
from arrangement.score.clock import ScoreClock
from arrangement.score.notation import score_xml
from arrangement.score.performance import Tracks
from research.transcription_gt.metrics import score

Record = dict[str, Any]


def quarter_bars(path: Path) -> list[list[float]]:
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    groups = [list(g) for _, g in itertools.groupby(rows, key=lambda r: r[2])]
    if any(int(r[1]) != i + 1 for g in groups for i, r in enumerate(g)):
        return []
    if len(groups) < 4:
        return []
    # Exclude the potentially partial first and last measures. The last group
    # supplies the terminal downbeat of the complete reference excerpt.
    return [[float(r[0]) for r in g] for g in groups[1:]]


def freeze(harmonix: Path, guitarset: Path) -> Record:
    metadata = harmonix / "metadata.csv"
    cases = []
    with metadata.open() as stream:
        for row in csv.DictReader(stream):
            if not row["Time Signature"].endswith("|4"):
                continue
            path = harmonix / "beats_and_downbeats" / f"{row['File']}.txt"
            if not path.is_file():
                continue
            groups = quarter_bars(path)
            meters = {len(g) for g in groups[:-1]}
            if len(meters) > 1 and 4 in meters and all(1 <= n <= 16 for n in meters):
                cases.append({"path": str(path), "sha256": file_sha256(path)})
    jazz = [
        {"path": str(path), "sha256": file_sha256(path)}
        for path in sorted(guitarset.glob("*Jazz*.jams"))
    ]
    if not cases or not jazz:
        raise ValueError("Both public annotation cohorts must be present")
    return {
        "schema": 1,
        "split": "all eligible quarter-beat Harmonix and available GuitarSet jazz, test only",
        "metadata": {"path": str(metadata), "sha256": file_sha256(metadata)},
        "harmonix": sorted(cases, key=lambda x: x["path"]),
        "guitarset": jazz,
        "swing": 2 / 3,
        "grid_steps": [2, 4],
        "downbeat_tolerance_seconds": 0.07,
        "note_onset_tolerance_seconds": 0.05,
        "pitch_tolerance_cents": 50,
        "offset_ratio": 0.2,
        "offset_min_tolerance_seconds": 0.05,
        "gates": {
            "meter_transfer": "all candidate downbeats and beat counts exact (within sample rounding)",
            "musicxml": "every candidate complete bar has its supplied time signature and duration",
            "swing": "measure paired timing/F1 without tuning; no auto-detection or default claim",
        },
    }


def verify(item: Record) -> Path:
    path = Path(item["path"])
    if file_sha256(path) != item["sha256"]:
        raise ValueError(f"Frozen annotation changed: {path}")
    return path


def clocked_bars(
    beat_times: list[float], end: float, steps: int, mapping: Record | None
) -> tuple[float, list[Record]]:
    tempo = float(60 / np.median(np.diff(beat_times)))
    # A silent recording isolates annotation transfer from audio detection. Exercise
    # the same declaration validation and construction as the recording/session API.
    silence = np.broadcast_to(np.float64(0), (round(end * RATE),))
    if mapping is not None:
        tempo, _, _, _, bars = recording_grid(
            silence, None, 4, None, steps, {**mapping, "beat_times": beat_times}
        )
    else:
        bars = source_timeline(silence, beat_times, tempo, 4, {"first_activity_seconds": 0}, steps)
    return tempo, bars


def bar_changes(meters: list[int]) -> list[Record]:
    return [
        {"measure": i + 1, "beats": meter}
        for i, meter in enumerate(meters)
        if i == 0 or meter != meters[i - 1]
    ]


def downbeat_metrics(
    reference: list[float], meters: list[int], estimate: list[Record], tolerance: float
) -> Record:
    # Sorted, one-to-one matching at inclusive tolerance.
    i = j = hits = correct = 0
    while i < len(reference) and j < len(estimate):
        delta = estimate[j]["start"] - reference[i]
        if abs(delta) <= tolerance:
            hits += 1
            correct += estimate[j].get("beats_per_bar", 4) == meters[i]
            i += 1
            j += 1
        elif delta < 0:
            j += 1
        else:
            i += 1
    return {
        "precision": hits / len(estimate),
        "recall": hits / len(reference),
        "f1": 2 * hits / (len(reference) + len(estimate)),
        "correct_meter_recall": correct / len(reference),
        "reference_bars": len(reference),
        "predicted_bars": len(estimate),
    }


def engraved_meter(tempo: float, bars: list[Record], expected: list[int]) -> bool:
    source: Record = {
        "title": "Meter transfer",
        "tempo": tempo,
        "steps_per_beat": 2,
        "timeline": bars,
    }
    player = {"id": "Guitar", "instrument": "guitar"}
    tracks: Tracks = [(player, [[[] for _ in range(2 * n)] for n in expected])]
    doc = ET.fromstring(score_xml(source["title"], tempo, tracks, [], source))
    measures = doc.findall("part/measure")
    actual = 0
    for measure, meter in zip(measures, expected):
        actual = int(measure.findtext("attributes/time/beats", str(actual)))
        duration = sum(int(n.findtext("duration", "0")) for n in measure.findall("note"))
        if actual != meter or duration != meter * 9600:
            return False
    return len(measures) == len(expected)


def harmonix_case(path: Path, tolerance: float) -> Record:
    groups = quarter_bars(path)
    offset = groups[0][0]
    beats = [t - offset for g in groups[:-1] for t in g]
    starts = [g[0] - offset for g in groups[:-1]]
    meters = [len(g) for g in groups[:-1]]
    end = groups[-1][0] - offset
    _, baseline = clocked_bars(beats, end, 2, None)
    tempo, candidate = clocked_bars(beats, end, 2, {"changes": bar_changes(meters)})
    clock = ScoreClock.from_source(
        {"tempo": tempo, "steps_per_beat": 2, "timeline": candidate}, len(candidate)
    )
    # Full annotated beats should all be represented, including the last complete bar.
    exact = (
        len(candidate) == len(starts)
        and all(abs(b["start"] - t) < 1 / RATE for b, t in zip(candidate, starts))
        and [t for b in candidate for t in b["beats"]] == beats
        and all(b.get("beat_clock") == "declared" for b in candidate)
        and [clock.meter(i) for i in range(len(candidate))] == meters
        and [len(c) for c in clock.cell_lengths] == [n * 2 for n in meters]
    )
    return {
        "case": path.stem,
        "meter_changes": len(bar_changes(meters)) - 1,
        "meters": sorted(set(meters)),
        "baseline": downbeat_metrics(starts, meters, baseline, tolerance),
        "candidate": downbeat_metrics(starts, meters, candidate, tolerance),
        "exact_transfer": exact,
        "musicxml": engraved_meter(tempo, candidate, meters) if exact else False,
    }


def quantized_notes(reference: list[Record], bars: list[Record]) -> list[Record]:
    starts = [t for bar in bars for t in bar["cell_starts"]]
    end = bars[-1]["end"]
    spans = [NoteSpan(round(n["pitch"]), n["start"], n["end"], 1.0) for n in reference]
    grid = NearestNoteGrid(starts, end, spans)
    active: dict[int, float] = {}
    result = []
    for t in [*starts, end]:
        cell = grid.cells.get(t)
        for pitch, start in list(active.items()):
            if cell is None or pitch not in cell.scores or pitch in cell.attacks:
                result.append({"pitch": pitch, "start": start, "end": t})
                del active[pitch]
        if cell:
            for pitch in cell.scores:
                active.setdefault(pitch, t)
    return result


def guitarset_case(path: Path, steps: int, ratio: float) -> Record:
    doc = json.loads(path.read_text())
    end = float(doc["file_metadata"]["duration"])
    data = next(a["data"] for a in doc["annotations"] if a["namespace"] == "beat_position")
    beats = [float(b["time"]) for b in data if b["time"] < end]
    reference = [
        {"pitch": n["value"], "start": n["time"], "end": min(end, n["time"] + n["duration"])}
        for a in doc["annotations"]
        if a["namespace"] == "note_midi"
        for n in a["data"]
        if 0 <= n["time"] < end and n["duration"] > 0
    ]
    _, straight = clocked_bars(beats, end, steps, {})
    _, swung = clocked_bars(beats, end, steps, {"swing": ratio})
    results = {}
    for arm, bars in (("baseline", straight), ("candidate", swung)):
        notes = quantized_notes(reference, bars)
        boundaries = np.array([t for b in bars for t in b["cell_starts"]])
        distances = [float(np.min(abs(boundaries - n["start"]))) for n in reference]
        results[arm] = {
            **score(reference, notes),
            "nearest_onset_mae_ms": 1000 * statistics.mean(distances),
        }
    return {"case": path.stem, "steps": steps, **results}


def summarize(items: list[Record], fields: dict[str, tuple[str, ...]]) -> Record:
    summary = {}
    for name, keys in fields.items():
        base = []
        candidate = []
        for row in items:
            a, b = row["baseline"], row["candidate"]
            for key in keys:
                a, b = a[key], b[key]
            base.append(a)
            candidate.append(b)
        delta = [b - a for a, b in zip(base, candidate)]
        summary[name] = {
            "baseline": statistics.mean(base),
            "candidate": statistics.mean(candidate),
            "baseline_sd": statistics.pstdev(base),
            "candidate_sd": statistics.pstdev(candidate),
            "delta_mean": statistics.mean(delta),
            "delta_sd": statistics.pstdev(delta),
            "delta_min": min(delta),
            "delta_max": max(delta),
        }
    return summary


def evaluate(manifest: Record) -> Record:
    verify(manifest["metadata"])
    rhythm = [
        harmonix_case(verify(row), manifest["downbeat_tolerance_seconds"])
        for row in manifest["harmonix"]
    ]
    guitar = [
        guitarset_case(verify(row), steps, manifest["swing"])
        for row in manifest["guitarset"]
        for steps in manifest["grid_steps"]
    ]
    return {
        "harmonix": rhythm,
        "harmonix_summary": summarize(
            rhythm, {k: (k,) for k in ("f1", "precision", "recall", "correct_meter_recall")}
        ),
        "guitarset": guitar,
        "guitarset_summary": {
            str(steps): summarize(
                [row for row in guitar if row["steps"] == steps],
                {
                    "onset_f1": ("onset", "f1"),
                    "offset_f1": ("offset", "f1"),
                    "nearest_onset_mae_ms": ("nearest_onset_mae_ms",),
                },
            )
            for steps in manifest["grid_steps"]
        },
        "transfer_pass": all(row["exact_transfer"] and row["musicxml"] for row in rhythm),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    frozen = sub.add_parser("freeze")
    frozen.add_argument("harmonix", type=Path, help="Harmonix dataset directory")
    frozen.add_argument("guitarset", type=Path, help="GuitarSet annotation directory")
    frozen.add_argument("manifest", type=Path)
    run = sub.add_parser("evaluate")
    run.add_argument("manifest", type=Path)
    run.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        result = freeze(args.harmonix, args.guitarset)
        with args.manifest.open("x") as stream:
            json.dump(result, stream, indent=2)
    else:
        result = evaluate(json.loads(args.manifest.read_text()))
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
        if not result["transfer_pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
