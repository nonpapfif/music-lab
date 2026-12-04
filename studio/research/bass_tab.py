"""Human bass string/fret benchmark on IDMT-SMT-BASS-SINGLE-TRACKS.

Run from Studio. `oracle` scores annotated notes directly; `studio` analyzes each recording
through the normal Studio path, arranges it with a profile, and scores the bass TAB both from
the audio transcription and with annotated pitches placed on the same Studio grid.
"""

import argparse
import hashlib
import itertools
import json
import statistics
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from arrangement.allocation import arrange
from arrangement.bass_fingering import TUNING, Cell, Weights, optimize
from arrangement.percussion_parts import performed_bars
from arrangement.playability import fret_assignment
from arrangement.score.clock import ScoreClock

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[1]
SPLIT: dict[str, tuple[str, ...]] = {
    "tune": ("005", "007", "008", "011", "015", "017"),
    "test": ("001", "002", "003", "004", "006", "009", "010", "012", "013", "014", "016"),
}
GRID: dict[str, tuple[float, ...]] = {
    "fret": (0.0, 0.05, 0.1, 0.2),
    "open": (0.0, 0.3, 1.0, -0.3),
    "motion": (0.2, 0.5, 1.0, 2.0),
    "string_motion": (0.0, 0.1, 0.3),
    "window": (0, 1, 2, 3),
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(root: Path, track: str) -> Record:
    """Read one IDMT annotation; strings become 1 = G ... 4 = low E as in Studio TAB."""
    label = root / "annotation" / f"{track}.xml"
    audio = root / "audio" / f"{track}.wav"
    tree = ET.parse(label).getroot()
    if tree.findtext("globalParameter/instrumentTuning") != ",".join(map(str, TUNING)):
        raise ValueError(f"{track}: not a four-string standard-tuned bass")
    notes = []
    excluded = 0
    for event in tree.iter("event"):
        pitch = int(event.findtext("pitch") or "")
        idmt_string = int(event.findtext("stringNumber") or "")
        fret = int(event.findtext("fretNumber") or "")
        # Natural harmonics are labelled with the touched fret, not the sounding pitch.
        if pitch != TUNING[idmt_string - 1] + fret:
            excluded += 1
            continue
        notes.append(
            {
                "pitch": pitch,
                "start": float(event.findtext("onsetSec") or ""),
                "end": float(event.findtext("offsetSec") or ""),
                "string": len(TUNING) + 1 - idmt_string,
                "fret": fret,
            }
        )
    notes.sort(key=lambda n: (n["start"], n["pitch"]))
    return {
        "id": track,
        "source": str(audio),
        "label": str(label),
        "source_sha256": digest(audio),
        "label_sha256": digest(label),
        "reference": notes,
        "excluded_harmonics": excluded,
    }


def note_cells(notes: list[Record]) -> list[Cell]:
    """Monophonic annotated notes as Viterbi cells, chords grouped by shared onset."""
    cells: list[Cell] = []
    end = 0.0
    for group in groups(notes):
        pitches = tuple(sorted(n["pitch"] for n in group))
        baseline = tuple((s, f) for s, f in fret_assignment(list(pitches), TUNING, 5) or [])
        cells.append(Cell(pitches, (), baseline, max(0.0, group[0]["start"] - end)))
        end = max(n["end"] for n in group)
    return cells


def groups(notes: list[Record]) -> list[list[Record]]:
    result: list[list[Record]] = []
    for note in notes:
        if result and abs(note["start"] - result[-1][0]["start"]) < 0.01:
            result[-1].append(note)
        else:
            result.append([note])
    return result


def oracle_accuracy(item: Record, weights: Weights | None) -> float:
    notes = item["reference"]
    cells = note_cells(notes)
    path = [c.baseline for c in cells] if weights is None else optimize(cells, 5, 24, weights)
    exact = 0
    for group, cell, shape in zip(groups(notes), cells, path):
        placed = dict(zip(cell.notes, shape))
        exact += sum(placed.get(n["pitch"]) == (n["string"], n["fret"]) for n in group)
    return exact / len(notes)


def bootstrap(delta: list[float]) -> list[float]:
    rng = np.random.default_rng(20261204)
    values = np.asarray(delta)
    sample = rng.choice(values, (4000, len(values))).mean(axis=1)
    return [float(x) for x in np.percentile(sample, [2.5, 97.5])]


def paired(base: list[float], final: list[float]) -> Record:
    delta = [b - a for a, b in zip(base, final)]
    return {
        "n": len(delta),
        "base_mean": statistics.mean(base),
        "final_mean": statistics.mean(final),
        "delta": statistics.mean(delta),
        "ci95": bootstrap(delta),
        "better_equal_worse": [
            sum(d > 0 for d in delta),
            sum(d == 0 for d in delta),
            sum(d < 0 for d in delta),
        ],
    }


def tune(items: list[Record]) -> Record:
    rows: list[Record] = []
    for fret, open_, motion, string_motion, window in itertools.product(*GRID.values()):
        weights = Weights(fret, open_, motion, string_motion, int(window))
        score = statistics.mean(oracle_accuracy(i, weights) for i in items)
        rows.append({"weights": asdict(weights), "accuracy": score})
    rows.sort(key=lambda r: -float(r["accuracy"]))
    return {"master": statistics.mean(oracle_accuracy(i, None) for i in items), "grid": rows}


def bass_notes(source: Record, rows: list[Record]) -> tuple[list[Record], Record]:
    """Realized bass attacks with string/fret, and simple physical checks."""
    clock = ScoreClock.from_source(source, len(source["timeline"]))
    attacks: list[Record] = []
    positions: list[int] = []
    collisions = held_violations = 0
    open_notes: dict[int, Record] = {}
    last_bar = 0
    for (_, bar), row in sorted(performed_bars(rows).items()):
        if row["instrument"] != "bass":
            continue
        if bar != last_bar + 1:
            open_notes = {}
        last_bar = bar
        start = source["timeline"][bar - 1]["start"]
        for step, duration in enumerate(clock.cell_lengths[bar - 1]):
            notes, held = row["cells"][step], row["continuations"][step]
            shape = [tuple(p) for p in row["technique"][step]["string_fret"]]
            collisions += len({s for s, _ in shape}) != len(shape)
            fretted = [f for _, f in shape if f]
            if fretted:
                positions.append(min(fretted))
            current = {}
            for pitch, (string, fret) in zip(notes, shape):
                prior = open_notes.get(pitch)
                if pitch in held and prior:
                    held_violations += (string, fret) != (prior["string"], prior["fret"])
                    prior["end"] = start + duration
                    current[pitch] = prior
                    continue
                note = {
                    "pitch": pitch,
                    "string": string,
                    "fret": fret,
                    "start": start,
                    "end": start + duration,
                }
                attacks.append(note)
                current[pitch] = note
            open_notes = current
            start += duration
    shifts = [abs(a - b) for a, b in itertools.pairwise(positions)]
    return attacks, {
        "collisions": collisions,
        "held_violations": held_violations,
        "mean_position_shift": float(np.mean(shifts)) if shifts else None,
        "shifts_over_four": sum(s > 4 for s in shifts),
    }


def studio_scores(source: Record, reference: list[Record], profile: Record) -> Record:
    from research.tab_strings import metrics

    with patch("arrangement.allocation.assign_bass_positions"):
        master_rows = arrange(source, profile)
    final_rows = arrange(source, profile)
    result = {}
    for name, rows in (("master", master_rows), ("final", final_rows)):
        notes, physical = bass_notes(source, rows)
        result[name] = {**metrics(reference, notes), "physical": physical}
    strip = (
        [{k: v for k, v in r.items() if k != "technique"} for r in master_rows],
        [{k: v for k, v in r.items() if k != "technique"} for r in final_rows],
    )
    if strip[0] != strip[1]:
        raise AssertionError("Bass position refinement changed the allocation")
    return result


def studio(
    item: Record, work: Path, profile_name: str, steps: int, tsumugi_bass: bool = False
) -> Record:
    from acoustic.analyzer import AudioAnalyzer
    from research.tab_strings import ground_truth_source

    dest = work / "sources" / item["id"]
    cached = dest / "source.json"
    if cached.exists():
        source = json.loads(cached.read_text())
    else:
        source_path = Path(item["source"])
        source = AudioAnalyzer().analyze(
            source_path,
            dest,
            steps_per_beat=steps,
            stems={"bass": source_path},
            tsumugi_bass=tsumugi_bass,
        )
        cached.write_text(json.dumps(source))
    profile = json.loads((ROOT / "profiles" / f"{profile_name}.json").read_text())
    return {
        "id": item["id"],
        "audio": studio_scores(source, item["reference"], profile),
        "annotated": studio_scores(
            ground_truth_source(source, item["reference"]), item["reference"], profile
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("tune", "oracle", "studio"))
    parser.add_argument("--idmt", required=True, type=Path, help="extracted IDMT folder")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=tuple(SPLIT), default="test")
    parser.add_argument("--profile", default="band-live")
    parser.add_argument("--steps", type=int, choices=(2, 4), default=4)
    parser.add_argument("--tsumugi-bass", action="store_true", help="opt-in Tsumugi bass notes")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    items = [load(args.idmt, track) for track in SPLIT[args.split]]
    identity = [
        {k: i[k] for k in ("id", "source_sha256", "label_sha256", "excluded_harmonics")}
        for i in items
    ]
    if args.command == "tune":
        result: Record = {"split": args.split, "items": identity, **tune(items)}
    elif args.command == "oracle":
        base = [oracle_accuracy(i, None) for i in items]
        final = [oracle_accuracy(i, Weights()) for i in items]
        result = {
            "split": args.split,
            "weights": asdict(Weights()),
            "items": [{**x, "master": a, "final": b} for x, a, b in zip(identity, base, final)],
            "paired": paired(base, final),
        }
    else:
        rows = [studio(i, args.output, args.profile, args.steps, args.tsumugi_bass) for i in items]
        result = {
            "split": args.split,
            "profile": args.profile,
            "steps": args.steps,
            "tsumugi_bass": args.tsumugi_bass,
        }
        for mode in ("audio", "annotated"):
            for field in ("conditional_exact", "tab_f1", "pitch_f1"):
                good = [
                    r
                    for r in rows
                    if r[mode]["master"][field] is not None and r[mode]["final"][field] is not None
                ]
                result[f"{mode}/{field}"] = paired(
                    [r[mode]["master"][field] for r in good],
                    [r[mode]["final"][field] for r in good],
                )
        result["items"] = rows
    name = f"{args.command}-{args.split}" + (
        f"-{args.profile}-grid{args.steps}" if args.command == "studio" else ""
    )
    (args.output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("items", "grid")}, indent=2))


if __name__ == "__main__":
    main()
