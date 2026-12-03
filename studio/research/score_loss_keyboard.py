"""Trace note intervals through isolated keyboard/synth source evidence and arrangement.

Run from studio with --manifest, --source-root, --output and --split.
Use the same analyzed source documents for baseline and candidate.
"""

import argparse
import json
from collections import Counter, defaultdict
from itertools import accumulate
from pathlib import Path

from acoustic.note_grid import NearestNoteGrid
from acoustic.note_model import NoteSpan
from acoustic.source_midi import SourceMidiWriter
from arrangement import allocation
from arrangement.domain import Performer, Record, performing_parts
from arrangement.percussion_parts import performed_bars
from arrangement.score.clock import ScoreClock
from arrangement.score.performance import sounding_events
from research.score_loss import replay
from research.score_loss_ground_truth import fidelity, file_hash


def row_spans(rows: list[Record], source: Record, *, assigned: bool = False) -> list[NoteSpan]:
    """Recreate intervals from sounding cells and continuation flags without reallocation."""
    lanes: dict[tuple[str, ...], list[Record]] = defaultdict(list)
    for row in rows:
        if assigned and row["status"] != "assigned":
            continue
        key = (
            (row["player"], row["source_instrument"], row["instrument"], str(row["_setup_index"]))
            if assigned
            else (row["instrument"],)
        )
        lanes[key].append(row)
    spans = []
    for lane in lanes.values():
        events = []
        for row in sorted(lane, key=lambda r: r["bar"]):
            bar = source["timeline"][row["bar"] - 1]
            starts = bar["cell_starts"]
            for a, b, cell, holds in zip(
                starts, [*starts[1:], bar["end"]], row["cells"] or [], row["continuations"]
            ):
                events.append(
                    {"start": a, "end": b, "pitches": cell, "continued": holds, "confidence": 1}
                )
        spans.extend(SourceMidiWriter.quantized_spans(events))
    return spans


def stage(notes: list[NoteSpan], ref: list[NoteSpan], raw: list[NoteSpan]) -> Record:
    return {
        "notes": len(notes),
        "attacks": len({round(n.start, 4) for n in notes}),
        "note_seconds": sum(n.end - n.start for n in notes),
        "ground_truth": fidelity(ref, notes),
        "raw_retention": fidelity(raw, notes),
    }


def measure(source: Record, profile: Record, ref: list[NoteSpan]) -> Record:
    """Measure each stage for a single isolated pitched stem."""
    track = source["tracks"][0]
    raw = [NoteSpan(**n) for n in track["model_notes"]]
    starts = [t for bar in source["timeline"] for t in bar["cell_starts"]]
    end = source["timeline"][-1]["end"]
    grid = NearestNoteGrid(starts, end, raw)
    grid_spans = SourceMidiWriter.quantized_spans(
        [
            {
                "start": start,
                "end": stop,
                "pitches": list(cell.scores),
                "continued": list(cell.scores.keys() - cell.attacks),
                "confidence": 1,
            }
            for (start, cell), stop in zip(grid.cells.items(), [*starts[1:], end])
        ]
    )
    final_setups: dict[tuple[str, int], int] = {}
    pre_hold, held, final = replay(source, profile, final_setups=final_setups)
    selected = [row for row in pre_hold if row["status"] == "assigned"]
    assigned_ids = {r["phrase"] for r in selected}
    phrases = {r["id"]: r for r in source["phrases"]}
    players = {p["id"]: Performer.from_record(p) for p in performing_parts(profile)}
    mapped = []
    folded = 0
    for row in selected:
        setup = players[row["player"]].setups[row["_setup_index"]]
        phrase = phrases[row["phrase"]]
        cells, holds = [], []
        for cell, held_pitches in zip(phrase["cells"], phrase["continuations"]):
            origins: dict[int, set[int]] = {}
            for pitch in cell:
                candidates = [n for n in range(setup.low, setup.high + 1) if n % 12 == pitch % 12]
                if not candidates:
                    continue
                target = min(candidates, key=lambda n: abs(n - pitch))
                folded += int(target != pitch and pitch not in held_pitches)
                origins.setdefault(target, set()).add(pitch)
            cells.append(list(origins))
            holds.append([n for n, group in origins.items() if group <= set(held_pitches)])
        mapped.append({**row, "cells": cells, "continuations": holds})
    rows = performed_bars(final)
    count = len(source["timeline"])
    clock = ScoreClock.from_source(source, count)
    bounds = list(accumulate((d for bar in clock.cell_lengths for d in bar), initial=0.0))
    sounding = []
    for player, bars in allocation.parts(source, profile, final):
        for note in sounding_events(player, bars, final, clock):
            sounding.append(NoteSpan(note.pitch, bounds[note.start], bounds[note.stop], 1))
    for row in rows.values():
        if row["instrument"] not in {"keys", "synth"}:
            continue
        setup = players[row["player"]].setups[final_setups[row["player"], row["bar"]]]
        limit = 9 if setup.level < 3 else 12
        for cell, shape in zip(row["cells"], row["technique"]):
            assert len(cell) <= setup.polyphony
            assert all(setup.low <= p <= setup.high for p in cell)
            assert sorted(n for hand in shape["hands"] for n in hand) == sorted(cell)
            assert all(len(h) <= 5 and (not h or max(h) - min(h) <= limit) for h in shape["hands"])
    traces = {
        "raw": raw,
        "nearest_grid": grid_spans,
        "track_events": SourceMidiWriter.quantized_spans(track["events"]),
        "ranked_phrases": row_spans(list(phrases.values()), source),
        "allocated_phrases": row_spans([phrases[i] for i in assigned_ids], source),
        "range_only": row_spans(mapped, source, assigned=True),
        "realized": row_spans(selected, source, assigned=True),
        "maintained_holds": row_spans(held, source, assigned=True),
        "sounding": sounding,
    }
    return {
        "grid_collisions": len(grid.collisions),
        "folded_source_attacks": folded,
        "allocation": dict(Counter(r["status"] for r in pre_hold)),
        "instruments": dict(Counter(r["instrument"] for r in final if r["status"] == "assigned")),
        "changes": dict(Counter(c for r in final for c in r["changes"])),
        "stages": {name: stage(notes, ref, raw) for name, notes in traces.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("tune", "test"), required=True)
    args = parser.parse_args()
    items = [i for i in json.loads(args.manifest.read_text()) if i["split"] == args.split]
    args.output.mkdir(parents=True, exist_ok=True)
    for i, item in enumerate(items, 1):
        if (
            file_hash(Path(item["source"])) != item["source_sha256"]
            or file_hash(Path(item["label"])) != item["label_sha256"]
        ):
            raise ValueError(f"Input checksum mismatch: {item['id']}")
        source = json.loads((args.source_root / item["id"] / "analysis/source.json").read_text())
        if source["mix_sha256"] != item["source_sha256"]:
            raise ValueError("Source audio identity mismatch")
        ref = [NoteSpan(n["pitch"], n["start"], n["end"], 1) for n in item["reference"]]
        profiles = {}
        for name in ("band-live", "six-piece"):
            profile = json.loads((Path("profiles") / f"{name}.json").read_text())
            profiles[name] = measure(source, profile, ref)
        result = {"id": item["id"], "program": item["program"], "profiles": profiles}
        (args.output / f"{item['id']}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"{i}/{len(items)} {item['id']}", flush=True)


if __name__ == "__main__":
    main()
