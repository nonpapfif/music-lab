"""Replay Studio's audio analyzer and band-live on the same frozen separation output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.analyzer import AudioAnalyzer
from acoustic.file_identity import file_sha256
from acoustic.note_model import NoteSpan
from acoustic.source_midi import SourceMidiWriter
from arrangement.allocation import arrange
from research.arrangement_cover.evaluate import physical_attacks, playability_violations
from research.arrangement_cover.evaluate_audio import family_of
from research.nonband_audio.evaluate import counts, f1, pooled

Record = dict[str, Any]
CORE = {"guitar", "keys"}


def source_notes(source: Record) -> list[Record]:
    result: list[Record] = []
    for track in source["tracks"]:
        family = {"piano": "keys"}.get(track["name"], track["name"])
        spans = [NoteSpan(**n) for n in track["model_notes"]]
        if track["transcription_backend"] == "dsp":
            spans = SourceMidiWriter.quantized_spans(track["events"])
        result.extend(
            {"start": n.start, "end": n.end, "pitch": n.pitch, "family": family} for n in spans
        )
    return result


def arrangement_notes(source: Record, profile: Record, rows: list[Record]) -> list[Record]:
    attacks = physical_attacks(source, profile, rows)
    starts = [0]
    for bar in source["timeline"]:
        starts.append(starts[-1] + len(bar["cell_starts"]))
    est = []
    assigned: set[tuple[str, int, int]] = set()
    # Core claims take precedence if a staff attack is shared.
    for row in sorted(rows, key=lambda r: family_of(r) not in CORE):
        if row["status"] != "assigned":
            continue
        for i, (cell, held) in enumerate(zip(row["cells"], row["continuations"])):
            for pitch in set(cell) - set(held):
                key = row["player"], starts[row["bar"] - 1] + i, pitch
                if key not in attacks or key in assigned:
                    continue
                assigned.add(key)
                est.append(
                    {
                        "family": family_of(row),
                        "pitch": pitch,
                        "start": source["timeline"][row["bar"] - 1]["cell_starts"][i],
                    }
                )
    return est


DEFAULT_ROUTE = {"guitar": "sw-guitar", "piano": "sw-piano", "other": "sw-other"}


def run(row: Record, output: Path, profile: Record, *, route: dict[str, str]) -> None:
    source_path = output / "source.json"
    stems = {}
    for name, key in route.items():
        path = Path(row["separation"][key])
        if file_sha256(path) != row["separation_sha256"][key]:
            raise ValueError(f"Stem changed: {path}")
        stems[name] = path
    mix = Path(row["mixture"])
    if file_sha256(mix) != row["mixture_sha256"]:
        raise ValueError(f"Mixture changed: {mix}")
    if source_path.exists():
        source = json.loads(source_path.read_text())
        recorded_stems = {t["name"]: t["sha256"] for t in source["tracks"]}
        if source["mix_sha256"] != row["mixture_sha256"] or recorded_stems != {
            name: row["separation_sha256"][key] for name, key in route.items()
        }:
            raise ValueError(f"Existing source uses a different input: {source_path}")
        if (output / "decisions.json").exists() and (output / "violations.json").exists():
            return
    else:
        source = AudioAnalyzer().analyze(
            mix,
            output,
            stems=stems,
            backend="auto",
            bpm=row["bpm"],
            first_downbeat=row["downbeat"],
            steps_per_beat=4,
            tsumugi_synth=False,
        )
    decisions = arrange(source, profile)
    (output / "decisions.json").write_text(json.dumps(decisions, indent=2))
    (output / "violations.json").write_text(
        json.dumps(playability_violations(source, profile, decisions))
    )
    print(row["track"], flush=True)


def group(notes: list[Record], name: str) -> list[Record]:
    if name == "core":
        return [n for n in notes if n["family"] in CORE]
    return pooled(notes, name)


def score(row: Record, output: Path, profile: Record) -> Record:
    source = json.loads((output / "source.json").read_text())
    decisions = json.loads((output / "decisions.json").read_text())
    raw = source_notes(source)
    actual = arrangement_notes(source, profile, decisions)
    result: Record = {}
    ref = row["reference"]
    for stage, notes in (("transcription", raw), ("arrangement", actual)):
        result[stage] = {}
        for name in ("nonband", "core", "strings", "brass", "woodwind", "organ", "pad", "choir"):
            r, e = group(ref, name), group(notes, name)
            result[stage][name] = counts(r, e, by_family=name == "core")
        result[stage]["nonband_class"] = counts(
            group(ref, "nonband"), group(notes, "nonband"), pitch_class=True
        )
        # Family and pitch & onset all have to match one-to-one. Unknown residual is not correct.
        result[stage]["family"] = counts(
            group(ref, "nonband"), group(notes, "nonband"), by_family=True
        )
    result["violations"] = json.loads((output / "violations.json").read_text())
    return result


def summary(records: list[Record]) -> Record:
    result: Record = {}
    for key in ("transcription", "arrangement"):
        result[key] = {}
        for name in records[0][key]:
            rows = [tuple(r[key][name]) for r in records]
            r, e, m = (sum(v[i] for v in rows) for i in range(3))
            result[key][name] = {
                "reference": r,
                "estimated": e,
                "matched": m,
                "precision": m / e if e else 0,
                "recall": m / r if r else 0,
                "micro_f1": f1((r, e, m)),
                "macro_f1": float(np.mean([f1(v) for v in rows])),
                "sd": float(np.std([f1(v) for v in rows])),
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--score", action="store_true")
    parser.add_argument(
        "--route", type=Path, help="JSON mapping of stem label to frozen output key"
    )
    args = parser.parse_args()
    profile = json.loads(Path("profiles/band-live.json").read_text())
    rows = [r for r in json.loads(args.manifest.read_text())["tracks"] if r["split"] == args.split]
    records = []
    route = json.loads(args.route.read_text()) if args.route else DEFAULT_ROUTE
    for row in rows:
        folder = args.output / row["track"]
        run(row, folder, profile, route=route)
        if args.score:
            records.append(dict(track=row["track"], **score(row, folder, profile)))
    if args.score:
        (args.output / f"{args.split}-scores.json").write_text(json.dumps(records, indent=2))
        print(json.dumps(summary(records), indent=2))
        (args.output / f"{args.split}-summary.json").write_text(
            json.dumps(summary(records), indent=2)
        )


if __name__ == "__main__":
    main()
