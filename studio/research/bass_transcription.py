"""Sounding-register bass transcription benchmark (verified Slakh bass and IDMT human bass).

Run from Studio. `infer basic` captures the production Basic Pitch activations; `infer tsumugi`
runs the product Tsumugi bass worker. `score` selects one candidate on the tune split only and
reports paired test differences against the master Basic Pitch bass default.
"""

import argparse
import json
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from research.bass_tab import SPLIT, bootstrap, digest

Record = dict[str, Any]
MASTER = "basic/frame=0.29,onset=0.52,min=7"


def idmt_items(root: Path) -> list[Record]:
    """Every annotated note is a sounding-pitch label, including natural harmonics."""
    import xml.etree.ElementTree as ET

    items: list[Record] = []
    for split, tracks in SPLIT.items():
        for track in tracks:
            audio = root / "audio" / f"{track}.wav"
            label = root / "annotation" / f"{track}.xml"
            reference: list[Record] = [
                {
                    "pitch": int(e.findtext("pitch") or ""),
                    "start": float(e.findtext("onsetSec") or ""),
                    "end": float(e.findtext("offsetSec") or ""),
                }
                for e in ET.parse(label).getroot().iter("event")
            ]
            items.append(
                {
                    "id": f"idmt-{track}",
                    "cohort": "idmt",
                    "split": split,
                    "source": str(audio),
                    "source_sha256": digest(audio),
                    "label_sha256": digest(label),
                    "reference": sorted(reference, key=lambda n: n["start"]),
                }
            )
    return items


def load_items(manifest: Path, idmt: Path) -> list[Record]:
    items = json.loads(manifest.read_text())
    for item in items:
        if digest(Path(item["source"])) != item["source_sha256"]:
            raise ValueError(f"Input identity changed: {item['id']}")
    return items + idmt_items(idmt)


def infer_basic(item: Record, folder: Path) -> None:
    from acoustic.note_model import BasicPitch
    from research.transcription_gt import basic

    target = folder / "activations.npz"
    if target.exists():
        return
    activity, attacks, samples, _ = basic.activations(BasicPitch(), Path(item["source"]))
    np.savez_compressed(target, activity=activity, attacks=attacks, samples=samples)


def infer_tsumugi(item: Record, folder: Path) -> None:
    from acoustic.features import RATE
    from acoustic.media import decode
    from acoustic.tsumugi import transcribe_bass

    target = folder / "tsumugi.json"
    if target.exists():
        return
    source = Path(item["source"])
    duration = len(decode(source)) / RATE
    notes = transcribe_bass(source, folder / "tsumugi-worker.json", duration)
    target.write_text(json.dumps([asdict(n) for n in notes]))


def collapse_octaves(notes: list[Record]) -> list[Record]:
    """Keep the strongest of notes that start together an octave multiple apart."""
    notes = sorted(notes, key=lambda n: n["start"])
    used: set[int] = set()
    result = []
    for a, note in enumerate(notes):
        if a in used:
            continue
        group = [a]
        for b in range(a + 1, len(notes)):
            if notes[b]["start"] - note["start"] > 0.05:
                break
            if b not in used and (notes[b]["pitch"] - note["pitch"]) % 12 == 0:
                group.append(b)
        used.update(group)
        result.append(max((notes[i] for i in group), key=lambda n: (n["score"], -n["pitch"])))
    return result


def candidates(item: Record, folder: Path) -> dict[str, list[Record]]:
    from acoustic.features import RATE
    from research.transcription_gt import basic

    result = {}
    with np.load(folder / "activations.npz") as arrays:
        activity, attacks = arrays["activity"], arrays["attacks"]
        samples = int(arrays["samples"])
    duration = item.get("duration", samples / RATE)
    for settings in basic.grid():
        notes = [asdict(n) for n in basic.decode_frames(activity, attacks, samples, settings)]
        result[f"basic/{settings.name}"] = notes
        result[f"basic-collapse/{settings.name}"] = collapse_octaves(notes)
    tsumugi = folder / "tsumugi.json"
    if tsumugi.exists():
        result["tsumugi"] = json.loads(tsumugi.read_text())
    return {
        name: [
            {**n, "end": min(n["end"], duration)}
            for n in notes
            if 0 <= n["start"] < min(n["end"], duration)
        ]
        for name, notes in result.items()
    }


def summary(rows: list[Record]) -> Record:
    onset = [r["onset"]["f1"] for r in rows]
    offset = [r["offset"]["f1"] for r in rows]
    return {
        "items": len(rows),
        "onset_f1_mean": statistics.mean(onset),
        "onset_f1_sd": statistics.stdev(onset) if len(onset) > 1 else 0.0,
        "offset_f1_mean": statistics.mean(offset),
        "offset_f1_sd": statistics.stdev(offset) if len(offset) > 1 else 0.0,
        "octave_errors": sum(r["octave_errors"] for r in rows),
        "extras": sum(r["extras_after_pitch_errors"] for r in rows),
        "misses": sum(r["misses_after_pitch_errors"] for r in rows),
    }


def paired(rows: dict[str, Record], items: list[str], base: str, final: str) -> Record:
    out: Record = {}
    for field in ("onset", "offset"):
        delta = [rows[i][final][field]["f1"] - rows[i][base][field]["f1"] for i in items]
        out[field] = {
            "n": len(delta),
            "delta": statistics.mean(delta),
            "ci95": bootstrap(delta),
            "better_equal_worse": [
                sum(d > 0 for d in delta),
                sum(d == 0 for d in delta),
                sum(d < 0 for d in delta),
            ],
        }
    return out


def score(items: list[Record], runs: Path) -> Record:
    from research.transcription_gt import metrics

    rows: dict[str, Record] = {}
    for item in items:
        folder = runs / item["id"]
        rows[item["id"]] = {
            name: metrics.score(item["reference"], notes)
            for name, notes in candidates(item, folder).items()
        }
    names = sorted(set.intersection(*(set(r) for r in rows.values())))
    tune = [i["id"] for i in items if i["split"] == "tune"]
    tuning = {n: summary([rows[i][n] for i in tune]) for n in names}
    # Tune only: onset F1, then onset+offset F1, then the master default.
    selected = max(
        names,
        key=lambda n: (
            tuning[n]["onset_f1_mean"],
            tuning[n]["offset_f1_mean"],
            n == MASTER,
        ),
    )
    report: Record = {"selected": selected, "tuning": tuning, "test": {}}
    cohorts = sorted({i["cohort"] for i in items if i["split"] == "test"})
    for cohort in cohorts:
        ids = [i["id"] for i in items if i["split"] == "test" and i["cohort"] == cohort]
        report["test"][cohort] = {
            "summary": {
                n: summary([rows[i][n] for i in ids])
                for n in dict.fromkeys([MASTER, selected, "tsumugi"])
                if n in names
            },
            "paired_selected": paired(rows, ids, MASTER, selected),
            **(
                {"paired_tsumugi": paired(rows, ids, MASTER, "tsumugi")}
                if "tsumugi" in names
                else {}
            ),
        }
    report["per_item"] = {
        i: {
            n: {"onset_f1": r[n]["onset"]["f1"], "offset_f1": r[n]["offset"]["f1"]}
            for n in dict.fromkeys([MASTER, selected, "tsumugi"])
            if n in r
        }
        for i, r in rows.items()
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("infer", "score"))
    parser.add_argument("model", nargs="?", choices=("basic", "tsumugi"))
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--idmt", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cohort", action="append", help="infer only these cohorts, in order")
    args = parser.parse_args()
    items = load_items(args.manifest, args.idmt)
    if args.command == "infer":
        if args.model is None:
            parser.error("infer needs a model")
        if args.cohort:
            items = [i for c in args.cohort for i in items if i["cohort"] == c]
        for item in items:
            folder = args.runs / item["id"]
            folder.mkdir(parents=True, exist_ok=True)
            (infer_basic if args.model == "basic" else infer_tsumugi)(item, folder)
            print(args.model, item["id"], flush=True)
        return
    if args.output is None:
        parser.error("score needs --output")
    report = score(items, args.runs)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected": report["selected"], "test": report["test"]}, indent=2))


if __name__ == "__main__":
    main()
