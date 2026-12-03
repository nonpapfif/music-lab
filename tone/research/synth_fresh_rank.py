"""Rank newly rendered factory and edited takes with the frozen production candidate."""

import argparse
import json
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

import numpy as np

from minifreak_lab._file_hash import sha
from minifreak_lab.match_features import Audio, distance, measure, read_wav
from minifreak_lab.match_midi import read_midi
from minifreak_lab.match_render import write_raw_wav
from minifreak_lab.match_search_features import factory_ranking_score
from minifreak_lab.matcher import _align
from research.synth_rank_eval import mfcc

RATE = 48000


def load_items(root: Path) -> list[dict[str, Any]]:
    dataset = json.loads((root / "dataset.json").read_text())
    if sha(root / "performance.mid") != dataset["midi_sha256"]:
        raise ValueError("Rendered performance identity changed")
    items = []
    receipts = sorted(root.glob("*/item.json"))
    if len(receipts) != len(dataset["source_paths"]):
        raise ValueError("Fresh dataset rendering is incomplete")
    for path in receipts:
        item = json.loads(path.read_text())
        item["id"] = path.parent.name
        if (
            item["source"] != dataset["source_paths"][int(item["id"])]
            or item["split"] != dataset["split"][item["source"]]
        ):
            raise ValueError(f"Source or split identity changed: {path}")
        supplement = path.parent / "modulation.json"
        if supplement.exists():
            item["takes"]["modulation"] = json.loads(supplement.read_text())
        for kind, take in item["takes"].items():
            if "error" in take:
                continue
            if (
                sha(path.parent / f"{kind}.wav") != take["wav_sha256"]
                or sha(path.parent / f"{kind}.vstpreset") != take["preset_sha256"]
            ):
                raise ValueError(f"Render hash changed: {path.parent}/{kind}")
        if "factory" in item["takes"] and "error" not in item["takes"]["factory"]:
            items.append(item)
    return items


def stage_mixture(root: Path, split: str, accompaniment: Path, output: Path) -> None:
    """One source identity per human label, in fixed manifest order, two takes each."""
    output.mkdir(parents=True, exist_ok=False)
    files = sorted(accompaniment.glob("*.flac"))
    signals = [read_wav(path, RATE)[0] for path in files]
    bed = np.sum(np.stack(signals), axis=0)
    chosen: dict[str, dict[str, Any]] = {}
    for item in load_items(root):
        if item["split"] != split:
            continue
        usable = item["takes"]
        if "repeat" not in usable or "error" in usable["repeat"]:
            continue
        if not any(
            kind in usable and "error" not in usable[kind]
            for kind in ("single", "complex", "modulation")
        ):
            continue
        chosen.setdefault(item["label"], item)
    clips, rows = [], []
    offset = 0
    for label, item in sorted(chosen.items()):
        edited = next(
            kind
            for kind in ("modulation", "complex", "single")
            if kind in item["takes"] and "error" not in item["takes"][kind]
        )
        for kind in ("repeat", edited):
            take = item["takes"][kind]
            audio, rate = read_wav(root / item["id"] / f"{kind}.wav")
            if rate != RATE:
                raise ValueError("Unexpected fresh render sample rate")
            count = audio.shape[1]
            start = int(take["wav_sha256"][:8], 16) % (bed.shape[1] - count)
            backing = bed[:, start : start + count]
            gain = float(np.sqrt(np.mean(audio**2)) / max(np.sqrt(np.mean(backing**2)), 1e-9))
            mixed = audio + gain * backing
            headroom = min(1, 0.9 / float(np.max(np.abs(mixed))))
            clips.append(np.asarray(mixed * headroom, dtype=np.float32))
            clips.append(np.zeros((2, RATE), dtype=np.float32))
            rows.append(
                {
                    "id": item["id"],
                    "kind": kind,
                    "label": label,
                    "offset": offset,
                    "count": count,
                    "bed_offset": start,
                    "gain": headroom,
                }
            )
            offset += count + RATE
    if not clips:
        raise ValueError("No usable fresh mixed takes")
    path = output / "mix.wav"
    write_raw_wav(path, np.concatenate(clips, axis=1), RATE)
    (output / "mix.json").write_text(
        json.dumps(
            {
                "split": split,
                "source_root": str(root),
                "mix_sha256": sha(path),
                "accompaniment_sha256": {str(p): sha(p) for p in files},
                "segments": rows,
            },
            indent=2,
        )
    )
    print(len(rows), offset / RATE, flush=True)


def evaluate(root: Path, split: str, stage: str, mixture_root: Path | None) -> dict[str, Any]:
    items = load_items(root)
    phrase = read_midi(root / "performance.mid")
    candidates = {}
    candidate_mfcc = {}
    count = None
    for item in items:
        audio, rate = read_wav(root / item["id"] / "factory.wav")
        count = audio.shape[1] if count is None else count
        aligned = _align(audio, count)
        candidates[item["id"]] = measure(aligned, rate, phrase.note_spans)
        candidate_mfcc[item["id"]] = mfcc(aligned, rate)
    if count is None:
        raise ValueError("No usable fresh factory renders")
    by_id = {item["id"]: item for item in items}
    queries = []
    mixture: Audio | None = None
    if stage == "clean":
        queries = [
            {"id": item["id"], "kind": kind}
            for item in items
            if item["split"] == split
            for kind, take in item["takes"].items()
            if kind != "factory" and "error" not in take
        ]
    else:
        if mixture_root is None:
            raise ValueError("Mixed stages require --mixture")
        manifest = json.loads((mixture_root / "mix.json").read_text())
        if manifest["split"] != split or Path(manifest["source_root"]) != root:
            raise ValueError("Mixture belongs to a different dataset split")
        queries = manifest["segments"]
        path = mixture_root / "mix.wav" if stage == "mix" else mixture_root / "separated/synth.wav"
        mixture, _ = read_wav(path, RATE)
    records = []
    for query in queries:
        target, kind = query["id"], query["kind"]
        item = by_id[target]
        take = item["takes"][kind]
        clean = _align(read_wav(root / target / f"{kind}.wav")[0], count)
        reference_audio = (
            clean
            if mixture is None
            else _align(mixture[:, query["offset"] : query["offset"] + query["count"]], count)
        )
        reference = measure(reference_audio, RATE, phrase.note_spans)
        clean_features = measure(clean, RATE, phrase.note_spans)
        clean_mfcc = mfcc(clean, RATE)
        if reference.status != "ok":
            raise ValueError(f"Unusable query {target}/{kind}")
        baseline = {
            key: float(distance(reference, value)["score"]) for key, value in candidates.items()
        }
        improved = {
            key: factory_ranking_score(reference, value, baseline[key])
            for key, value in candidates.items()
        }
        for method, scores in (("baseline", baseline), ("shared", improved)):
            ranked = sorted(scores, key=lambda key: scores[key])
            selected = ranked[0]
            row = by_id[selected]
            settings = row["takes"]["factory"]["readback"]
            errors = [
                abs(take["readback"][key] - settings[key])
                for key in take["edits"]
                if key in take["readback"] and key in settings
            ]
            discrete = [
                abs(take["readback"][key] - settings[key]) > 0.0002
                for key in take["edits"]
                if key.endswith(("_Type", "_Enable"))
                and key in take["readback"]
                and key in settings
            ]
            measures = distance(clean_features, candidates[selected])
            records.append(
                {
                    "group": kind,
                    "method": method,
                    "target": target,
                    "target_name": item["name"],
                    "target_label": item["label"],
                    "selected_label": row["label"],
                    "selected_name": row["name"],
                    "rank": ranked.index(target) + 1,
                    "parameter_mae": fmean(errors) if errors else None,
                    "discrete_error": fmean(discrete) if discrete else None,
                    "selected_baseline_distance": baseline[selected],
                    "clean_spectral_distance": measures["components"]["spectrum"],
                    "clean_mfcc_l1": float(np.mean(np.abs(clean_mfcc - candidate_mfcc[selected]))),
                }
            )
        print(split, stage, target, kind, item["name"], flush=True)
    result: dict[str, Any] = {}
    for method in ("baseline", "shared"):
        rows = [r for r in records if r["method"] == method]
        if not rows:
            continue
        result[method] = {
            "n": len(rows),
            "top1": fmean(r["rank"] == 1 for r in rows),
            "top5": fmean(r["rank"] <= 5 for r in rows),
            "mean_rank": fmean(r["rank"] for r in rows),
            "rank_sd": pstdev(r["rank"] for r in rows),
            "category": fmean(r["selected_label"] == r["target_label"] for r in rows),
            "clean_spectral_distance": fmean(r["clean_spectral_distance"] for r in rows),
            "clean_mfcc_l1": fmean(r["clean_mfcc_l1"] for r in rows),
            "parameter_mae": fmean(errors)
            if (errors := [r["parameter_mae"] for r in rows if r["parameter_mae"] is not None])
            else None,
            "discrete_error": fmean(discrete)
            if (discrete := [r["discrete_error"] for r in rows if r["discrete_error"] is not None])
            else None,
        }
    return {"candidate_count": len(candidates), "summary": result, "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", required=True, choices=["tune", "test"])
    parser.add_argument("--stage", required=True, choices=["clean", "prepare", "mix", "separated"])
    parser.add_argument("--mixture", type=Path)
    parser.add_argument("--accompaniment", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        if args.mixture is None or args.accompaniment is None:
            parser.error("prepare requires --mixture and --accompaniment")
        stage_mixture(args.root, args.split, args.accompaniment, args.mixture)
    else:
        receipt = evaluate(args.root, args.split, args.stage, args.mixture)
        path = args.root / f"{args.split}-{args.stage}-results.json"
        path.write_text(json.dumps(receipt, indent=2))
        print(json.dumps(receipt["summary"], indent=2))
