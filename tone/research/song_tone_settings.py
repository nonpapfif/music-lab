"""Offline section audition and independent historical QC retrieval experiment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

import guitar_fx
import vocal_fx
from guitar_tone_features import RATE, distance, profile
from guitar_tone_match import WEIGHTS, read

Json = dict[str, Any]


def load(path: Path) -> Json:
    data: Json = json.loads(path.read_text())
    return data


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def checked(path: Path, digest: str) -> Path:
    if sha(path) != digest:
        raise ValueError(f"Hash mismatch: {path}")
    return path


def window(path: Path, start: float, end: float, cap: float) -> Json:
    """Choose maximum RMS complete window, on a one-second start grid."""
    duration = min(cap, math.floor((end - start) * 4) / 4)
    if duration < 1:
        return {"status": "unconfirmed", "reason": "Section shorter than one second"}
    samples = read(path, start, end - start)
    width = round(duration * RATE)
    if samples.shape[1] < width:
        return {"status": "unconfirmed", "reason": "Incomplete source window"}
    energy = np.mean(samples.astype(np.float64)**2, axis=0)
    starts = list(range(0, len(energy) - width + 1, RATE))
    starts.append(len(energy) - width)
    total = np.concatenate(([0.], np.cumsum(energy)))
    power = [(total[i + width] - total[i]) / width for i in starts]
    i = int(np.argmax(power))
    rms = 10 * math.log10(max(power[i], 1e-15))
    result: Json = {"start_s": start + starts[i] / RATE, "duration_s": duration,
                    "rms_dbfs": rms}
    result["status"] = "candidate" if rms >= -58 else "unconfirmed"
    if rms < -58:
        result["reason"] = "Below frozen energy guard; not evidence of instrument absence"
    return result


def dataset_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("verified_reamp_dataset", path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load pinned read-only dataset module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def indexed_captures(dataset: Any) -> list[tuple[Json, Any]]:
    """Use the validated branch loader and the same crop as master QC lookup."""
    index = []
    for row in dataset.renders.values():
        if row.kind != "verified_reamp" or row.input_id not in (
            "P1-8s-logic24", "P3-8s-logic24"
        ) or not row.blocks:
            continue
        audio = dataset.read(row.id)
        start = max(0, row.capture["latency_frames"]) + RATE // 4
        info = {"render_id": row.id, "di": row.input_id, "sha256": row.audio.sha256,
                "path": str(row.audio.path), "start_s": start / RATE,
                "blocks": [{"name": b.name, "parameters": dict(b.parameters)}
                           for b in row.blocks],
                "readback_receipt": row.capture["readback_receipt"],
                "readback_receipt_sha256": row.capture["readback_receipt_sha256"],
                "required_plugin": row.capture.get("catalog_plugin"),
                "basis": "Verified QC capture and readback; no interpolation"}
        index.append((info, audio[:, start:start + 4*RATE]))
    return index


def rank(target: Any, index: list[tuple[Json, Any]],
         cache: dict[float, list[Any]]) -> Json:
    duration = target.shape[1] / RATE
    if duration not in cache:
        cache[duration] = [profile(a[:, :target.shape[1]]) for _, a in index]
    target_profile = profile(target)
    scored = sorted(
        [(distance(target_profile, p, WEIGHTS), i)
         for i, p in enumerate(cache[duration])], key=lambda item: item[0]
    )

    def entry(item: tuple[float, int]) -> Json:
        loss, i = item
        return index[i][0] | {"distance": loss, "duration_s": duration}

    nearest = entry(scored[0])
    alternative = entry(scored[1])
    # A complete amp/cab pair is required for a playable starting chain.
    full = [item for item in scored if len(index[item[1]][0]["blocks"]) == 2]
    if not full:
        raise ValueError("No full-chain captures")
    native = [item for item in full if index[item[1]][0]["render_id"].startswith("stock-")]
    return {"nearest": nearest, "alternative": alternative,
            "best_amp_cab": entry(full[0]), "best_stock_amp_cab": entry(native[0]),
            "candidate_count": len(scored), "weights": WEIGHTS,
            "confidence": "low: different performance; acoustic distance, not probability"}


def prior_match(root: Path, digest: str, section: Json) -> list[Json]:
    matches = []
    for receipt in sorted((root / "guitar_tone").glob("*/evidence.json")):
        for part in load(receipt).get("data", {}).get("parts", []):
            r = part.get("report", {})
            if (r.get("source_sha256") == digest and r.get("start_s", -1) >= section["start"]
                    and r["start_s"] + r["duration_s"] <= section["end"]):
                matches.append({"receipt": str(receipt), "sha256": sha(receipt),
                                "start_s": r["start_s"], "duration_s": r["duration_s"],
                                "initial_loss": r["initial_loss"],
                                "matched_loss": r["matched_reload_loss"], "qc": r["qc"],
                                "matched": r["matched"],
                                "basis": "Saved matcher AU proxy, not QC dial parity"})
    return matches


def analyze_song(item: Json, repo: Path, dest: Path, model: Json, vocal_model: Json,
                 index: list[tuple[Json, Any]], cache: dict[float, list[Any]]) -> Json:
    sections_path = checked(Path(item["section_file"]), item["section_sha256"])
    sections = load(sections_path)["data"]["sections"]
    root = sections_path.parents[2]
    receipt, = (root / "separation").glob("*/evidence.json")
    separation = load(receipt)["data"]
    if separation["source_audio_sha256"] != item["audio_sha256"]:
        raise ValueError("Prepared audio identity differs")
    note = repo / "analysis" / item["artist_song"] / (item["version"] + ".md")
    if not note.is_file() and item["song"] == "samurai-heart":
        note = note.with_name("official-mv-2011.md")
    if not note.is_file() or item["original"]["sha256"] not in note.read_text():
        raise ValueError(f"Missing or mismatched source song note: {note}")
    paths = {part: checked(Path(separation["stem_paths"][part]),
                           separation["stems"][part]["sha256"]) for part in ("guitar", "vocals")}
    output = {"song": item["song"], "title": item["title"], "version": item["version"],
              "source": item["source"], "note": str(note), "note_sha256": sha(note),
              "section_evidence": str(sections_path), "section_sha256": sha(sections_path),
              "separation_evidence": str(receipt), "separation_sha256": sha(receipt),
              "separation_model": separation["model"],
              "stems": {p: {"path": str(paths[p]), "sha256": sha(paths[p])} for p in paths},
              "human_listening": "pending", "sections": []}
    for n, section in enumerate(sections, 1):
        row: Json = {"number": n, **{k: section[k] for k in
                     ("name", "start", "end", "start_bar", "end_bar")}}
        for part, cap in (("guitar", 4.), ("vocals", 8.)):
            w = window(paths[part], section["start"], section["end"], cap)
            if w["status"] == "candidate":
                s, d = float(w["start_s"]), float(w["duration_s"])
                try:
                    if part == "guitar":
                        w["lookup"] = rank(read(paths[part], s, d), index, cache)
                        w["fx"] = guitar_fx.analyze(paths[part], s, d, model)
                        w["matcher"] = prior_match(root, sha(paths[part]), section)
                    else:
                        audio = vocal_fx.read_audio(paths[part], s, d)
                        w["fx"] = vocal_fx.analyze(audio, vocal_model)
                    w["confidence"] = "low; separated stem, unverified original settings"
                except ValueError as error:
                    w["status"] = "unconfirmed"
                    w["reason"] = str(error)
            row[part] = w
        output["sections"].append(row)
        print(item["song"], n, row["guitar"]["status"], row["vocals"]["status"], flush=True)
    save(dest / item["song"] / "settings.json", output)
    return output


# Documented active amplifier paths, not per-capture device readback.
# 7D-G has simultaneous A+B; exact complete chain is not in the search library.
def bank_amp(scene: str) -> set[str]:
    slot, letter = scene.split("-")
    if slot == "7B":
        return {"US TWN Normal"}
    if slot == "7C":
        return {"CA Duo Ch3 Vintage" if letter == "G" else "Brit 2203"}
    if slot == "7D":
        return {"Headroom Hero", "UK C15 TopBoost"} if letter == "G" else {"Headroom Hero"}
    if slot == "7E":
        return {"Bogna Vishnu 20th Clean" if letter == "A" else "Brit 900 Lead"}
    if slot == "7F":
        return {"Rols Jazz CH120"}
    if slot == "7G":
        return {"UK C30 TopBoost"}
    return set()


def evaluate(dataset: Any, index: list[tuple[Json, Any]], cache: dict[float, list[Any]]) -> Json:
    rows = []
    for row in dataset.renders.values():
        expected = bank_amp(row.id)
        if not expected:
            continue
        data = dataset.read(row.id, allow_historical=True)[:, 2*RATE:6*RATE]
        ranked = rank(data, index, cache)
        # Existing signal-only recipe is the comparator, no fitting on the test scenes.
        baseline = guitar_fx.analyze(row.audio.path, 2., 4.)["quad_cortex"]["blocks"]
        names = [b["name"] for b in baseline]
        candidate = ranked["best_amp_cab"]["blocks"][0]["name"]
        alt = ranked["alternative"]["blocks"][0]["name"]
        rows.append({"scene": row.id, "expected_active_amp": sorted(expected),
                     "baseline_blocks": names, "baseline_hit": expected.issubset(names),
                     "retrieved_amp": candidate, "retrieved_hit": expected == {candidate},
                     "nearest": ranked["nearest"], "alternative": ranked["alternative"],
                     "alternative_amp": alt, "best_amp_cab": ranked["best_amp_cab"]})
    return {"rows": rows, "n": len(rows),
            "baseline_hits": sum(r["baseline_hit"] for r in rows),
            "retrieval_hits": sum(r["retrieved_hit"] for r in rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_root", type=Path)
    parser.add_argument("loader", type=Path)
    parser.add_argument("--songs", nargs="*")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    root = args.experiment_root
    out = root / "song-tone-settings"
    model_path = root / "guitar-fx/round2/models/selected-model.json"
    vocal_path = root / "vocal-fx-2/calibration-tune-separated-v4.json"
    frozen_path = root / "minifreak-suggestions/frozen.json"
    qc_path = root / "qc-reamp/digital-v1/manifest.json"
    hist_path = root / "qc-reamp/historical-v1/manifest.json"
    freeze = {"inputs": {str(p): sha(p) for p in
                        (model_path, vocal_path, frozen_path, qc_path, hist_path, args.loader)},
              "guitar_window_max_s": 4, "vocal_window_max_s": 8,
              "min_rms_dbfs": -58, "weights": WEIGHTS,
              "lookup_inputs": ["P1-8s-logic24", "P3-8s-logic24"],
              "holdout": "historical 7B–7G, 2–6 s, no tuning; 7A excluded",
              "key_policy": "No confirmed section key supplied; chromatic candidates only"}
    freeze_path = out / "protocol.json"
    if freeze_path.exists():
        if load(freeze_path) != json.loads(json.dumps(freeze)):
            raise ValueError("Frozen protocol changed")
    else:
        save(freeze_path, freeze)
    module = dataset_module(args.loader)
    dataset = module.ReampDataset(qc_path)
    index = indexed_captures(dataset)
    print("Validated capture count", len(index), flush=True)
    cache: dict[float, list[Any]] = {}
    if args.evaluate:
        save(out / "bank7-evaluation.json", evaluate(
            module.ReampDataset(hist_path), index, cache))
    model, vocal_model = load(model_path), load(vocal_path)
    for item in load(frozen_path)["items"]:
        if args.songs is not None and item["song"] not in args.songs:
            continue
        analyze_song(item, Path(__file__).resolve().parents[2], out, model, vocal_model,
                     index, cache)


if __name__ == "__main__":
    main()
