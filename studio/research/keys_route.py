"""Compare fixed SW and individual-keyboard ensemble routes on frozen dense mixes."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from research.dense_mix import audio, metric, read, separation_metrics, stages, write
from stem_separation.runtime import file_sha256

Record = dict[str, Any]
CORE = ("guitar", "bass", "vocals", "drums")
SW = "bs-roformer-sw-fixed-installed"
MEGA = "mvsep-mega-53"
CONDITIONS = {"studio", "live-real", "live-synthetic"}
PARITY_FIELDS = ("sha256", "model_notes", "events", "transcription_backend", "guitar_from_mix")


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def verify_hash(path: Path, expected: str) -> None:
    require(file_sha256(path) == expected, f"Checksum mismatch: {path}")


def prepared_reference(item: Record, prepared_dir: Path) -> tuple[Record, dict[str, Any]]:
    """Verify frozen WAVs and recover the shared preparation gain, not a fitted stem scale."""
    for f in item["files"].values():
        verify_hash(Path(f["path"]), f["sha256"])
    prepared = read(prepared_dir / "manifest.json")
    verify_hash(prepared_dir / "audio.flac", prepared["audio"]["sha256"])
    mix = audio(Path(item["files"]["mix"]["path"]))
    normalized = audio(prepared_dir / "audio.flac")
    require(mix.shape == normalized.shape, "Prepared clock differs")
    gain = float(np.sum(mix * normalized) / np.sum(mix**2))
    require(
        abs(gain - 10 ** (-4 / 20)) < 1e-5
        and float(np.max(np.abs(mix * gain - normalized))) < 5e-6,
        "Unexpected preparation gain or waveform",
    )
    refs = {part: audio(Path(item["files"][part]["path"])) * gain for part in ("keys", "synth")}
    return prepared, refs


def route_data(root: Path, item: Record, prepared: Record, route: str) -> Record:
    ident = item["id"]
    folder = root / "separated" / ident / route
    bundle = read(folder / "manifest.json")
    for field in ("recording_id", "timeline_revision"):
        require(bundle[field] == prepared[field], f"Bundle {field} differs")
    expected = prepared["audio"]["sha256"]
    require(bundle["source_audio_sha256"] == expected, "Bundle recording differs")
    reviews = list((root / "runs" / ident / route).glob("*/*/review.json"))
    require(len(reviews) == 1, f"Expected one actual Studio result: {ident}/{route}")
    path = reviews[0]
    review = read(path)
    source = review["source"]
    require(source["mix_sha256"] == expected, "Studio recording differs")
    require(source["note_model_status"] == "ready", "Note model not ready")
    require(source["requested_backend"] == "auto", "Unexpected backend")
    tracks = {t["name"]: t for t in source["tracks"]}
    targets = set(CORE) | ({"piano"} if route == "sw" else {"piano", "synth"})
    require(set(tracks) == set(bundle["stems"]) == targets, "Unexpected delivery targets")
    model = bundle["model"]
    if route == "sw":
        require(model["id"] == SW and model["runner"] == "msst", "Unexpected baseline")
    else:
        require(
            model["id"] == model["profile"] == "live-video-ensemble"
            and model["version"] == 1
            and model["routes"] == {**dict.fromkeys(CORE, "sw"), "piano": "mega", "synth": "mega"}
            and model["components"][MEGA]["id"] == MEGA,
            "Unexpected candidate routing",
        )
    stems = {}
    for name, record in bundle["stems"].items():
        stem = folder / record["path"]
        verify_hash(stem, record["sha256"])
        require(tracks[name]["sha256"] == record["sha256"], "Studio stem receipt differs")
        verify_hash(path.parent / tracks[name]["path"], record["sha256"])
        stems[name] = audio(stem)
    require(tracks["guitar"].get("guitar_from_mix") is True, "Guitar route not verified")
    return {
        "model": model,
        "tracks": tracks,
        "stems": stems,
        "ledger": stages(review, path.parent),
        "review_path": str(path),
        "review_sha256": file_sha256(path),
        "bundle_sha256": file_sha256(folder / "manifest.json"),
    }


def core_parity(left: Record, right: Record) -> Record:
    """Check full delivered hashes, decoder and note/event identities (not just aggregate F1)."""
    model_match = left["model"] == right["model"]["components"][SW]
    return {
        "sw_model": model_match,
        **{
            part: {
                field: left["tracks"][part].get(field) == right["tracks"][part].get(field)
                for field in PARITY_FIELDS
            }
            for part in CORE
        },
    }


def parity_pass(parity: Record) -> bool:
    return bool(parity["sw_model"] and all(all(parity[p].values()) for p in CORE))


def measure_one(item: Record, root: Path) -> Record:
    prepared, refs = prepared_reference(item, root / "prepared" / item["id"])
    baseline = route_data(root, item, prepared, "sw")
    candidate = route_data(root, item, prepared, "individual")
    metrics = {}
    for name, route in (("sw", baseline), ("individual", candidate)):
        ref = item["notes"]["keys"] + item["notes"]["synth"]
        stem = route["stems"]["piano"]
        if name == "individual":
            stem = stem + route["stems"]["synth"]
        ledger = route["ledger"]["keyboard"]
        raw = ledger.get("raw", [])
        row = {
            "raw": metric(ref, raw),
            "offset": metric(ref, raw, offset=True),
            "score": metric(ref, ledger.get("score", [])),
            "audio": separation_metrics(refs["keys"] + refs["synth"], stem),
            "review_path": route["review_path"],
            "review_sha256": route["review_sha256"],
            "bundle_sha256": route["bundle_sha256"],
            "model": route["model"],
            "decoder": {part: t["transcription_backend"] for part, t in route["tracks"].items()},
        }
        if name == "individual":
            row["individual"] = {
                part: {
                    "raw": metric(item["notes"][part], route["ledger"][part].get("raw", [])),
                    "audio": separation_metrics(
                        refs[part], route["stems"]["piano" if part == "keys" else "synth"]
                    ),
                }
                for part in ("keys", "synth")
            }
        metrics[name] = row
    parity = core_parity(baseline, candidate)
    return {
        "id": item["id"],
        "case": item["case"],
        "split": item["split"],
        "condition": item["condition"],
        **metrics,
        "parity": parity,
        "unchanged": parity_pass(parity),
    }


def paired_interval(rows: list[Record], domain: str, key: str) -> Record:
    """Bootstrap whole source contexts, retaining all correlated condition pairs."""
    groups: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        groups[row["case"]].append((row["sw"][domain][key], row["individual"][domain][key]))
    require(len(groups) >= 2, "Need at least two independent source contexts")
    means = np.asarray([np.mean(group, axis=0) for group in groups.values()])
    deltas = means[:, 1] - means[:, 0]
    rng = np.random.default_rng(20261204)
    samples = deltas[rng.integers(len(deltas), size=(10000, len(deltas)))].mean(axis=1)
    return {
        "n_contexts": len(deltas),
        "n_pairs": len(rows),
        "sw_mean": float(means[:, 0].mean()),
        "individual_mean": float(means[:, 1].mean()),
        "mean_delta": float(deltas.mean()),
        "delta_sd": float(deltas.std()),
        "delta_min": float(deltas.min()),
        "delta_max": float(deltas.max()),
        "ci95": np.percentile(samples, [2.5, 97.5]).tolist(),
        "context_deltas": dict(zip(groups, deltas.tolist(), strict=True)),
    }


def summarize(rows: list[Record], split: str) -> Record:
    contexts: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        require(row["split"] == split, "Mixed split")
        require(row["condition"] not in contexts[row["case"]], "Duplicate condition")
        contexts[row["case"]].add(row["condition"])
    expected = 2 if split == "tune" else 6
    require(len(contexts) == expected, "Incomplete context cohort")
    require(all(c == CONDITIONS for c in contexts.values()), "Incomplete condition cohort")
    f1 = paired_interval(rows, "raw", "f1")
    sdr = paired_interval(rows, "audio", "sdr")
    core = all(row["unchanged"] for row in rows)
    return {
        "split": split,
        "keyboard_f1": f1,
        "keyboard_sdr": sdr,
        "keyboard_offset_f1": paired_interval(rows, "offset", "f1"),
        "keyboard_score_f1": paired_interval(rows, "score", "f1"),
        "core_parity": core,
        "gate_pass": split == "test" and core and f1["ci95"][0] > 0 and sdr["ci95"][0] > 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=("tune", "test"))
    args = parser.parse_args()
    root = args.root
    manifest = read(root / "mixes" / "manifest.json")
    verify_hash(root / "spec.json", manifest["spec_sha256"])
    output = root / f"{args.split}-metrics.json"
    require(not output.exists(), f"Preserve existing score receipt: {output}")
    rows = []
    for item in manifest["items"]:
        if item["split"] != args.split:
            continue
        rows.append(measure_one(item, root))
        print(f"{item['id']}: measured both routes", flush=True)
    result = summarize(rows, args.split)
    write(output, {"summary": result, "items": rows})
    print(result, flush=True)


if __name__ == "__main__":
    main()
