"""Prepare bounded, identity-disjoint multi-stem synth retrieval benchmark batches."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from minifreak_lab._file_hash import sha
from minifreak_lab.match_features import Audio, read_wav
from minifreak_lab.match_render import write_raw_wav
from minifreak_lab.presets import LIBRARY, catalog, resolve_preset
from research.synth_fresh_rank import load_items
from research.synth_tone_eval import build, labeled_category

RATE = 48000
TARGETS = (
    "synth",
    "keys",
    "digital-piano",
    "piano",
    "organ",
    "bass",
    "brass",
    "strings",
    "bowed_strings",
    "bells",
)


def category(item: dict[str, Any]) -> str:
    """Use human factory taxonomy, separating ordinary synth keys from other sounds."""
    if "electric piano" in (item.get("factory_comment") or "").casefold():
        return "ep"
    if item["label"] != "other":
        return str(item["label"])
    if item["category"] in {"Keys", "Piano"}:
        return "keys"
    return "other"


def holdout_paths(prior: Path, total: int = 80) -> list[Path]:
    """Stratified deterministic selection excluding every previously used source hash."""
    old = json.loads((prior / "dataset.json").read_text())["source_paths"]
    old_hashes = {sha(Path(p)) for p in old if Path(p).is_file()}
    groups: dict[str, list[Path]] = defaultdict(list)
    for row in catalog():
        path = Path(row["file_path"])
        if not path.is_relative_to(LIBRARY / "Factory") or not path.is_file():
            continue
        if str(path) in old or sha(path) in old_hashes:
            continue
        label = labeled_category(row)
        if row["category"] == "Keys" and label == "other":
            label = "keys"
        if label != "other":
            groups[label].append(path)
    rng = random.Random(2026120302)
    for paths in groups.values():
        paths.sort()
        rng.shuffle(paths)
    selected = []
    for index in range(max(map(len, groups.values()))):
        for label in sorted(groups):
            if index < len(groups[label]):
                selected.append(groups[label][index])
            if len(selected) == total:
                return selected
    raise ValueError("Not enough new factory source identities")


def render_heldout(prior: Path, root: Path) -> None:
    """Render the frozen selection and an explicitly documented additional EP source."""
    root.mkdir(parents=True, exist_ok=True)
    selection = root / "heldout-selection.json"
    paths = holdout_paths(prior)
    if selection.exists():
        if json.loads(selection.read_text()) != [str(p) for p in paths]:
            raise ValueError("Held-out selection identity changed")
    else:
        selection.write_text(json.dumps([str(p) for p in paths], indent=2))
    build(root / "heldout", factory_paths=paths, fixed_split="test")
    ep = resolve_preset("Digital EP")
    if ep not in paths:
        build(root / "heldout-ep", factory_paths=[ep], fixed_split="test")
        combine_datasets([root / "heldout", root / "heldout-ep"], root / "heldout-combined")
    else:
        combine_datasets([root / "heldout"], root / "heldout-combined")


def combine_datasets(sources: list[Path], destination: Path) -> None:
    """Combine completed independent renders by reference, keeping original receipts intact."""
    destination.mkdir(parents=True, exist_ok=False)
    combined: dict[str, Any] = {}
    seen_hashes: set[str] = set()
    for source in sources:
        metadata = json.loads((source / "dataset.json").read_text())
        verified = load_items(source)  # Verify all receipt and artifact identities.
        hashes = {r["source_sha256"] for r in verified}
        if len(hashes) != len(verified) or hashes & seen_hashes:
            raise ValueError("Duplicate source hash in combined dataset")
        seen_hashes.update(hashes)
        if not combined:
            combined = {**metadata, "source_paths": [], "split": {}}
            (destination / "performance.mid").symlink_to(source / "performance.mid")
        for key in ("plugin", "midi_sha256", "tail_seconds"):
            if metadata[key] != combined[key]:
                raise ValueError(f"Combined dataset identity differs: {key}")
        for i, path in enumerate(metadata["source_paths"]):
            if path in combined["source_paths"]:
                raise ValueError(f"Duplicate source identity: {path}")
            index = len(combined["source_paths"])
            (destination / f"{index:02}").symlink_to(source / f"{i:02}", target_is_directory=True)
            combined["source_paths"].append(path)
            combined["split"][path] = metadata["split"][path]
    (destination / "dataset.json").write_text(json.dumps(combined, indent=2))


def prepare(
    dataset: Path,
    destination: Path,
    accompaniment: Path,
    model_job: Path,
    split: str,
    *,
    batch_size: int = 24,
) -> None:
    """Create fixed three-take mixtures, bounded to roughly 100 seconds per job."""
    destination.mkdir(parents=True, exist_ok=False)
    items = [r for r in load_items(dataset) if category(r) != "other"]
    if len({r["source_sha256"] for r in items}) != len(items):
        raise ValueError("Duplicate source hashes")
    if split == "test" and len(items) < 60:
        raise ValueError("Need at least 60 usable held-out source identities")
    if not items:
        raise ValueError("No eligible keyboard/synth source identities")
    bed_files = sorted(accompaniment.glob("*.flac"))
    bed = None
    for path in bed_files:
        audio, rate = read_wav(path, RATE)
        if rate != RATE or audio.shape[0] != 2:
            raise ValueError(f"Accompaniment is not aligned stereo: {path}")
        bed = audio if bed is None else bed + audio
    if bed is None:
        raise ValueError("Missing accompaniment")
    source_job = json.loads(model_job.read_text())
    clips = []
    for item in items:
        for kind in ("repeat", "single", "complex"):
            take = item["takes"].get(kind)
            if take is not None and "error" not in take:
                clips.append((item, kind, take))
    rng = np.random.default_rng(9471 if split == "tune" else 8531)
    rng.shuffle(clips)
    rows: list[dict[str, Any]] = []
    jobs: list[str] = []
    for start in range(0, len(clips), batch_size):
        out = destination / f"batch-{start // batch_size:02}"
        out.mkdir()
        chunks: list[Audio] = []
        offset = 0
        for item, kind, take in clips[start : start + batch_size]:
            wav = dataset / item["id"] / f"{kind}.wav"
            target, rate = read_wav(wav)
            count = target.shape[1]
            bed_start = int(rng.integers(0, bed.shape[1] - count))
            backing = bed[:, bed_start : bed_start + count]
            snr_db = float(rng.choice([-6.0, 0.0, 6.0]))
            ratio = (
                float(np.sqrt(np.mean(target**2)))
                / max(float(np.sqrt(np.mean(backing**2))), 1e-12)
                / (10.0 ** (snr_db / 20))
            )
            mixture = target + backing * ratio
            gain = min(1.0, 0.9 / max(float(np.max(np.abs(mixture))), 1e-12))
            chunks.extend(
                (
                    np.asarray(mixture * gain, dtype=np.float32),
                    np.zeros((2, RATE), dtype=np.float32),
                )
            )
            rows.append(
                {
                    "id": item["id"],
                    "source": item["source"],
                    "label": category(item),
                    "kind": kind,
                    "batch": str(out),
                    "offset": offset,
                    "count": count,
                    "bed_offset": bed_start,
                    "snr_db": snr_db,
                    "gain": gain,
                    "wav_sha256": take["wav_sha256"],
                }
            )
            offset += count + RATE
        mix = out / "mix.wav"
        write_raw_wav(mix, np.concatenate(chunks, axis=1), RATE)
        job = {
            **source_job,
            "input": str(mix),
            "input_sha256": sha(mix),
            "output": str(out / "separated"),
            "targets": list(TARGETS),
            "strict_targets": True,
        }
        path = out / "job.json"
        path.write_text(json.dumps(job, indent=2))
        jobs.append(str(path))
        print(split, out.name, len(chunks) // 2, offset / RATE, flush=True)
    (destination / "manifest.json").write_text(
        json.dumps(
            {
                "dataset": str(dataset),
                "split": split,
                "source_count": len(items),
                "midi_sha256": sha(dataset / "performance.mid"),
                "targets": list(TARGETS),
                "backing_sha256": {str(p): sha(p) for p in bed_files},
                "jobs": jobs,
                "segments": rows,
                "model_sha256": source_job["model_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--accompaniment", type=Path)
    parser.add_argument("--model-job", type=Path)
    parser.add_argument("--split", choices=("tune", "test"))
    parser.add_argument("--render-heldout", action="store_true")
    args = parser.parse_args()
    if args.render_heldout:
        render_heldout(args.dataset, args.output)
    elif args.accompaniment and args.model_job and args.split:
        prepare(args.dataset, args.output, args.accompaniment, args.model_job, args.split)
    else:
        parser.error("prepare requires --accompaniment, --model-job and --split")
