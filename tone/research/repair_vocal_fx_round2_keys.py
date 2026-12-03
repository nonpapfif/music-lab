"""Correct diatonic AU automation and replay matching singer-disjoint windows."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from mantra_presets import harmony_controls
from research.render_vocal_fx import hash_file, save_example, wavfile
from research.repair_vocal_fx_eq import pcm
from research.separate_vocal_fx import GUARD, RATE, load
from research.vocal_fx_round2_features import extract, init


def affected(record: dict[str, Any]) -> bool:
    return bool(record["engine"] == "au" and record["truth"].get("harmony_scale") == 1)


def repair_folder(job: tuple[Path, Path, Path]) -> list[Path]:
    source, target, host = job
    records = []
    jobs = []
    target.mkdir(parents=True, exist_ok=False)
    for label in sorted(source.glob("*.json")):
        if label.name.startswith("job"):
            continue
        row = json.loads(label.read_text())
        if not affected(row):
            continue
        name = label.stem
        mode = 2 if row.get("key_mode") == "minor" else 1
        settings = {**row["settings"], **harmony_controls(
            mode, int(row["key"]), int(row["truth"]["harmony_interval"]))}
        records.append((name, row, settings, label))
        jobs.append({"id": f"job-{name}", "settings": settings, "midi": False})
    manifest = target / "jobs.json"
    manifest.write_text(json.dumps(jobs, indent=2))
    with (target / "host.log").open("x") as log:
        subprocess.run([str(host), str(source / "source.f32"), str(manifest), str(target)],
                       check=True, timeout=1200, stdout=log, stderr=subprocess.STDOUT)
    result = []
    for name, row, settings, old in records:
        actual = json.loads((target / f"job-{name}.json").read_text())
        if any(abs(actual[k] - v) > .0001 for k, v in settings.items()):
            raise ValueError(f"AU readback mismatch: {target}/{name}")
        if actual["Key Root Note"] != row["key"]:
            raise ValueError(f"AU root differs from supplied key: {target}/{name}")
        record = {**row, "settings": settings, "readback": actual,
                  "supersedes": str(old), "supersedes_sha256": hash_file(old)}
        save_example(target, name, pcm(target / f"job-{name}.f32"), record)
        result.append(target / f"{name}.json")
    return result


def prepare_subset(old: Path, root: Path, split: str) -> None:
    """Keep the exact backing offsets and guard length for changed harmony excerpts."""
    output = root / "separation" / split / "corrected-diatonic"
    output.mkdir(parents=True, exist_ok=False)
    parts = [np.zeros((GUARD, 2))]
    offset = GUARD
    items: list[dict[str, Any]] = []
    for path in sorted((old / "separation" / split).glob("*/batch.json")):
        batch = json.loads(path.read_text())
        accompaniment = Path(batch["accompaniment"])
        if hash_file(accompaniment) != batch["accompaniment_sha256"]:
            raise ValueError("Backing has changed")
        backing = load(accompaniment)
        for item in batch["items"]:
            label = Path(item["label"])
            if not affected(json.loads(label.read_text())):
                continue
            corrected = root / "renders" / label.relative_to(old / "renders")
            vocal = load(corrected.with_suffix(".wav"))[:item["frames"]]
            start = item["backing_offset"]
            music = backing[(start + np.arange(len(vocal))) % len(backing)].copy()
            music *= np.linalg.norm(vocal) / max(np.linalg.norm(music), 1e-12)
            mixture = vocal + music
            gain = .9 / max(.9, float(np.max(abs(mixture))))
            identifier = f"{len(items):02d}"
            clean = output / f"clean-{identifier}.wav"
            wavfile.write(clean, RATE, (vocal * gain).astype(np.float32))
            items.append({"id": identifier, "label": str(corrected), "offset": offset,
                          "frames": len(vocal), "clean": str(clean), "backing_offset": start,
                          "shared_gain": gain, "original_batch": str(path),
                          "original_item": item["id"], "accompaniment": str(accompaniment)})
            parts.extend((mixture * gain, np.zeros((GUARD, 2))))
            offset += len(vocal) + GUARD
    mixture_path = output / "mixture.wav"
    wavfile.write(mixture_path, RATE, np.concatenate(parts).astype(np.float32))
    (output / "batch.json").write_text(json.dumps({
        "items": items, "mixture_sha256": hash_file(mixture_path), "guard": GUARD,
        "rate": RATE, "vocal_to_music_db": 0, "subset": "corrected-diatonic",
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=False)
    host = args.old / "host"
    jobs = [(folder, args.root / folder.relative_to(args.old), host)
            for folder in sorted((args.old / "renders" / "au").iterdir())]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        labels = [label for group in pool.map(repair_folder, jobs) for label in group]
    if len(labels) != 136:
        raise ValueError(f"Expected 136 corrected diatonic renders, got {len(labels)}")
    # The unaffected rows retain their original audio and label identity.
    for path in sorted((args.old / "features").glob("*/*/*/*/*.json")):
        row = json.loads(path.read_text())
        if not affected(row):
            target = args.root / path.relative_to(args.old)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(path)
    init(args.base)
    for label in labels:
        row = json.loads(label.read_text())
        target = (args.root / "features" / row["split"] / "clean"
                  / label.relative_to(args.root / "renders"))
        extract((label, label.with_suffix(".wav"), target, "clean", args.base))
    for split in ("tune", "test"):
        prepare_subset(args.old, args.root, split)


if __name__ == "__main__":
    main()
