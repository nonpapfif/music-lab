"""Mix selected held-out FX renders with accompaniment and run the installed default."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from research.evaluate_vocal_fx import extract_row, sha, write_json

wavfile = importlib.import_module("scipy.io.wavfile")

RATE = 44100
GUARD = RATE
FloatArray = npt.NDArray[np.float64]


def load(path: Path) -> FloatArray:
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ar", str(RATE), "-ac", "2",
         "-f", "f32le", "pipe:1"], capture_output=True, check=True,
    )
    return np.frombuffer(result.stdout, "<f4").reshape(-1, 2).astype(float)


def prepare(root: Path, output: Path, source: Path, accompaniment: Path, engine: str) -> None:
    # Pre-registered first variant of each effect, dry and all three stacked chains.
    indices = [0, *range(1, 18 if engine == "au" else 16, 2),
               *range(19, 22)] if engine == "au" else [0, *range(1, 16, 2), 17, 18, 19]
    labels = [source / f"{index:02d}.json" for index in indices]
    if any(json.loads(label.read_text())["engine"] != engine for label in labels):
        raise ValueError("Expected requested engine")
    prepare_labels(root, output, labels, accompaniment)


def prepare_labels(root: Path, output: Path, labels: list[Path], accompaniment: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    music = load(accompaniment)
    rng = np.random.default_rng(812)
    records: list[dict[str, Any]] = []
    samples = [np.zeros((GUARD, 2), dtype=float)]
    offset = GUARD
    duplicate_names = len({p.stem for p in labels}) != len(labels)
    for index, label in enumerate(labels):
        info = json.loads(label.read_text())
        if info["split"] != "test":
            raise ValueError("Expected held-out test render")
        original = load(label.with_suffix(".wav"))
        start = int(rng.integers(0, len(music)))
        backing = music[(start + np.arange(len(original))) % len(music)]
        # Match full-excerpt RMS before applying a shared anti-clipping gain.
        backing = backing * (np.linalg.norm(original) / max(np.linalg.norm(backing), 1e-12))
        mixed = original + backing
        gain = .9 / max(.9, float(np.max(abs(mixed))))
        mixed *= gain
        identifier = f"{index:02d}" if duplicate_names else label.stem
        clean = output / f"clean-{identifier}.wav"
        wavfile.write(clean, RATE, (original * gain).astype(np.float32))
        records.append({
            "label": str(label), "offset": offset, "frames": len(original),
            "backing_offset": start, "shared_gain": gain, "clean": str(clean),
            "id": identifier,
        })
        samples.extend((mixed, np.zeros((GUARD, 2), dtype=float)))
        offset += len(original) + GUARD
    mix_path = output / "mixture.wav"
    wavfile.write(mix_path, RATE, np.concatenate(samples).astype(np.float32))
    write_json(output / "batch.json", {
        "root": str(root), "rate": RATE, "guard_frames": GUARD, "vocal_to_music_db": 0,
        "accompaniment": str(accompaniment), "accompaniment_sha256": sha(accompaniment),
        "mixture_sha256": sha(mix_path), "items": records,
    })


def run(output: Path, studio: Path, interpreter: Path) -> None:
    command = [str(interpreter), "-m", "stem_separation.local_separate",
               "--model", "guitar-bsroformer", "--input", str(output / "mixture.wav"),
               "--output", str(output / "stems"), "--targets", "vocals"]
    with (output / "separator.log").open("x") as log:
        log.write(" ".join(command) + "\n")
        log.flush()
        subprocess.run(command, cwd=studio, env=os.environ.copy(),
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def extract(root: Path, output: Path) -> None:
    manifest = json.loads((output / "stems" / "manifest.json").read_text())
    if manifest["status"] != "completed":
        raise ValueError("Separation is incomplete")
    path = Path(next(x["flac"] for x in manifest["stems"] if x["name"] == "vocals"))
    vocals = load(path)
    batch = json.loads((output / "batch.json").read_text())
    results = []
    for item in batch["items"]:
        label = Path(item["label"])
        offset, length = item["offset"], item["frames"]
        separated = vocals[offset:offset + length]
        clean = load(Path(item["clean"]))
        if separated.shape != clean.shape:
            raise ValueError(f"Separated length mismatch: {label}")
        audio = output / f"separated-{item.get('id', label.stem)}.wav"
        wavfile.write(audio, RATE, separated.astype(np.float32))
        # Scale-invariant SDR for the wet reference, not a dry-recovery metric.
        target = clean * float(np.sum(clean * separated) / np.sum(clean**2))
        sdr = float(10 * np.log10(max(1e-12, np.sum(target**2))
                                 / max(1e-12, np.sum((separated - target)**2))))
        feature_file = extract_row((root, label, audio))
        results.append({"label": str(label), "audio": str(audio),
                        "si_sdr_db": sdr, "feature_file": feature_file})
    write_json(output / "results.json", results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("action", choices=("prepare", "run", "extract"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--accompaniment", type=Path)
    parser.add_argument("--engine", choices=("au", "pb"))
    parser.add_argument("--studio", type=Path)
    parser.add_argument("--interpreter", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        if args.source is None or args.accompaniment is None or args.engine is None:
            parser.error("prepare requires source, accompaniment and engine")
        prepare(args.root, args.output, args.source, args.accompaniment, args.engine)
    elif args.action == "run":
        if args.studio is None or args.interpreter is None:
            parser.error("run requires studio and interpreter")
        run(args.output, args.studio, args.interpreter)
    else:
        extract(args.root, args.output)


if __name__ == "__main__":
    main()
