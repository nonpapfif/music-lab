"""Build compact, identity-checked feature rows and paired separation batches."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from research.render_vocal_fx import hash_file, wavfile
from research.separate_vocal_fx import GUARD, RATE, load
from research.vocal_fx_round2_data import SPLITS
from vocal_fx import calibrated_estimates, features, read_audio
from vocal_fx_refinement import measurements

BASE: dict[str, Any] = {}
BASE_HASH = ""


def init(path: Path) -> None:
    global BASE, BASE_HASH
    BASE = json.loads(path.read_text())
    BASE_HASH = hash_file(path)


def extract(job: tuple[Path, Path, Path, str, Path]) -> str:
    label, audio, out, domain, base_path = job
    if out.exists():
        old = json.loads(out.read_text())
        if (old["audio_sha256"] != hash_file(audio) or old["label_sha256"] != hash_file(label)
                or old["base_sha256"] != BASE_HASH):
            raise ValueError(f"Cached identity mismatch {out}")
        return str(out)
    meta = json.loads(label.read_text())
    samples = read_audio(audio, 0, 30)
    f = features(samples)
    extra, hist = measurements(samples)
    truth = meta["truth"]
    if "delay_time_control" in truth:
        truth["delay_ms"] = 27 + 2973 * truth["delay_time_control"]**2.5
    result = {**meta, "truth": truth, "label": str(label), "audio": str(audio),
              "label_sha256": hash_file(label), "audio_sha256": hash_file(audio),
              "base_sha256": BASE_HASH,
              "domain": domain, "features": f, "extra": extra, "hist": hist.tolist(),
              "baseline": calibrated_estimates(f, BASE)}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
    return str(out)


def labels(root: Path, split: str) -> list[Path]:
    return sorted(path for path in (root / "renders").glob("*/*/*.json")
                  if not path.name.startswith("job") and
                  json.loads(path.read_text()).get("split") == split)


def prepare(root: Path, split: str, accompaniment: Path, extra: bool = False) -> None:
    # Seven prespecified conditions per singer; all 17 groups receive equal exposure.
    # The two EQ signs alternate engine and gain magnitude, conserving AU and PB variety.
    rng = np.random.default_rng(2913 + (split == "test"))
    batches = [SPLITS[split][i:i+3] for i in range(0, len(SPLITS[split]), 3)]
    music = load(accompaniment)
    for batch, ids in enumerate(batches):
        name = f"extra-batch-{batch}" if extra else f"batch-{batch}"
        output = root / "separation" / split / name
        output.mkdir(parents=True, exist_ok=False)
        items: list[dict[str, Any]] = []
        parts = [np.zeros((GUARD, 2), dtype=float)]
        offset = GUARD
        for track in ids:
            i = SPLITS[split].index(track)
            au = root / "renders" / "au" / f"vocadito_{track}"
            pb = root / "renders" / "pb" / f"vocadito_{track}"
            eq_folders = [au, pb] if i % 2 else [pb, au]
            selected = [au / "dry.json", eq_folders[0] / f"eq-{i % 3}.json",
                        eq_folders[1] / f"eq-{3 + i % 3}.json",
                        au / f"tune-{i % 2}.json", au / f"tune-{2 + i % 2}.json",
                        (au if i % 2 else pb) / f"harm-{i % 4}.json",
                        au / f"harm-{4 + i % 4}.json"]
            if extra:
                selected = [(au if i % 2 else pb) / f"extra-eq-{i % 4}.json",
                            au / f"minor-{i % 4}.json"]
            for label in selected:
                original = load(label.with_suffix(".wav"))[:7 * RATE]
                start = int(rng.integers(0, len(music)))
                backing = music[(start + np.arange(len(original))) % len(music)]
                backing *= np.linalg.norm(original) / max(np.linalg.norm(backing), 1e-12)
                mix = original + backing
                gain = .9 / max(.9, float(np.max(abs(mix))))
                identifier = f"{len(items):02d}"
                clean = output / f"clean-{identifier}.wav"
                wavfile.write(clean, RATE, (original * gain).astype(np.float32))
                items.append({"id": identifier, "label": str(label), "offset": offset,
                              "frames": len(original), "clean": str(clean),
                              "backing_offset": start, "shared_gain": gain})
                parts.extend((mix * gain, np.zeros((GUARD, 2))))
                offset += len(original) + GUARD
        mixture = output / "mixture.wav"
        wavfile.write(mixture, RATE, np.concatenate(parts).astype(np.float32))
        (output / "batch.json").write_text(json.dumps({
            "items": items, "accompaniment": str(accompaniment),
            "accompaniment_sha256": hash_file(accompaniment), "mixture_sha256": hash_file(mixture),
            "vocal_to_music_db": 0, "guard": GUARD, "rate": RATE,
        }, indent=2) + "\n")


def separated_jobs(root: Path, split: str, base: Path) -> list[tuple[Path, Path, Path, str, Path]]:
    jobs = []
    for batch_path in sorted((root / "separation" / split).glob("*/batch.json")):
        batch = json.loads(batch_path.read_text())
        folder = batch_path.parent
        manifest = folder / "stems" / "manifest.json"
        if not manifest.exists():
            raise ValueError(f"Missing separation result: {folder}")
        record = json.loads(manifest.read_text())
        if record["status"] != "completed":
            raise ValueError(f"Incomplete separation: {folder}")
        vocals = load(Path(next(s["flac"] for s in record["stems"] if s["name"] == "vocals")))
        for item in batch["items"]:
            label = Path(item["label"])
            clean = Path(item["clean"])
            start, size = item["offset"], item["frames"]
            separated = folder / f"separated-{item['id']}.wav"
            wet = vocals[start:start+size]
            original = load(clean)
            if len(wet) != len(original):
                raise ValueError("Separation clock mismatch")
            if not separated.exists():
                wavfile.write(separated, RATE, wet.astype(np.float32))
                target = original * np.sum(wet * original) / max(np.sum(original**2), 1e-12)
                sdr = 10 * np.log10(max(np.sum(target**2), 1e-12)
                                    / max(np.sum((wet-target)**2), 1e-12))
                (separated.with_suffix(".json")).write_text(json.dumps({
                    "wet_si_sdr_db": float(sdr), "stem_manifest": str(manifest),
                    "audio_sha256": hash_file(separated), "clean_sha256": hash_file(clean),
                }))
            for domain, audio in (("paired", clean), ("separated", separated)):
                out = root / "features" / split / domain / label.relative_to(root / "renders")
                jobs.append((label, audio, out, domain, base))
    return jobs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--domain", choices=("clean", "separated", "prepare"), default="clean")
    p.add_argument("--backing", type=Path)
    p.add_argument("--extra", action="store_true", help="Prepare the two extra conditions")
    args = p.parse_args()
    if args.domain == "prepare":
        if args.backing is None:
            p.error("prepare requires backing")
        prepare(args.root, args.split, args.backing, extra=args.extra)
        return
    if args.domain == "separated":
        jobs = separated_jobs(args.root, args.split, args.base)
    else:
        jobs = [(label, label.with_suffix(".wav"), args.root / "features" / args.split / "clean"
                 / label.relative_to(args.root / "renders"), "clean", args.base)
                for label in labels(args.root, args.split)]
    if not jobs:
        raise ValueError("No feature jobs")
    # Limit each worker to one BLAS thread; concurrent other benchmark jobs share this Mac.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=init, initargs=(args.base,)
    ) as pool:
        for i, _ in enumerate(pool.map(extract, jobs), 1):
            if i % 25 == 0 or i == len(jobs):
                print(args.split, args.domain, i, len(jobs), flush=True)


if __name__ == "__main__":
    main()
