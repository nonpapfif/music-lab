"""Restore per-family wet references with the original round-two live renderer."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from acoustic.features import Audio
from acoustic.file_identity import file_sha256

Record = dict[str, Any]


def project(refs: dict[str, Audio], estimate: Audio) -> Record:
    """Joint linear projection: one family cannot claim all shared pitches."""
    design = np.stack([ref.ravel() for ref in refs.values()], axis=1)
    active = np.sqrt(np.mean(design**2, axis=0)) > 1e-5
    design = design[:, active]
    names = np.array(list(refs))[active]
    target = estimate.ravel()
    coef, *_ = np.linalg.lstsq(design, target, rcond=1e-6)
    projection = design * coef
    residual = target - projection.sum(axis=1)
    return {
        "source_gain": dict(zip(names.tolist(), coef.tolist())),
        "source_rms": dict(zip(names.tolist(), np.sqrt(np.mean(projection**2, axis=0)).tolist())),
        "reference_rms": dict(zip(names.tolist(), np.sqrt(np.mean(design**2, axis=0)).tolist())),
        "residual_rms": float(np.sqrt(np.mean(residual**2))),
        "estimate_rms": float(np.sqrt(np.mean(target**2))),
    }


def wet_references(row: Record) -> dict[str, Audio]:
    # Run inside a checkout containing the exact renderer used to generate the
    # frozen parent artifacts, not an altered room simulation.
    renderer = importlib.import_module("research.live_separation_conditions")
    families: dict[str, Audio] = {}
    for source in row["sources"]:
        path = Path(source["path"])
        if file_sha256(path) != source["sha256"]:
            raise ValueError(f"Reference changed: {path}")
        x, rate = sf.read(
            path,
            start=round(row["source_start"] * 44100),
            frames=round(row["duration"] * 44100),
            always_2d=True,
        )
        if rate != 44100:
            raise ValueError(f"Reference sample rate changed: {path}")
        name = source["family"]
        families[name] = families.get(name, np.zeros_like(x)) + x
    folder = Path(row["mixture"]).parent
    conditions = json.loads((folder / "conditions.json").read_text())
    refs, mix, noise = renderer.render(families, tuple(families), conditions["condition"])
    expected, rate = sf.read(folder / "pre-codec.wav", always_2d=True)
    if rate != 44100 or expected.shape != mix.shape:
        raise ValueError("Live render clock mismatch")
    mismatch = float(np.sqrt(np.mean((mix - expected) ** 2)))
    if mismatch > 1e-6:
        raise ValueError(f"Per-family render differs from original mixture: {mismatch}")
    return {**refs, "crowd": noise}


def measure(row: Record, root: Path) -> None:
    refs = wet_references(row)
    paths = {k: Path(v) for k, v in row["separation"].items()}
    extra = root / "extra" / row["track"]
    if extra.exists():
        paths.update({f"mega-{p.stem}": p for p in extra.glob("*.wav")})
    results = {}
    for stem, path in paths.items():
        wav, rate = sf.read(path, always_2d=True)
        if rate != 44100 or wav.shape != next(iter(refs.values())).shape:
            raise ValueError(f"Separation clock differs: {path}")
        results[stem] = {"path": str(path), "sha256": file_sha256(path), **project(refs, wav)}
    folder = root / "wet-projections"
    folder.mkdir(exist_ok=True)
    (folder / f"{row['track']}.json").write_text(json.dumps(results, indent=2))
    print(row["track"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("validation", "test", "both"), default="both")
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text())["tracks"]
    for row in rows:
        if args.split in ("both", row["split"]):
            measure(row, args.output)


if __name__ == "__main__":
    main()
