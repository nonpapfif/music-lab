"""Acquire pinned, aligned Slakh guitar and keyboard source excerpts."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from research.separation_benchmark import dump
from stem_separation.runtime import file_sha256

REPO = "J1mmymm/MIMuT_Data_v2"
REV = "3a62b3a1c8bb263a6a6ac37559070339ddb81080"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/"
DATA = "data/Slakh2100_redux/"
RATE = 44100
SECONDS = 15
EXCLUDE = {
    "Track01881",
    "Track01905",
    "Track01960",
    "Track01980",
    "Track02003",
    "Track02010",
    "Track02040",
    "Track02061",
    "Track02079",
}


def request(path: str) -> list[dict[str, Any]]:
    return json.loads(
        subprocess.check_output(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "45", API + quote(path)]
        )
    )


def fetch(entry: dict[str, Any], directory: Path) -> tuple[Path, str]:
    path = directory / Path(entry["path"]).name
    if not path.exists() or path.stat().st_size != entry["size"]:
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "180",
                BASE + quote(entry["path"]),
                "-o",
                str(path),
            ],
            check=True,
        )
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if entry.get("lfs") and digest != entry["lfs"]["oid"]:
        raise ValueError(f"LFS checksum mismatch: {path}")
    if path.stat().st_size != entry["size"]:
        raise ValueError(f"Size mismatch: {path}")
    return path, digest


def keyboard(label: str) -> bool:
    return label in ("Piano", "Organ") or label.startswith("Synth")


def choose_window(
    stems: dict[str, NDArray[np.float64]], synth_active: bool
) -> tuple[int, int] | None:
    count = len(stems["guitar"]) // (RATE * SECONDS)
    labels = ["guitar", "keys"] + (["synth"] if synth_active else [])
    for index in range(count):
        lo = index * RATE * SECONDS
        hi = lo + RATE * SECONDS
        if all(
            np.sqrt(np.mean(stems[name][lo:hi] ** 2)) >= 0.003
            and sum(
                np.sqrt(np.mean(frame**2)) >= 0.001
                for frame in np.split(stems[name][lo:hi], SECONDS)
            )
            >= 8
            for name in labels
        ):
            return lo, hi
    return None


def track_data(
    root: Path, split: str, name: str, synth_stratum: bool, seed: str
) -> dict[str, Any] | None:
    import yaml

    path = DATA + split + "/" + name
    tree = request(path)
    directory = root / "source" / split / name
    directory.mkdir(parents=True, exist_ok=True)
    meta_path, meta_hash = fetch(
        next(e for e in tree if e["path"].endswith("/metadata.yaml")), directory
    )
    meta = yaml.safe_load(meta_path.read_text())
    entries = {k: v for k, v in meta["stems"].items() if v["audio_rendered"]}
    labels = {v["inst_class"] for v in entries.values()}
    if "Guitar" not in labels or not any(keyboard(x) for x in labels):
        return None
    has_synth = any(x.startswith("Synth") for x in labels)
    if has_synth != synth_stratum:
        return None
    # Use the full, aligned upstream stems, not per-row cropped leave-one-out mixes.
    stem_tree = request(path + "/stems")
    targets = [e for e in stem_tree if e["path"].endswith(".flac")]
    targets += [next(e for e in tree if e["path"].endswith("/mix.flac"))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        files = list(ex.map(lambda e: fetch(e, directory), targets))
    original, rate = sf.read(directory / "mix.flac", dtype="float64")
    if rate != RATE or original.ndim != 1:
        raise ValueError(f"Unexpected mix clock {name}")
    stems = {
        k: np.zeros_like(original)
        for k in ("bass", "drums", "guitar", "piano", "other", "keys", "synth")
    }
    assigned = {"Bass": "bass", "Drums": "drums", "Guitar": "guitar", "Piano": "piano"}
    for stem, description in entries.items():
        label = description["inst_class"]
        data, sr = sf.read(directory / (stem + ".flac"), dtype="float64")
        if sr != RATE or data.shape != original.shape:
            raise ValueError(f"unaligned source {name}/{stem}")
        stems[assigned.get(label, "other")] += data
        if keyboard(label):
            stems["keys"] += data
        if label.startswith("Synth"):
            stems["synth"] += data
    reconstruct = sum(stems[key] for key in ("bass", "drums", "guitar", "piano", "other"))
    mismatch = float(
        np.sqrt(np.mean((reconstruct - original) ** 2)) / max(np.sqrt(np.mean(original**2)), 1e-12)
    )
    if mismatch > 0.02:
        print("reject mix integrity", split, name, mismatch, flush=True)
        return None
    window = choose_window(stems, synth_stratum)
    if window is None:
        print("reject inactive", split, name, flush=True)
        return None
    lo, hi = window
    dst = root / "tracks" / split / name
    dst.mkdir(parents=True, exist_ok=True)
    for key, data in stems.items():
        sf.write(dst / (key + ".wav"), data[lo:hi], RATE, subtype="FLOAT")
    mix = reconstruct[lo:hi]
    sf.write(dst / "mixture.wav", np.column_stack((mix, mix)), RATE, subtype="FLOAT")
    detail = {
        "split": split,
        "track": name,
        "synth_active": synth_stratum,
        "seed_order": f"sha256({seed}|split|id)",
        "source": path,
        "source_revision": REV,
        "metadata_sha256": meta_hash,
        "source_hashes": {p.name: d for p, d in files},
        "mix_relative_rms_error": mismatch,
        "excerpt_start_frame": lo,
        "excerpt_frames": hi - lo,
        "label_assignments": {k: v["inst_class"] for k, v in entries.items()},
    }
    dump(dst / "record.json", detail)
    return detail


def acquire(root: Path, prior_manifests: list[Path] | None = None, test_items: int = 24) -> None:
    root.mkdir(parents=True, exist_ok=True)
    if (root / "frozen-dataset.json").exists():
        raise FileExistsError("The dataset is already frozen")
    seed = "live-round2-v1"
    excluded = EXCLUDE.copy()
    if test_items < 24 or test_items % 4:
        raise ValueError("Require at least 24 test tracks and a multiple of four")
    splits: tuple[tuple[str, int], ...] = (("validation", 4), ("test", test_items // 2))
    prior_manifests = prior_manifests or []
    if prior_manifests:
        seed = "live-round2b-v1" if len(prior_manifests) == 1 else "live-round2c-v1"
        for prior_manifest in prior_manifests:
            excluded.update(
                row["track"] for row in json.loads(prior_manifest.read_text())["tracks"]
            )
        splits = (("test", test_items // 2),)
    selected = []
    for split, quota in splits:
        listing = request(DATA + split)
        track_ids = sorted(
            [
                Path(e["path"]).name
                for e in listing
                if e["type"] == "directory" and Path(e["path"]).name not in excluded
            ],
            key=lambda n: hashlib.sha256(f"{seed}|{split}|{n}".encode()).hexdigest(),
        )
        for active in (True, False):
            records = []
            for name in track_ids:
                try:
                    existing = root / "tracks" / split / name / "record.json"
                    if existing.exists():
                        detail = json.loads(existing.read_text())
                        if detail["synth_active"] != active:
                            continue
                    else:
                        detail = track_data(root, split, name, active, seed)
                    if detail is None:
                        continue
                except (subprocess.SubprocessError, OSError, ValueError) as error:
                    print("download/validation reject", name, str(error), flush=True)
                    continue
                records.append(detail)
                print("ACCEPT", split, active, len(records), name, flush=True)
                if len(records) == quota:
                    break
            if len(records) != quota:
                raise RuntimeError(f"Not enough eligible {split}/{active} tracks")
            for index, record in enumerate(records):
                record["codec"] = "aac" if index % 2 == 0 else "opus"
                selected.append(record)
    manifest = {
        "version": seed,
        "source_repo": REPO,
        "revision": REV,
        "license": "CC BY 4.0 (Slakh2100 redux)",
        "excluded_ids": sorted(excluded),
        "prior_manifest_sha256": file_sha256(prior_manifests[0]) if prior_manifests else None,
        "prior_manifest_sha256s": [file_sha256(path) for path in prior_manifests],
        "expected_test_tracks": test_items,
        "selection": (
            "SHA256 ordering, strata by synth presence; first 15-second nonoverlap window "
            "where guitar/keys (and synth in synth stratum) RMS >= .003 and >=8 active 1s "
            "frames with RMS >= .001; aligned source sum residual RMS <=2%"
        ),
        "tracks": selected,
    }
    dump(root / "frozen-dataset.json", manifest)
    print("FROZEN", len(selected), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-manifest", type=Path, action="append")
    parser.add_argument("--test-items", type=int, default=24)
    args = parser.parse_args()
    acquire(args.output, args.prior_manifest, args.test_items)
