"""Recover independent source clocks for the older parquet-derived mixtures."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

RATE = 44100
MIRROR = (
    "https://huggingface.co/datasets/J1mmymm/MIMuT_Data_v2/resolve/"
    "3a62b3a1c8bb263a6a6ac37559070339ddb81080/data/Slakh2100_redux/test"
)
TRACKS = ("Track01960", "Track02061", "Track02079")
Record = dict[str, Any]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract_clips(root: Path) -> list[Record]:
    parquet = importlib.import_module("pyarrow.parquet")
    source = root.parent / "separation-sdr/datasets"
    expected = {}
    for track in TRACKS:
        manifest = json.loads(
            (source / "slakh-active-synth-excerpts" / track / "download.json").read_text()
        )
        for stem in manifest["stems"]:
            expected[(manifest["source"], stem["name"])] = (track, stem)
    result = []
    for path in sorted(source.glob("slakh-test-*.parquet")):
        for batch in parquet.ParquetFile(path).iter_batches(
            batch_size=8, columns=["audio_dir", "stem_name", "audio"]
        ):
            for row in batch.to_pylist():
                identity = (row["audio_dir"], row["stem_name"])
                if identity not in expected:
                    continue
                track, stem = expected.pop(identity)
                data = row["audio"]["bytes"]
                if hashlib.sha256(data).hexdigest() != stem["sha256"]:
                    raise ValueError(f"Frozen parquet member hash mismatch: {identity}")
                target = root / "round1-alignment/clips" / track / (stem["name"] + ".flac")
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.write_bytes(data)
                if digest(target) != stem["sha256"]:
                    raise ValueError(f"Extracted reference hash mismatch: {target}")
                result.append({**stem, "track": track, "clip": str(target), "parquet": str(path)})
    if expected:
        raise ValueError(f"Missing frozen parquet members: {list(expected)}")
    return result


def full_source(root: Path, track: str, name: str) -> Path:
    base = root.parent
    relative = Path(track) / "stems" / (name + ".flac")
    destination = root / "round1-alignment/full" / relative
    for path in (
        base / "transcription-gt/datasets/slakh/data/Slakh2100_redux/test" / relative,
        base / "chords/full-slakh/test" / relative,
        base / "chords/slakh-alignment-audio" / track / (name + ".flac"),
        destination,
    ):
        if path.is_file():
            return path
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".partial")
    with (
        urllib.request.urlopen(f"{MIRROR}/{relative.as_posix()}", timeout=120) as response,
        temp.open("wb") as stream,
    ):
        shutil.copyfileobj(response, stream)
    sf.info(temp)
    temp.rename(destination)
    return destination


def align(full: np.ndarray, excerpt: np.ndarray) -> Record:
    # Align each individual rendered source; a high match on bass cannot establish
    # the offset of another independently cropped source.
    down = 10
    x = signal.resample_poly(full, 1, down)
    y = signal.resample_poly(excerpt, 1, down)
    if len(x) < len(y):
        raise ValueError("The excerpt is longer than the original")
    cross = signal.correlate(x, y, mode="valid", method="fft")
    cumulative = np.r_[0.0, np.cumsum(x * x)]
    energy = cumulative[len(y) :] - cumulative[: -len(y)]
    similarity = cross / np.sqrt(np.maximum(energy * float(y @ y), 1e-12))
    index = int(np.argmax(similarity))
    margin = round(0.1 * RATE / down)
    others = similarity.copy()
    others[max(0, index - margin) : min(len(others), index + margin)] = -1.0
    alternate_index = int(np.argmax(others))
    excerpt_energy = float(excerpt @ excerpt)

    def refine(hint: int) -> tuple[float, int]:
        # Decimation identifies the vicinity, not the exact source sample.
        # Recheck the small neighborhood at native rate before accepting it.
        candidates = []
        for sample in range(
            max(0, hint * down - down),
            min(len(full) - len(excerpt), hint * down + down) + 1,
        ):
            segment = full[sample : sample + len(excerpt)]
            norm = float(np.sqrt(float(segment @ segment) * excerpt_energy))
            candidates.append((float(segment @ excerpt) / max(norm, 1e-12), sample))
        return max(candidates)

    best, sample = refine(index)
    alternative = refine(alternate_index)[0] if others[alternate_index] > -1.0 else -1.0
    return {
        "offset": sample / RATE,
        "correlation": best,
        "other_offset_correlation": alternative,
        "valid": best >= 0.90 and best - alternative >= 0.01,
    }


def align_row(root: Path, row: Record) -> Record:
    clip, rate = sf.read(row["clip"], dtype="float64")
    if rate != RATE or clip.ndim != 1 or len(clip) != 30 * RATE:
        raise ValueError(f"Unexpected clip clock: {row['clip']}")
    if float(np.sqrt(np.mean(clip**2))) <= 1e-6:
        return {**row, "silent": True, "valid": True}
    full_path = full_source(root, row["track"], row["name"])
    full, source_rate = sf.read(full_path, dtype="float64")
    if source_rate != RATE or full.ndim != 1:
        raise ValueError(f"Unexpected source clock: {full_path}")
    return {
        **row,
        "silent": False,
        "full": str(full_path),
        "full_sha256": digest(full_path),
        "url": f"{MIRROR}/{row['track']}/stems/{row['name']}.flac",
        **align(full, clip),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    from functools import partial

    clips = extract_clips(args.root)
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(partial(align_row, args.root), clips):
            print(
                row["track"],
                row["name"],
                row.get("offset"),
                row.get("correlation"),
                row["valid"],
                flush=True,
            )
            rows.append(row)
    path = args.root / "round1-alignments.json"
    path.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
