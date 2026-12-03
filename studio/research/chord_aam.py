"""Prepare checksum-verified AAM excerpts with beat chord labels."""

import argparse
import hashlib
import json
import re
import zipfile
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from research.chord_accuracy import digest, write

ANNOTATION_MD5 = "fab44c247f53292e7f4c37d4850aed70"
SOURCE = "https://zenodo.org/records/5794629"


def cohort(ids: list[str], tune: int = 24, test: int = 48) -> dict[str, str]:
    ordered = sorted(set(ids), key=lambda k: hashlib.sha256(("aam-" + k).encode()).digest())
    return {
        **dict.fromkeys(ordered[:tune], "tune"),
        **dict.fromkeys(ordered[tune : tune + test], "test"),
    }


def beat_chords(text: str, limit: float) -> list[list[Any]]:
    beats: list[tuple[float, str]] = []
    for line in text.splitlines():
        if not line.strip() or line.startswith(("@", "%")):
            continue
        match = re.fullmatch(r"([0-9.]+),\d+,\d+,'([^']+)'", line.strip())
        if match is None:
            raise ValueError(f"Invalid AAM beat row: {line}")
        name = match[2]
        chord = re.fullmatch(r"([A-G][#b]?)(maj|min)", name)
        if chord is None and name != "N.C.":
            raise ValueError(f"Unexpected AAM chord: {name}")
        beats.append((float(match[1]), f"{chord[1]}:{chord[2]}" if chord else "N"))
    if len(beats) < 2:
        raise ValueError("Need at least two annotated beats")
    # The generator sometimes repeats the last bar of a section at the next
    # section's opening timestamp (rounding differs by a few microseconds).
    # Merge identical times; unresolved contradictory labels are unscorable.
    merged: list[tuple[float, str]] = []
    for time, label in sorted(beats):
        if merged and time - merged[-1][0] < 0.001:
            if merged[-1][1] != label:
                merged[-1] = (merged[-1][0], "X")
        else:
            merged.append((time, label))
    beats = merged
    times = np.array([t for t, _ in beats])
    ends = [*times[1:], times[-1] + float(np.median(np.diff(times)))]
    result: list[list[Any]] = []
    for (a, label), b in zip(beats, ends):
        if a >= limit:
            break
        b = min(float(b), limit)
        if result and result[-1][2] == label:
            result[-1][1] = b
        else:
            result.append([a, b, label])
    return result


def listing(path: Path) -> dict[str, tuple[int, int]]:
    result = {}
    for line in path.read_text().splitlines():
        name, size, crc = line.split()
        result[name] = (int(size), int(crc, 16))
    return result


def verified_member(paths: list[Path], name: str, expected: tuple[int, int]) -> Path:
    size, crc = expected
    for parent in paths:
        path = parent / name
        if path.is_file() and path.stat().st_size == size and zlib.crc32(path.read_bytes()) == crc:
            return path
    raise FileNotFoundError(f"No checksum-matching member: {name}")


def prepare(experiment: Path, split: str) -> None:
    data = experiment / "datasets"
    plan = json.loads((data / "aam-plan.json").read_text())
    if {k: v["split"] for k, v in plan.items()} != cohort([f"{i:04d}" for i in range(1, 1001)]):
        raise ValueError("AAM cohort differs from the frozen hash order")
    metadata = data / "aam-peek"
    archive = metadata / "ann.zip"
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != ANNOTATION_MD5:
            raise ValueError("AAM annotation checksum mismatch")
    mixes = listing(metadata / "mixes.list")
    stems = listing(metadata / "multitracks.list")
    rows_auto, rows_dsp = [], []
    checks = []
    with zipfile.ZipFile(archive) as annotations:
        for track, entry in plan.items():
            if entry["split"] != split:
                continue
            mixfile = verified_member(
                [data / "aam/mixes", data / "aam-worker/mixes"],
                f"{track}_mix.flac",
                mixes[f"{track}_mix.flac"],
            )
            mix, rate = sf.read(mixfile, frames=60 * sf.info(mixfile).samplerate, always_2d=True)
            parts = {name: np.zeros_like(mix) for name in ("bass", "drums", "other")}
            files = [mixfile]
            for name in entry["stems"]:
                path = verified_member(
                    [data / "aam-worker/stems", data / "aam/stems"], name, stems[name]
                )
                files.append(path)
                audio, stem_rate = sf.read(path, frames=len(mix), always_2d=True)
                if audio.shape != mix.shape or stem_rate != rate:
                    raise ValueError(f"Misaligned member {path}")
                family = "drums" if "Drums" in name else "bass" if "Bass" in name else "other"
                parts[family] += audio
            # The published mix is independently processed, not the plain stem sum.
            # Rebuild the multi-stem input with one shared gain, preserving all source ratios.
            summed = sum(parts.values(), np.zeros_like(mix))
            residual_db = 10 * np.log10(max(np.mean((mix - summed) ** 2), 1e-15) / np.mean(mix**2))
            peak = max(float(np.max(np.abs(a))) for a in (summed, *parts.values()))
            gain = min(1.0, 0.98 / max(peak, 1e-12))
            folder = experiment / "aam-excerpts" / track
            folder.mkdir(parents=True, exist_ok=True)
            for name, value in {
                "mix": summed * gain,
                "published": mix,
                **{k: v * gain for k, v in parts.items()},
            }.items():
                sf.write(folder / f"{name}.wav", value, rate, subtype="FLOAT")
            annotation_name = f"{track}_beatinfo.arff"
            annotation = annotations.read(annotation_name)
            labels = beat_chords(annotation.decode("utf-8"), len(mix) / rate)
            annotation_path = folder / annotation_name
            annotation_path.write_bytes(annotation)
            record = {
                "id": f"aam-{track}",
                "split": split,
                "group": track,
                "role": "band",
                "steps_per_beat": 4,
                "reference": labels,
                "annotation": str(annotation_path),
                "annotation_sha256": digest(annotation_path),
            }
            stem_paths = {k: str(folder / f"{k}.wav") for k in parts}
            auto_file, dsp_file = folder / "mix.wav", folder / "published.wav"
            rows_auto.append(
                {
                    **record,
                    "backend": "auto",
                    "audio": str(auto_file),
                    "audio_sha256": digest(auto_file),
                    "stems": stem_paths,
                    "stem_sha256": {k: digest(Path(v)) for k, v in stem_paths.items()},
                }
            )
            rows_dsp.append(
                {
                    **record,
                    "backend": "dsp",
                    "audio": str(dsp_file),
                    "audio_sha256": digest(dsp_file),
                }
            )
            checks.append(
                {
                    "id": track,
                    "residual_db": float(residual_db),
                    "gain": gain,
                    "source": SOURCE,
                    "members": {str(p): digest(p) for p in files},
                }
            )
    write(experiment / f"aam-{split}-manifest.json", rows_auto)
    write(experiment / f"aam-{split}-dsp-manifest.json", rows_dsp)
    write(experiment / f"aam-{split}-provenance.json", checks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--split", choices=("tune", "test"), required=True)
    args = parser.parse_args()
    if args.split == "test":
        from research.chord_round2 import verify_frozen

        verify_frozen(args.experiment)
    prepare(args.experiment, args.split)


if __name__ == "__main__":
    main()
