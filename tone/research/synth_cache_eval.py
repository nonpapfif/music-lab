"""Prepare a new separation benchmark from non-holdout song matching cache receipts."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from minifreak_lab._file_hash import sha
from minifreak_lab.match_features import read_wav
from minifreak_lab.match_render import write_raw_wav
from minifreak_lab.presets import catalog
from research.synth_tone_eval import labeled_category

RATE = 48000


def prepare(cache: Path, cases: list[Path], backing: dict[str, Path], output: Path) -> None:
    """Only accept cache entries whose matching phrase and artifact hashes verify."""
    output.mkdir(parents=True, exist_ok=True)
    rows = {}
    for path in sorted(cache.glob("*/*/entry.json")):
        record = json.loads(path.read_text())
        record["entry"] = str(path)
        record["entry_sha256"] = sha(path)
        if (
            sha(path.parent / "raw.wav") != record["wav_sha256"]
            or sha(path.parent / "rendered.vstpreset") != record["preset_sha256"]
        ):
            raise ValueError(f"Cache artifact hash mismatch: {path}")
        rows[path.parent.name] = record
    labels = {row["file_path"]: labeled_category(row) for row in catalog()}
    groups: list[dict[str, Any]] = []
    for case in cases:
        manifest = json.loads((case / "match/manifest.json").read_text())
        midi = case / "phrase.mid"
        digest = sha(midi)
        split = "test" if case.name.startswith("big-void") or case.name == "intro" else "tune"
        factory: list[dict[str, Any]] = []
        for row in manifest["factory_candidates"]:
            if row["status"] != "ranked":
                continue
            entry = rows[row["cache_key"]]
            if entry["inputs"]["midi_sha256"] != digest:
                raise ValueError("Factory phrase hash mismatch")
            factory.append(
                {
                    "key": row["cache_key"],
                    "name": row["name"],
                    "source": row["source"],
                    "label": labels.get(row["source"], "other"),
                    "entry": entry,
                }
            )
        by_source = {
            identity: value
            for value in factory
            for identity in (
                value["entry"]["preset_sha256"],
                value["entry"]["inputs"]["preset_sha256"],
            )
        }
        queries: list[dict[str, Any]] = []
        for key, entry in rows.items():
            if entry["inputs"]["midi_sha256"] != digest or not entry["inputs"]["edits"]:
                continue
            base = by_source.get(entry["inputs"]["preset_sha256"])
            if base is not None:
                queries.append({"key": key, "target": base["key"], "entry": entry})
        group: dict[str, Any] = {
            "name": case.name,
            "split": split,
            "midi": str(midi),
            "midi_sha256": digest,
            "factory": factory,
            "edits": queries,
        }
        groups.append(group)

    for split in ("tune", "test"):
        bed_files = sorted(backing[split].glob("*.flac"))
        beds = []
        for file in bed_files:
            signal, _ = read_wav(file, RATE)
            beds.append(signal)
        bed = sum(beds)
        if not isinstance(bed, np.ndarray):
            raise ValueError("Missing accompaniment")
        clips, manifest_rows = [], []
        offset = 0
        for group in groups:
            if group["split"] != split:
                continue
            # Select all unedited bases; take two deterministic edited clips per phrase.
            queries = [
                {"key": value["key"], "target": value["key"], "entry": value["entry"]}
                for value in group["factory"]
            ]
            queries.extend(sorted(group["edits"], key=lambda item: item["key"])[:2])
            for query in queries:
                entry = query["entry"]
                wav = Path(entry["entry"]).parent / "raw.wav"
                if sha(wav) != entry["wav_sha256"]:
                    raise ValueError("Cached WAV hash mismatch")
                audio, rate = read_wav(wav)
                if rate != RATE or audio.shape[0] != 2:
                    raise ValueError("Unexpected cached render format")
                count = audio.shape[1]
                start = int(query["key"][:8], 16) % (bed.shape[1] - count)
                accompaniment = bed[:, start : start + count]
                rms = float(np.sqrt(np.mean(audio**2)))
                noise_rms = float(np.sqrt(np.mean(accompaniment**2)))
                # Equal RMS before separation; avoid clipping without changing mix ratio.
                mixing = accompaniment * (rms / max(noise_rms, 1e-9))
                mixed = audio + mixing
                gain = min(1, 0.9 / float(np.max(np.abs(mixed))))
                clips.append((mixed * gain).astype(np.float32))
                clips.append(np.zeros((2, RATE), dtype=np.float32))
                manifest_rows.append(
                    {
                        "group": group["name"],
                        "key": query["key"],
                        "target": query["target"],
                        "offset": offset,
                        "count": count,
                        "bed_offset": start,
                        "gain": gain,
                        "source_wav": str(wav),
                    }
                )
                offset += count + RATE
        path = output / f"{split}-mix.wav"
        write_raw_wav(path, np.concatenate(clips, axis=1), RATE)
        (output / f"{split}-mix.json").write_text(
            json.dumps(
                {
                    "mix_sha256": sha(path),
                    "files": {str(p): sha(p) for p in bed_files},
                    "segments": manifest_rows,
                },
                indent=2,
            )
        )
        print(split, len(manifest_rows), offset / RATE, flush=True)
    (output / "groups.json").write_text(json.dumps(groups, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", type=Path, nargs="+", required=True)
    parser.add_argument("--tune-bed", type=Path, required=True)
    parser.add_argument("--test-bed", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.cache, args.cases, {"tune": args.tune_bed, "test": args.test_bed}, args.output)
