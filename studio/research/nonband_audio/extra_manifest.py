"""Bind newly rendered family outputs to immutable benchmark input identities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf

from acoustic.file_identity import file_sha256
from research.nonband_audio.separate import TARGETS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("validation", "test", "both"), required=True)
    args = parser.parse_args()
    document = json.loads(args.manifest.read_text())
    rows = [r for r in document["tracks"] if args.split in ("both", r["split"])]
    for row in rows:
        folder = args.output / "extra" / row["track"]
        job = json.loads((folder / "job.json").read_text())
        receipt = json.loads((folder / "raw-manifest.json").read_text())
        if job["input_sha256"] != row["mixture_sha256"] or receipt["status"] != "complete":
            raise ValueError(f"Unverified family output: {folder}")
        hashes = {}
        for target in TARGETS:
            path = folder / f"{target}.wav"
            info = sf.info(path)
            if info.frames != round(row["duration"] * 44100) or info.samplerate != 44100:
                raise ValueError(f"Family output sample clock differs: {path}")
            key = f"mega-{target}"
            row["separation"][key] = str(path)
            hashes[key] = file_sha256(path)
        row["separation_sha256"].update(hashes)
        row["extra_model_sha256"] = job["model_sha256"]
    with (args.output / f"expanded-{args.split}.json").open("x") as f:
        json.dump(
            {**document, "tracks": rows, "frozen_manifest_sha256": file_sha256(args.manifest)},
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
