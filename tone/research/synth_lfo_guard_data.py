"""Prepare the independent second-round LFO challenge without reading prior scores."""

import argparse
import json
import random
import struct
from pathlib import Path

from minifreak_lab._file_hash import sha
from research.synth_lfo_data import audit, build
from research.synth_search_data import dump, prepare
from research.synth_stem_holdout import audit_cache, select_paths
from research.synth_tone_eval import _vlq

SEED = 2026120427
COUNTS = {"tune": (8, 8), "test": (16, 8)}
TOTAL = sum(sum(counts) for counts in COUNTS.values())
PRIOR = ("synth-tone", "minifreak-match", "synth-search", "synth-lfo")
TRACKS = ("Track01905", "Track02040")


def select(root: Path, prior: Path) -> None:
    selection = root / "identity"
    if not selection.exists():
        select_paths([prior / name for name in PRIOR], selection, total=TOTAL)
    if not (selection / "external-cache-state-audit.json").exists():
        audit_cache(
            selection,
            Path("/Volumes/external/music/minifreak/stem-match-cache-20261123"),
            prior / "synth-tone/cached/verified-artifacts.json",
        )
    sources = json.loads((selection / "selection.json").read_text())["sources"]
    if len(sources) != TOTAL:
        raise ValueError("Incorrect independent source count")
    random.Random(SEED).shuffle(sources)
    labels = [
        (split, group, index)
        for split, (positive, negative) in COUNTS.items()
        for group, count in (("lfo", positive), ("none", negative))
        for index in range(count)
    ]
    dump(
        root / "split.json",
        {
            "selection_sha256": sha(selection / "selection.json"),
            "seed": SEED,
            "sources": [
                {**source, "id": f"{i:02}", "split": split, "group": group,
                 "recipe_index": index + (16 if split == "test" else 0)}
                for i, (source, (split, group, index)) in enumerate(zip(sources, labels, strict=True))
            ],
        },
    )
    # New four-second A3 and E4 holds. The same controlled MIDI is used in both splits.
    track = bytearray()
    previous = 0
    for start, stop, note in ((48, 3888, 57), (4128, 7968, 64)):
        for tick, message in ((start, bytes((144, note, 92))), (stop, bytes((128, note, 0)))):
            track.extend(_vlq(tick - previous) + message)
            previous = tick
    track.extend(b"\x00\xff\x2f\x00")
    (root / "performance.mid").write_bytes(
        b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
        + b"MTrk" + struct.pack(">I", len(track)) + track
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--stage", choices=("select", "render", "prepare"), required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "select":
        select(args.root, args.prior)
    elif args.stage == "render":
        build(args.root, args.shard, args.shards, seed=SEED)
    else:
        audit(args.root)
        prepare(args.root, args.prior, tracks=TRACKS, seed=SEED)


if __name__ == "__main__":
    main()
