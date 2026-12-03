"""Inspect the locked key method on versioned, hash-verified recordings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.features import _key
from acoustic.key_estimation import NAMES, KeyEvidence, collect_evidence, key_frames
from acoustic.media import decode
from research.key_accuracy import baseline_notes, digest, evidence_record, predict, write

Record = dict[str, Any]


def summarize(evidence: KeyEvidence, config: Record, local: list[Record]) -> Record:
    key, ranks = predict({"evidence": evidence_record(evidence), "local": local}, config)
    pcs = sorted(zip(NAMES, evidence.bass.tolist()), key=lambda r: -r[1])[:5]
    chords = sorted(
        zip([n for n in NAMES] + [n + "m" for n in NAMES], evidence.chords.tolist()),
        key=lambda r: -r[1],
    )[:5]
    return {
        "key": key,
        "ranks": ranks,
        "bass_pc_weights": pcs,
        "triad_weights": chords,
        "evidence": evidence_record(evidence),
    }


def analyze(item: Record, config: Record) -> Record:
    audio = Path(item["audio"])
    actual = digest(audio)
    if actual != item["sha256"]:
        raise ValueError(f"Song source hash does not match note: {audio}")
    x = decode(audio)
    mix = key_frames(x)
    notes = baseline_notes(x, "mix", None)
    intervals = [
        (float(start), float(min(start + 12, mix.duration)))
        for start in np.arange(0, mix.duration - 2, 12)
    ]
    local = [
        evidence_record(collect_evidence(mix, start=start, end=end)) for start, end in intervals
    ]
    result: Record = {
        "item": item,
        "config": config,
        "baseline": _key(notes),
        "mix": summarize(collect_evidence(mix, notes), config, local),
        "local": [
            {
                "start": start,
                "end": end,
                **summarize(collect_evidence(mix, start=start, end=end), config, []),
            }
            for start, end in intervals
        ],
        "stems": {},
    }
    for name, filename in item.get("stems", {}).items():
        path = Path(filename)
        stem = decode(path)
        if abs(len(stem) - len(x)) > 0.10 * 22050:
            raise ValueError(f"Stem duration mismatch: {path}")
        stem_frames = key_frames(stem)
        evidence = collect_evidence(stem_frames)
        result["stems"][name] = {
            "path": str(path),
            "sha256": digest(path),
            **summarize(evidence, config, []),
        }
        if name == "bass":
            mixed = collect_evidence(mix, notes)
            combined = KeyEvidence(
                mixed.chroma,
                evidence.chroma,
                mixed.chords,
                mixed.notes,
                mixed.strength,
                mixed.duration,
            )
            result["mix_with_bass_stem"] = summarize(combined, config, local)
            for segment in result["local"]:
                a, b = segment["start"], segment["end"]
                e = collect_evidence(mix, start=a, end=b)
                bass = collect_evidence(stem_frames, start=a, end=b)
                combined = KeyEvidence(
                    e.chroma, bass.chroma, e.chords, e.notes, e.strength, e.duration
                )
                segment["with_bass_stem"] = summarize(combined, config, [])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("locked", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.locked.read_text())["primary"]
    for item in json.loads(args.manifest.read_text()):
        print(item["id"], flush=True)
        write(args.output / (item["id"] + ".json"), analyze(item, config))


if __name__ == "__main__":
    main()
