"""Evaluate the real separated/transcribed path without claiming residual line identity."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from arrangement.allocation import arrange
from arrangement.domain import Record
from arrangement.playability import source_family
from research.arrangement_cover.evaluate import (
    CORE,
    COVER,
    match_count,
    metrics,
    midi_source,
    physical_attacks,
    playability_violations,
)


def family_of(phrase: Record) -> str:
    family = source_family(phrase.get("source_instrument", phrase.get("instrument"))) or "unknown"
    if family == "vocals" and phrase.get("base_role", phrase["role"]) == "backing":
        return "backing"
    return {"lead guitar": "guitar", "rhythm guitar": "guitar", "synth lead": "synth"}.get(
        family, family
    )


def source_reference(source: Record) -> list[Record]:
    """Analysis-source fidelity only, not independent ground truth."""
    ref = []
    for phrase in source["phrases"]:
        cells = phrase["cells"] or []
        holds = phrase.get("continuations") or [[] for _ in cells]
        for i, (cell, held) in enumerate(zip(cells, holds)):
            for pitch in set(cell) - set(held):
                ref.append(
                    {
                        "line": phrase["instrument"],
                        "family": family_of(phrase),
                        "pitch": pitch,
                        "onset": source["timeline"][phrase["bar"] - 1]["cell_starts"][i],
                        "step": (phrase["bar"] - 1) * 16 + i,
                    }
                )
    return ref


def pooled_metrics(source: Record, profile: Record, rows: list[Record], midi: Record) -> Record:
    """Match residual-attributed output to pooled non-band MIDI pitch classes at 50 ms.

    A separator's 'other' layer lacks independent string/brass/etc. track identities.
    Do not count unrelated core notes or award one estimate to multiple references.
    """
    ref: dict[tuple[str, int], list[float]] = defaultdict(list)
    est: dict[tuple[str, int], list[float]] = defaultdict(list)
    for n in midi["reference"]:
        group = "core" if n["family"] in CORE else "nonband"
        key_pitch = n["pitch"] if group == "core" else n["pitch"] % 12
        ref[group, key_pitch].append(n["onset"])

    attacks = physical_attacks(source, profile, rows)
    starts = [0]
    for bar in source["timeline"]:
        starts.append(starts[-1] + len(bar["cell_starts"]))
    for row in rows:
        if row["status"] != "assigned":
            continue
        family = family_of(row)
        group = "core" if family in CORE else "nonband"
        if group == "nonband" and row["instrument"] not in COVER:
            continue
        for i, (cell, held) in enumerate(zip(row["cells"], row["continuations"])):
            for pitch in set(cell) - set(held):
                if (row["player"], starts[row["bar"] - 1] + i, pitch) not in attacks:
                    continue
                key_pitch = pitch if group == "core" else pitch % 12
                est[group, key_pitch].append(source["timeline"][row["bar"] - 1]["cell_starts"][i])
    output = {}
    for group in ("core", "nonband"):
        r = sum(len(v) for (g, _), v in ref.items() if g == group)
        e = sum(len(v) for (g, _), v in est.items() if g == group)
        m = sum(match_count(v, est[key], 0.05) for key, v in ref.items() if key[0] == group)
        output[group] = {"reference": r, "estimated": e, "50ms_matches": m}
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--midi", type=Path)
    args = parser.parse_args()
    source = json.loads(args.analysis.read_text())
    profile = json.loads(args.profile.read_text())
    rows = arrange(source, profile)
    proxy = {**source, "reference": source_reference(source)}
    result = {
        "analysis": str(args.analysis),
        "proxy_metrics": metrics(proxy, rows, profile),
        "violations": playability_violations(source, profile, rows),
        "decisions": rows,
    }
    if args.midi:
        midi = midi_source(args.midi)
        if midi is None:
            raise ValueError("MIDI does not meet frozen selection criteria")
        result["ground_truth_pooled"] = pooled_metrics(source, profile, rows, midi)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "decisions"}, indent=2))


if __name__ == "__main__":
    main()
