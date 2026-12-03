"""Protocol-window evaluation for the Oslo guitar action recordings."""

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from research.guitar_technique import load, summarize

Record = dict[str, Any]


def protocol_windows(item: Record, kind: str) -> list[tuple[float, float]]:
    """The publisher describes six 4-bar actions separated by two-bar rests.

    160 logged beats include a sixteen-beat pre-roll. Do not fabricate
    exact onset/offset stamps within these protocol windows.
    """
    beats = item["beats"]
    if len(beats) != 160 or not np.allclose(np.diff(beats), 0.8586, atol=0.02):
        return []
    task = item["task"].split("_")[0]
    if task == "bending" and kind == "bend":
        take_indices = range(6)
    elif task == "on-off" and kind in ("hammer_on", "pull_off"):
        take_indices = range(0, 6, 2) if kind == "hammer_on" else range(1, 6, 2)
    else:
        return []
    return [(beats[16 + i * 24] - 0.4, beats[16 + i * 24 + 16]) for i in take_indices]


def window_count(item: Record, marks: list[Record], kind: str) -> Record:
    windows = protocol_windows(item, kind)
    starts = [m["start"] for m in marks if m["kind"] == kind]
    tp = sum(any(a <= t < b for t in starts) for a, b in windows)
    return {"tp": tp, "fp": len(starts) - tp, "fn": len(windows) - tp, "seconds": item["seconds"]}


def legato(f: Record, kind: str, p: Record) -> bool:
    sign = 1 if kind == "hammer_on" else -1
    return bool(
        1 <= sign * f["previous_gap"] <= 4
        and abs(f["previous_end_gap"]) <= p["gap"]
        and abs(f["initial"]) <= p["anchor"]
        and f["range"] <= p["range"]
        and f["periodicity"] >= p["periodicity"]
        and f["attack"] <= p["attack"]
        and f["attack_bright"] <= p["bright"]
        and f["duration"] >= p["duration"]
    )


def tune(oslo: list[Record], negatives: list[Record], step: bool = False) -> Record:
    result = {}
    names = ["gap", "anchor", "range", "periodicity", "attack", "bright", "duration"]
    if step:
        names.extend(("step_anchor", "step_energy", "step_speed"))
    for kind in ("hammer_on", "pull_off"):
        best: Record = {"policy": None, "rank": [-1, -1]}
        unconstrained: Record = {"policy": None, "rank": [-1, -1]}
        items = oslo + negatives
        windows = [protocol_windows(i, kind) if "beats" in i else [] for i in items]
        x = np.array(
            [
                [
                    row["values"][k]
                    for k in (
                        "previous_gap",
                        "previous_end_gap",
                        "initial",
                        "range",
                        "periodicity",
                        "attack",
                        "attack_bright",
                        "duration",
                    )
                ]
                for i in items
                for row in i["motion"]
            ]
        )
        step_matrix = np.array(
            [
                [
                    row["values"].get(k, default)
                    for k, default in (
                        ("step_anchor", 10.0),
                        ("step_energy", -70.0),
                        ("step_speed", 0.0),
                    )
                ]
                for i in items
                for row in i["motion"]
            ]
        )
        ids = np.array([j for j, i in enumerate(items) for row in i["motion"]])
        # Pair one mark per annotated protocol window; repeats count as extra.
        refs = []
        start = 0
        for i, w in zip(items, windows):
            for a, b in w:
                refs.append(
                    np.array(
                        [
                            start + j
                            for j, r in enumerate(i["motion"])
                            if a <= r["note"]["start"] < b
                        ],
                        dtype=int,
                    )
                )
            start += len(i["motion"])
        mask = (x[:, 0] * (1 if kind == "hammer_on" else -1) >= 1) & (abs(x[:, 0]) <= 4)
        neg = ids >= len(oslo)
        seconds = sum(i["seconds"] for i in oslo)
        neg_seconds = sum(i["seconds"] for i in negatives)
        for vals in itertools.product(
            (0.02, 0.04, 0.06) if not step else (0.04, 0.06),
            (0.15, 0.3, 0.5) if not step else (0.3, 0.5),
            (0.15, 0.3, 0.6),
            (0.95, 0.98, 0.99) if not step else (0.98, 0.99),
            (-1.0, 1.0, 3.0, 6.0) if not step else (1.0, 3.0),
            (0.5, 2.0, 4.0, 8.0) if not step else (2.0, 4.0, 8.0),
            (0.09, 0.15, 0.25) if not step else (0.15, 0.25),
            *(((0.2, 0.4, 0.6), (-12.0, -6.0), (0.25, 0.45, 0.65)) if step else ()),
        ):
            gap, anchor, extent, periodic, attack, bright, duration = vals[:7]
            keep = (
                mask
                & (abs(x[:, 1]) <= gap)
                & (abs(x[:, 2]) <= anchor)
                & (x[:, 3] <= extent)
                & (x[:, 4] >= periodic)
                & (x[:, 5] <= attack)
                & (x[:, 6] <= bright)
                & (x[:, 7] >= duration)
            )
            if step:
                keep &= (
                    (step_matrix[:, 0] <= vals[7])
                    & (step_matrix[:, 1] >= vals[8])
                    & (step_matrix[:, 2] >= vals[9])
                )
            tp = sum(bool(np.any(keep[ref])) for ref in refs)
            fp = int(np.sum(keep & ~neg)) - tp
            fn = len(refs) - tp
            normal_fp = int(np.sum(keep & neg))
            m = summarize([{"tp": tp, "fp": fp, "fn": fn, "seconds": seconds}])
            fpm = normal_fp / (neg_seconds / 60)
            rank = [m["f1"], -fpm]
            entry = {
                "policy": dict(zip(names, vals)),
                "rank": rank,
                "metrics": m,
                "negative_fp": normal_fp,
                "negative_fp_per_min": fpm,
            }
            if rank > unconstrained["rank"]:
                unconstrained = entry
            if m["precision"] >= 0.90 and fpm <= 0.5 and rank > best["rank"]:
                best = entry
        result[kind] = {"selected": best, "unconstrained": unconstrained}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("oslo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("negatives", type=Path, nargs="+")
    parser.add_argument("--step", action="store_true")
    a = parser.parse_args()
    results = tune(load(a.oslo), [i for p in a.negatives for i in load(p)], a.step)
    a.output.write_text(json.dumps(results, indent=2) + "\n")
