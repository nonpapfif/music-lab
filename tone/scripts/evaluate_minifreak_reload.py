"""Measure real MiniFreak V reload variation and deliberate preset-volume edits.

Run from tone/ with the locked environment. All generated files live in --output.
The sample is selected before rendering, deduplicating exact preset settings.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path
from statistics import fmean, median
from typing import Any
from zipfile import BadZipFile

import numpy as np

from minifreak_lab._file_hash import sha
from minifreak_lab.match_features import CLIP_PEAK, PhraseFeatures, distance, measure
from minifreak_lab.match_render import (
    MiniFreakRenderer,
    RenderConfig,
    RenderedPhrase,
    write_raw_wav,
)
from minifreak_lab.presets import read_preset

TUNING_NAMES = frozenset({
    "Nioukoto", "Daft Lead", "Chapel Organ", "Celestial", "Ekol", "Gmeq",
    "Lo-bell", "Post", "Super 2000",
})
COUNT = 5
VOLUME_STEPS = 28


def select_paths(root: Path, limit: int, seed: int) -> list[Path]:
    """Select an independent sample, stratified by factory vs other archived files."""
    seen: set[tuple[tuple[str, float], ...]] = set()
    factory: list[Path] = []
    other: list[Path] = []
    for path in sorted(root.rglob("*.vstpreset")):
        state = read_preset(path)
        key = tuple(sorted(state.values.items()))
        if state.name in TUNING_NAMES or key in seen:
            continue
        seen.add(key)
        cohort = factory if "factory-audit-2026-11-09" in path.parts else other
        cohort.append(path)
    rng = random.Random(seed)
    rng.shuffle(factory)
    rng.shuffle(other)
    if limit >= len(factory) + len(other):
        return factory + other
    n_other = min(len(other), round(limit * len(other) / (len(factory) + len(other))))
    n_factory = min(len(factory), limit - n_other)
    return factory[:n_factory] + other[:limit - n_factory]


def volume_edit(current: float) -> float:
    # MiniFreak V 5.1.2 uses the V3.9.0 volume table, -12 to +16 dB in 1 dB steps.
    index = round(current * VOLUME_STEPS)
    return (index - 6 if index >= 6 else index + 6) / VOLUME_STEPS


def dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def measure_take(
    rendered: RenderedPhrase, renderer: MiniFreakRenderer, path: Path,
) -> tuple[dict[str, Any], PhraseFeatures]:
    phrase = renderer.midi_info
    assert phrase is not None
    frames = round((phrase.duration_seconds + renderer.config.tail_seconds) * rendered.sample_rate)
    audio = rendered.audio[:, :frames]
    if audio.shape[1] < frames:
        audio = np.pad(audio, ((0, 0), (0, frames - audio.shape[1])))
    feat = measure(audio, rendered.sample_rate, phrase.note_spans)
    write_raw_wav(path, rendered.audio, rendered.sample_rate)
    start, stop = phrase.note_spans[0][0], phrase.note_spans[-1][1]
    rate = rendered.sample_rate
    onset, offset = round(start * rate), round(stop * rate)
    power = np.square(audio, dtype=np.float64).mean(axis=0)

    def level(segment: np.ndarray[Any, Any]) -> float | None:
        average = float(segment.mean()) if segment.size else 0.0
        return 10 * math.log10(average) if average > 0 else None

    peak = float(np.max(np.abs(rendered.audio)))
    return {
        "file": path.name,
        "sha256": sha(path),
        "rms_db": 20 * math.log10(feat.rms),
        "note_window_db": level(power[onset:offset]),
        "tail_db": level(power[offset:]),
        "initial_silence_db": level(power[:onset]),
        "raw_peak": peak,
        "usable": feat.status == "ok" and peak < CLIP_PEAK,
        "tail_censored": feat.tail_censored,
        "readback": rendered.raw_readback,
    }, feat


def compare(before: list[PhraseFeatures], after: list[PhraseFeatures]) -> dict[str, float]:
    within = (
        fmean(distance(a, b)["score"] for a, b in combinations(before, 2))
        + fmean(distance(a, b)["score"] for a, b in combinations(after, 2))
    ) / 2
    gap = fmean(distance(a, b)["score"] for a in before for b in after) - within
    return {"gap": gap, "limit": max(0.005, 0.5 * within)}


def collect_one(
    source: Path, midi: Path, folder: Path, tail_seconds: float,
) -> dict[str, Any]:
    started = time.monotonic()
    folder.mkdir(parents=True)
    local = folder / "source.vstpreset"
    shutil.copyfile(source, local)
    result: dict[str, Any] = {
        "source": str(source), "source_sha256": sha(local), "name": read_preset(local).name,
        "groups": {}, "comparisons": {},
    }
    failure_types = (BadZipFile, OSError, RuntimeError, ValueError)
    with MiniFreakRenderer(None, midi, RenderConfig(tail_seconds=tail_seconds)) as renderer:
        result["plugin_identity"] = renderer.plugin_identity
        features: dict[str, list[PhraseFeatures]] = {}
        expected: dict[str, float] = {}

        def group(label: str, path: Path, candidate: bool) -> None:
            nonlocal expected
            rows: list[dict[str, Any]] = []
            result["groups"][label] = rows
            features[label] = []
            for take in range(COUNT):
                try:
                    render = (
                        renderer.render_candidate(path) if candidate else renderer.render(path)
                    )
                    if label == "before" and take == 0:
                        (folder / "unchanged.vstpreset").write_bytes(render.preset_state)
                        expected = render.raw_readback
                    row, feat = measure_take(render, renderer, folder / f"{label}-{take}.wav")
                    row["state_mismatches"] = [
                        k for k in sorted(expected.keys() | render.raw_readback.keys())
                        if k not in expected or k not in render.raw_readback
                        or not math.isclose(expected[k], render.raw_readback[k], abs_tol=0.0002)
                    ]
                    rows.append(row)
                    features[label].append(feat)
                except failure_types as exc:
                    rows.append({"error": f"{type(exc).__name__}: {exc}"})
            # Do not score partially measured, clipped or silent groups.
            if label != "before" and all(
                len(result["groups"][key]) == COUNT
                and all(row.get("usable") for row in result["groups"][key])
                for key in ("before", label)
            ):
                result["comparisons"][label] = compare(features["before"], features[label])

        group("before", local, True)
        saved = folder / "unchanged.vstpreset"
        if saved.exists():
            group("same", saved, False)
            try:
                current = expected["Preset_Volume"]
                changed = volume_edit(current)
                result["edit"] = {"Preset_Volume": [current, changed]}
                target = folder / "volume.vstpreset"
                renderer.export_preset(saved, {"Preset_Volume": changed}, target)
                result["changed_sha256"] = sha(target)
                group("volume", target, False)
            except failure_types as exc:
                result["edit_error"] = f"{type(exc).__name__}: {exc}"
    result["seconds"] = time.monotonic() - started
    dump(folder / "receipt.json", result)
    return result


def baseline_rms(before: list[float], after: list[float]) -> bool:
    """Return whether the original cb6621b RMS check passes a complete group."""
    spreads = [
        abs(a - b) for group in (before, after) for a, b in combinations(group, 2)
    ]
    center = median(before)
    limit = max(0.1, 1.25 * max(spreads))
    shift_limit = max(0.1, 3 * median(spreads))
    return (
        abs(median(after) - center) <= shift_limit
        and all(abs(db - center) <= limit for db in after)
    )


def proposed_rms(before: list[float], after: list[float]) -> bool:
    """Evaluate the candidate robust cross-minus-within group RMS rule."""
    spreads = [
        abs(a - b) for group in (before, after) for a, b in combinations(group, 2)
    ]
    center = median(before)
    limit = max(0.1, 1.25 * max(spreads))
    within = fmean(spreads)
    gap = fmean(abs(a - b) for a in before for b in after) - within
    gap_limit = max(0.1, min(1.25 * within, 3 * median(spreads)))
    return gap <= gap_limit and all(abs(db - center) <= limit for db in after)


def partition_rates(
    levels: list[float], rule: Callable[[list[float], list[float]], bool],
) -> dict[str, float]:
    """Sensitivity analysis only: all relabelings of ten measured unchanged takes."""
    scores = {"false_failure": 0, "miss_3db": 0, "miss_6db": 0, "miss_one_6db": 0}
    partitions = 0
    for indices in combinations(range(len(levels)), COUNT):
        before = [levels[i] for i in indices]
        after = [levels[i] for i in range(len(levels)) if i not in indices]
        scores["false_failure"] += not rule(before, after)
        scores["miss_3db"] += rule(before, [v - 3 for v in after])
        scores["miss_6db"] += rule(before, [v - 6 for v in after])
        scores["miss_one_6db"] += rule(before, [*after[:-1], after[-1] - 6])
        partitions += 1
    return {name: count / partitions for name, count in scores.items()}


def aggregate(receipts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep matched per-preset ordered measurements and resampling sensitivity."""
    result = []
    rules = {"baseline": baseline_rms, "proposed": proposed_rms}
    for receipt in receipts:
        row: dict[str, Any] = {
            "name": receipt["name"], "source": receipt["source"],
            "source_sha256": receipt["source_sha256"],
            "comparisons": receipt["comparisons"],
            "edit": receipt.get("edit"), "edit_error": receipt.get("edit_error"),
        }
        groups = receipt["groups"]
        for label, takes in groups.items():
            row[label] = {
                "usable": len(takes) == COUNT and all(t.get("usable") for t in takes),
                "state_mismatches": sorted({
                    k for t in takes for k in t.get("state_mismatches", [])
                }),
                "errors": [
                    t.get("error", "clipped or silent") for t in takes if not t.get("usable")
                ],
                "rms_db": [t["rms_db"] for t in takes if "rms_db" in t],
            }
            for window in ("rms_db", "note_window_db", "tail_db"):
                values = [t[window] for t in takes if t.get(window) is not None]
                row[label][window + "_spread"] = max(values) - min(values) if values else None
        before = row["before"]["rms_db"]
        for label in ("same", "volume"):
            if label not in row or label not in receipt["comparisons"]:
                continue
            after = row[label]["rms_db"]
            # Exclude unexpected state drift from the unchanged-labeled acoustic trials.
            if label == "same" and (
                row["before"]["state_mismatches"] or row["same"]["state_mismatches"]
            ):
                continue
            row[label]["median_shift_db"] = median(after) - median(before)
            row[label]["rms_pass"] = {name: rule(before, after) for name, rule in rules.items()}
            row[label]["timbre_pass"] = (
                receipt["comparisons"][label]["gap"] <= receipt["comparisons"][label]["limit"]
            )
            if label == "same":
                row[label]["partitions"] = {
                    name: partition_rates(before + after, rule) for name, rule in rules.items()
                }
        result.append(row)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("presets", type=Path, help="Root containing saved VST presets")
    parser.add_argument("midi", type=Path)
    parser.add_argument("output", type=Path, help="New experiment directory")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--tail-seconds", type=float, default=1.0)
    parser.add_argument("--explicit", type=Path, nargs="+", help="Explicit tuning presets")
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    if args.metrics_only:
        receipts = [
            json.loads(path.read_text()) for path in sorted(args.output.glob("*/receipt.json"))
        ]
        print(json.dumps(aggregate(receipts), indent=2, allow_nan=False))
        return
    paths = args.explicit or select_paths(args.presets, args.limit, args.seed)
    args.output.mkdir(parents=True)
    dump(args.output / "selection.json", {
        "midi": str(args.midi), "midi_sha256": sha(args.midi),
        "seed": args.seed, "tail_seconds": args.tail_seconds,
        "presets": [{"source": str(p), "sha256": sha(p)} for p in paths],
    })
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(collect_one, path, args.midi, args.output / f"{i:03}", args.tail_seconds): i
            for i, path in enumerate(paths)
        }
        for job in as_completed(jobs):
            index = jobs[job]
            result = job.result()
            print(f"{index:03} {result['name']}: {result['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
