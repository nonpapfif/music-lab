"""Tune, freeze and test the LFO modulation stage on separated MiniFreak references."""

import argparse
import concurrent.futures
import json
import math
import shutil
from collections.abc import Mapping
from pathlib import Path
from statistics import median
from typing import Any

from minifreak_lab._file_hash import sha
from minifreak_lab.match_features import (
    Audio,
    PhraseFeatures,
    measure,
    read_wav,
)
from minifreak_lab.match_modulation import (
    lfo_route_keys,
    measure_modulation,
    modulation_distance,
    rate_hz,
)
from minifreak_lab.match_refine import refine, usable_features
from minifreak_lab.match_render import MiniFreakRenderer, PatchInspection, RenderConfig
from minifreak_lab.matcher import Candidate, RenderCache, _evaluate
from research.synth_lfo_data import DESTINATIONS, WAVES
from research.synth_search_data import dump
from research.synth_search_eval import build_pairs, independent_measure, paired

Config = tuple[str, int, float]
BUDGET = 72
SECONDARY_BUDGET = 96
LFO_TRIALS = 24
WEIGHTS = (0.5, 1.0)
# Fixed before tuning and independent of the search weight.
EVAL_MODULATION_WEIGHT = 0.5
ABSENT_DEPTH = 0.01
CONTROL = f"adaptive-{BUDGET}"
CODE = {
    name: Path(__file__).parents[1] / f"minifreak_lab/{name}.py"
    for name in ("match_refine", "match_modulation")
}
AUDIO_METRICS = ("clean_balanced", "clean_modaware", "clean_modulation", "separated_balanced")
LFO_METRICS = ("lfo_error", "rate_error", "destination_error", "wave_error", "depth_error")


def adaptive(budget: int) -> Config:
    return f"adaptive-{budget}", budget, 0.0


def candidate(weight: float) -> Config:
    return f"lfo-w{weight}", BUDGET, weight


def code_hashes() -> dict[str, str]:
    return {name: sha(path) for name, path in CODE.items()}


def route_depths(settings: Mapping[str, float]) -> dict[tuple[int, int], float]:
    """Fixed-route depth per (LFO slot, destination column)."""
    return {
        (slot, column): abs(settings.get(key, 0.5) - 0.5) * 2
        for slot in (1, 2)
        for column, key in enumerate(lfo_route_keys(slot)[:4])
    }


def lfo_errors(settings: Mapping[str, float], truth: Mapping[str, Any]) -> dict[str, float]:
    """Slot-agnostic rate, destination, wave and depth errors of the strongest fixed route."""
    depths = route_depths(settings)
    if truth["kind"] != "lfo":
        return {"spurious_depth": max(depths.values())}
    slot, column = max(depths, key=depths.__getitem__)
    depth = depths[slot, column]
    true_depth = float(truth["depth"])
    if depth < ABSENT_DEPTH:
        errors = {"rate_error": 1.0, "destination_error": 1.0, "wave_error": 1.0}
        errors["depth_error"] = true_depth
    else:
        prefix = f"LFO{slot}_"
        ratio = rate_hz(settings[prefix + "Rate"]) / rate_hz(float(truth["rate"]))
        synced = settings.get(prefix + "SyncEn", 0.0) > 0.5
        matches = DESTINATIONS[column] == truth["destination"]
        index = round(settings[prefix + "Wave"] * 8)
        wave = WAVES[index] if 0 <= index < len(WAVES) else None
        errors = {
            "rate_error": 1.0 if synced else min(1.0, abs(math.log2(ratio)) / 2),
            "destination_error": float(not matches),
            "wave_error": float(wave != truth["wave"]),
            "depth_error": abs(depth - true_depth) if matches else true_depth,
        }
    return {**errors, "lfo_error": sum(errors.values()) / len(errors)}


def measure_with_modulation(
    renderer: MiniFreakRenderer,
    path: Path,
    settings: dict[str, float],
    dest: Path,
    prefix: str,
    ref: PhraseFeatures,
    clean: PhraseFeatures,
    clean_audio: Audio,
    clean_rate: int,
) -> dict[str, Any]:
    phrase = renderer.midi_info
    if phrase is None:
        raise ValueError("Expected MIDI performance")
    result = independent_measure(renderer, path, settings, dest, prefix, ref, clean)
    target = measure_modulation(clean_audio, clean_rate, phrase.note_spans)
    for take in result["takes"]:
        audio, rate = read_wav(Path(take["wav"]))
        profile = measure_modulation(audio, rate, phrase.note_spans)
        take["modulation_missing"] = target is None or profile is None
        take["clean_modulation"] = (
            0.0 if target is None or profile is None else modulation_distance(target, profile)
        )
    result["clean_modulation"] = median(t["clean_modulation"] for t in result["takes"])
    result["modulation_missing"] = any(t["modulation_missing"] for t in result["takes"])
    result["clean_modaware"] = (
        result["clean_balanced"] + EVAL_MODULATION_WEIGHT * result["clean_modulation"]
    )
    return result


def evaluate_item(
    root: Path,
    out: Path,
    segment: dict[str, Any],
    ranked: list[tuple[Candidate, PatchInspection]],
    configs: list[Config],
) -> str:
    ident = str(segment["id"])
    baseline, inspection = ranked[0]
    factory = [info for _, info in ranked]
    dataset = json.loads((root / "dataset.json").read_text())
    renderer = MiniFreakRenderer(
        midi_path=root / "performance.mid",
        config=RenderConfig(tail_seconds=dataset["tail_seconds"]),
    )
    phrase = renderer.midi_info
    if renderer.plugin_identity != dataset["plugin"] or phrase is None:
        raise ValueError("Plugin or MIDI identity changed")
    ref_path = Path(segment["reference"])
    if sha(ref_path) != segment["reference_sha256"]:
        raise ValueError("Reference changed")
    waveform, rate = read_wav(ref_path)
    ref = measure(waveform, rate, phrase.note_spans)
    cache = RenderCache(out / "cache", renderer, renderer.config, dataset["midi_sha256"])
    # No target state, clean audio or truth is read until all searches for this item finish.
    found = []
    for name, budget, weight in configs:
        directory = out / name / ident
        if (directory / "result.json").exists():
            continue
        if directory.exists():
            # An unscored search interrupted by a plugin crash restarts from the cache.
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
        before = cache.render_count
        revised, edits, tuning = refine(
            baseline,
            renderer,
            inspection,
            ref,
            budget,
            factory,
            lambda e: _evaluate(cache, baseline.artifacts.preset, e, ref),
            objective="balanced",
            modulation_reference=waveform if weight > 0 else None,
            modulation_weight=weight,
            modulation_trials=LFO_TRIALS if weight > 0 else 0,
        )
        dump(directory / "search.json", tuning)
        found.append((directory, revised, edits, tuning, cache.render_count - before))
    if not found:
        return ident
    target_dir = root / "renders" / ident
    receipt = json.loads((target_dir / "item.json").read_text())
    truth = receipt["takes"]["target"]["truth"]
    clean_audio, clean_rate = read_wav(target_dir / "target.wav")
    clean = usable_features(clean_audio, clean_rate, ref.frame_count, phrase.note_spans)
    common = out / "independent-a" / ident
    if common.exists() and not (common / "result.json").exists():
        shutil.rmtree(common)
    if common.exists():
        actual_a = json.loads((common / "result.json").read_text())
        if actual_a["seed_id"] != baseline.artifacts.key or (
            actual_a["seed_sha256"] != sha(baseline.artifacts.preset)
        ):
            raise ValueError("Shared A render seed changed")
        for take in actual_a["takes"]:
            if sha(Path(take["wav"])) != take["wav_sha256"]:
                raise ValueError("Shared A render changed")
    else:
        common.mkdir(parents=True)
        actual_a = measure_with_modulation(
            renderer,
            baseline.artifacts.preset,
            baseline.artifacts.settings,
            common,
            "A",
            ref,
            clean,
            clean_audio,
            clean_rate,
        )
        actual_a.update(seed_id=baseline.artifacts.key, seed_sha256=sha(baseline.artifacts.preset))
        dump(common / "result.json", actual_a)
    a_lfo = lfo_errors(baseline.artifacts.settings, truth)
    for directory, revised, edits, tuning, renders in found:
        shutil.copyfile(baseline.artifacts.preset, directory / "A.vstpreset")
        shutil.copyfile(revised.artifacts.preset, directory / "B.vstpreset")
        actual_b = actual_a
        error = None
        if edits:
            try:
                actual_b = measure_with_modulation(
                    renderer,
                    revised.artifacts.preset,
                    revised.artifacts.settings,
                    directory,
                    "B",
                    ref,
                    clean,
                    clean_audio,
                    clean_rate,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                # A failed fresh final cannot count as improvement; retain the failed B artifact.
                error = str(exc)
        dump(
            directory / "result.json",
            {
                "id": ident,
                "seed_id": baseline.artifacts.key,
                "group": receipt["group"],
                "destination": truth.get("destination", "none"),
                "retrieval_correct": baseline.artifacts.key == ident,
                "snr_db": segment["snr_db"],
                "a": actual_a,
                "b": actual_b,
                "a_lfo": a_lfo,
                "b_lfo": a_lfo if error else lfo_errors(revised.artifacts.settings, truth),
                "edits": edits,
                "final_validation_error": error,
                "search_reason": tuning["reason"],
                "trial_count": len(tuning["trials"]),
                "modulation_trial_count": sum(
                    str(t.get("stage", "")).startswith("lfo") for t in tuning["trials"]
                ),
                "fresh_search_renders": renders,
                "search_sha256": sha(directory / "search.json"),
                "b_preset_sha256": sha(directory / "B.vstpreset"),
            },
        )
    return ident


def metric(row: dict[str, Any], side: str, key: str) -> float:
    return float((row[side] if key in AUDIO_METRICS else row[f"{side}_lfo"])[key])


def compare(
    left: list[dict[str, Any]], right: list[dict[str, Any]], left_side: str, right_side: str
) -> dict[str, Any]:
    """Paired right-minus-left statistics for lfo, none and all items, plus lfo destinations."""
    by_id = {row["id"]: row for row in left}
    if by_id.keys() != {row["id"] for row in right}:
        raise ValueError("Unpaired items")
    pairs = [(by_id[row["id"]], row) for row in right]

    def stats(chosen: list[tuple[dict[str, Any], dict[str, Any]]], keys: tuple[str, ...]) -> Any:
        return {
            key: paired(
                [metric(a, left_side, key) for a, _ in chosen],
                [metric(b, right_side, key) for _, b in chosen],
            )
            for key in keys
        }

    lfo = [pair for pair in pairs if pair[1]["group"] == "lfo"]
    none = [pair for pair in pairs if pair[1]["group"] == "none"]
    result: dict[str, Any] = {"all": stats(pairs, AUDIO_METRICS)}
    if lfo:
        result["lfo"] = stats(lfo, AUDIO_METRICS + LFO_METRICS)
    if none:
        result["none"] = stats(none, (*AUDIO_METRICS, "spurious_depth"))
    result["by_destination"] = {
        name: stats([p for p in lfo if p[1]["destination"] == name], AUDIO_METRICS + LFO_METRICS)
        for name in sorted({p[1]["destination"] for p in lfo})
    }
    result["final_validation_failures"] = sum(bool(b["final_validation_error"]) for _, b in pairs)
    return result


def accept_lfo(comparison: dict[str, Any]) -> bool:
    """Gate a candidate's B against the adaptive-72 B on the same items."""
    if "lfo" not in comparison or "none" not in comparison:
        return False
    lfo, none = comparison["lfo"], comparison["none"]
    return bool(
        lfo["lfo_error"]["delta"] < 0
        and lfo["lfo_error"]["ci95"][1] < 0
        and lfo["clean_modaware"]["delta"] < 0
        and lfo["clean_modaware"]["ci95"][1] < 0
        and lfo["clean_balanced"]["ci95"][1] < 0.01
        and none["clean_balanced"]["delta"] <= 0.002
        and none["clean_balanced"]["ci95"][1] < 0.01
        and none["clean_modaware"]["delta"] <= 0.002
        and none["clean_modaware"]["ci95"][1] < 0.01
        and comparison["final_validation_failures"] == 0
    )


def run(root: Path, out: Path, split: str, configs: list[Config], workers: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pairs, failed = build_pairs(root, out, split)
    if len(pairs) < (10 if split == "tune" else 20):
        raise ValueError("Insufficient usable separated references")
    print(split, len(pairs), "usable;", len(failed), "unusable", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(evaluate_item, root, out, segment, ranked, configs)
            for segment, ranked in pairs
        ]
        for future in concurrent.futures.as_completed(futures):
            print(split, future.result(), "complete", flush=True)
    rows = {
        name: [
            json.loads((out / name / segment["id"] / "result.json").read_text())
            for segment, _ in pairs
        ]
        for name, _, _ in configs
    }
    for name, budget, weight in configs:
        dump(
            out / name / "summary.json",
            {
                "config": name,
                "budget": budget,
                "modulation_weight": weight,
                "modulation_trials": LFO_TRIALS if weight > 0 else 0,
                "metrics": compare(rows[name], rows[name], "a", "b"),
                "retrieval_correct": sum(bool(r["retrieval_correct"]) for r in rows[name]),
                "edited_count": sum(
                    bool(r["edits"]) and not r["final_validation_error"] for r in rows[name]
                ),
                "modulation_missing": sum(bool(r["b"]["modulation_missing"]) for r in rows[name]),
                "usable_references": len(rows[name]),
                "failed_references": failed,
                "code_sha256": code_hashes(),
                "mixture_sha256": sha(root / split / "manifest.json"),
            },
        )
    controls = [name for name, _, _ in configs if name.startswith("adaptive-")]
    dump(
        out / "comparison.json",
        {
            control: {
                name: compare(rows[control], rows[name], "b", "b")
                for name, _, _ in configs
                if name.startswith("lfo-")
            }
            for control in controls
        },
    )


def freeze(root: Path, out: Path) -> None:
    tune = out / "tune"
    comparison = json.loads((tune / "comparison.json").read_text())[CONTROL]

    def rank(weight: float) -> tuple[float, float, float]:
        result = comparison[candidate(weight)[0]]
        return result["all"]["clean_modaware"]["delta"], result["lfo"]["lfo_error"]["delta"], weight

    weight = min(WEIGHTS, key=rank)
    names = [CONTROL, *(candidate(w)[0] for w in WEIGHTS)]
    for name in names:
        details = json.loads((tune / name / "summary.json").read_text())
        if details["code_sha256"] != code_hashes() or (
            details["mixture_sha256"] != sha(root / "tune/manifest.json")
        ):
            raise ValueError("Tuning code or data changed before selection freeze")
    dump(
        out / "frozen.json",
        {
            "weight": weight,
            "trials": LFO_TRIALS,
            "budget": BUDGET,
            "eval_modulation_weight": EVAL_MODULATION_WEIGHT,
            "selection_rule": "minimum all-item clean modaware delta vs adaptive-72",
            "code_sha256": code_hashes(),
            "split_sha256": sha(root / "split.json"),
            "test_mixture_sha256": sha(root / "test/manifest.json"),
            "tuning_summaries": {name: sha(tune / name / "summary.json") for name in names},
            "tuning_comparison_sha256": sha(tune / "comparison.json"),
        },
    )


def test(root: Path, out: Path, workers: int) -> None:
    frozen = json.loads((out / "frozen.json").read_text())
    tune = out / "tune"
    if (
        frozen["code_sha256"] != code_hashes()
        or frozen["split_sha256"] != sha(root / "split.json")
        or frozen["test_mixture_sha256"] != sha(root / "test/manifest.json")
    ):
        raise ValueError("Frozen evaluation identity changed")
    if (
        frozen["trials"] != LFO_TRIALS
        or frozen["budget"] != BUDGET
        or frozen["eval_modulation_weight"] != EVAL_MODULATION_WEIGHT
        or frozen["weight"] not in WEIGHTS
        or frozen["tuning_comparison_sha256"] != sha(tune / "comparison.json")
        or any(
            sha(tune / name / "summary.json") != digest
            for name, digest in frozen["tuning_summaries"].items()
        )
    ):
        raise ValueError("Frozen candidate or tuning evidence changed")
    chosen = candidate(float(frozen["weight"]))
    if (out / "test" / chosen[0] / "summary.json").exists():
        raise FileExistsError("Frozen test has already been scored")
    # The reported-only adaptive-96 control was dropped for compute before test scoring.
    run(root, out / "test", "test", [adaptive(BUDGET), chosen], workers)
    path = out / "test/comparison.json"
    accepted = accept_lfo(json.loads(path.read_text())[CONTROL][chosen[0]])
    dump(
        out / "test/gate.json",
        {
            "candidate": chosen[0],
            "control": CONTROL,
            "accept_lfo": accepted,
            "comparison_sha256": sha(path),
        },
    )
    print("accept_lfo", accepted, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stage", choices=("tune", "freeze", "test"), required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root, out = args.data, args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "tune":
        configs = [adaptive(BUDGET), *(candidate(w) for w in WEIGHTS)]
        run(root, out / "tune", "tune", configs, args.workers)
    elif args.stage == "freeze":
        freeze(root, out)
    else:
        test(root, out, args.workers)


if __name__ == "__main__":
    main()
