"""Tune and freeze render-in-loop search; score once on disjoint separated references."""

import argparse
import concurrent.futures
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean, median, pstdev
from typing import Any, Literal, cast

import numpy as np

from minifreak_lab._file_hash import sha
from minifreak_lab.match_features import (
    Audio,
    NoteSpans,
    PhraseFeatures,
    distance,
    measure,
    read_wav,
)
from minifreak_lab.match_refine import (
    OBJECTIVES,
    SCREEN_STEP,
    Objective,
    PerceptualMetric,
    refine,
    search_axes,
    usable_features,
)
from minifreak_lab.match_render import (
    MiniFreakRenderer,
    PatchInspection,
    RenderConfig,
    write_raw_wav,
)
from minifreak_lab.matcher import CachedRender, Candidate, RenderCache, _evaluate, _search
from research.synth_search_data import RATE, dump

# Stage 1 compares all objectives at the same budget. Stage 2 compares the tuning winner
# to its extended budget. Clean balanced perceptual distance is fixed before tuning.
SearchName = Literal["balanced", "masked", "baseline", "legacy"]
LEGACY_BUDGET = 24
OBJECTIVE_BUDGET = 36
EXTENDED_BUDGET = 72
OBJECTIVE_CHOICES: tuple[Objective, ...] = ("baseline", "balanced", "masked")
BOOTSTRAP_SEED = 2026120305
BOOTSTRAP_COUNT = 2000
SEARCH_CODE = Path(__file__).parents[1] / "minifreak_lab/match_refine.py"


def config_id(objective: SearchName, budget: int) -> str:
    return f"{objective}-{budget}"


def load_items(root: Path, split: str) -> list[dict[str, Any]]:
    manifest = json.loads((root / "split.json").read_text())
    dataset = json.loads((root / "dataset.json").read_text())
    if sha(root / "split.json") != dataset["split_sha256"]:
        raise ValueError("Frozen split changed")
    if sha(root / "performance.mid") != dataset["midi_sha256"]:
        raise ValueError("Frozen MIDI changed")
    items = []
    for source in manifest["sources"]:
        if source["split"] != split:
            continue
        folder = root / "renders" / source["id"]
        item = json.loads((folder / "item.json").read_text())
        if any(item[key] != value for key, value in source.items()):
            raise ValueError("Frozen source identity changed")
        for kind, take in item["takes"].items():
            for suffix, key in (("wav", "wav_sha256"), ("vstpreset", "preset_sha256")):
                if sha(folder / f"{kind}.{suffix}") != take[key]:
                    raise ValueError(f"Frozen {kind} {suffix} changed")
        if "factory" in item["takes"]:
            items.append(item)
    return items


def build_pairs(
    root: Path, out: Path, split: str
) -> tuple[
    list[tuple[dict[str, Any], list[tuple[Candidate, PatchInspection]]]], list[dict[str, Any]]
]:
    dataset = json.loads((root / "dataset.json").read_text())
    manifest = json.loads((root / split / "manifest.json").read_text())
    if manifest["dataset_sha256"] != sha(root / "dataset.json") or manifest["split"] != split:
        raise ValueError("Frozen mixture identity changed")
    config = RenderConfig(tail_seconds=dataset["tail_seconds"])
    renderer = MiniFreakRenderer(midi_path=root / "performance.mid", config=config)
    if renderer.plugin_identity != dataset["plugin"] or renderer.midi_info is None:
        raise ValueError("Plugin or MIDI identity changed")
    spans = renderer.midi_info.note_spans
    frames = int((renderer.midi_info.duration_seconds + config.tail_seconds) * RATE)
    items = load_items(root, split)
    library: list[tuple[CachedRender, PhraseFeatures, PatchInspection]] = []
    for item in items:
        factory = root / "renders" / item["id"] / "factory.vstpreset"
        wav = factory.with_suffix(".wav")
        audio, rate = read_wav(wav)
        features = usable_features(audio, rate, frames, spans)
        artifacts = CachedRender(
            item["id"], wav, factory, item["takes"]["factory"]["readback"], False, 0.0
        )
        library.append((artifacts, features, renderer.inspect(factory)))
    stems: dict[str, Audio] = {}
    pairs = []
    failed = []
    for segment in manifest["segments"]:
        ident = segment["id"]
        batch = segment["batch"]
        if batch not in stems:
            batch_path = Path(batch)
            job = json.loads((batch_path / "job.json").read_text())
            raw = batch_path / "separated"
            receipt = json.loads((raw / "raw-manifest.json").read_text())
            if (
                receipt["status"] != "complete"
                or receipt["model_sha256"] != manifest["model_sha256"]
                or receipt["input_sha256"] != job["input_sha256"]
                or sha(Path(job["input"])) != job["input_sha256"]
            ):
                raise ValueError("Separator output identity changed")
            audio, rate = read_wav(raw / "synth.wav", RATE)
            if rate != RATE:
                raise ValueError("Reference resampling failed")
            stems[batch] = audio
        start = segment["offset"]
        audio = stems[batch][:, start : start + segment["count"]]
        try:
            ref = usable_features(audio, RATE, frames, spans)
        except ValueError as exc:
            failed.append({"id": ident, "reason": str(exc)})
            continue
        ref_dir = out / "references"
        ref_dir.mkdir(exist_ok=True)
        reference = ref_dir / f"{ident}.wav"
        if not reference.exists():
            write_raw_wav(reference, audio.astype(np.float32), RATE)
        else:
            existing, rate = read_wav(reference)
            if rate != RATE or not np.array_equal(existing, audio.astype(np.float32)):
                raise ValueError("Previously saved reference differs")
        ranked = sorted(
            (
                (Candidate(artifact, features, distance(ref, features)), inspection)
                for artifact, features, inspection in library
            ),
            key=lambda row: row[0].score["score"],
        )
        # The experiment's factory library is split-disjoint and does not use query labels.
        pairs.append(
            ({**segment, "reference": str(reference), "reference_sha256": sha(reference)}, ranked)
        )
    return pairs, failed


def error_value(key: str, actual: float, target: float) -> float:
    discrete = key.endswith(("_Type", "_Wave", "_Enable", "_SyncEn", "_RateSync")) or key in {
        "Gen_NoteMode",
        "Gen_UnisonMode",
        "Gen_UnisonCount",
    }
    return float(abs(actual - target) > 0.0002) if discrete else abs(actual - target)


def errors(actual: dict[str, float], target: dict[str, float], keys: list[str]) -> dict[str, float]:
    return {key: error_value(key, actual[key], target[key]) for key in keys}


def independent_measure(
    renderer: MiniFreakRenderer,
    path: Path,
    settings: dict[str, float],
    dest: Path,
    prefix: str,
    ref: PhraseFeatures,
    clean: PhraseFeatures,
    *,
    evaluation_spans: NoteSpans | None = None,
) -> dict[str, Any]:
    phrase = renderer.midi_info
    if phrase is None:
        raise ValueError("Expected MIDI performance")
    spans = phrase.note_spans if evaluation_spans is None else evaluation_spans
    clean_metric = PerceptualMetric(clean, RATE, spans, "balanced", noisy=False)
    sep_metric = PerceptualMetric(ref, RATE, spans, "balanced")
    rows: list[dict[str, Any]] = []
    for i in range(2):
        take = renderer.render(path)
        if take.raw_readback.keys() != settings.keys() or any(
            abs(take.raw_readback[k] - v) > 0.0002 for k, v in settings.items()
        ):
            raise ValueError("Independent evaluation readback differs")
        features = usable_features(take.audio, take.sample_rate, ref.frame_count, spans)
        wav = dest / f"{prefix}-{i}.wav"
        write_raw_wav(wav, take.audio, take.sample_rate)
        rows.append(
            {
                "clean_balanced": clean_metric.score(features),
                "clean_baseline": float(distance(clean, features)["score"]),
                "separated_balanced": sep_metric.score(features),
                "separated_baseline": float(distance(ref, features)["score"]),
                "wav_sha256": sha(wav),
                "wav": str(wav),
            }
        )
    metrics = {
        key: median([r[key] for r in rows])
        for key in ("clean_balanced", "clean_baseline", "separated_balanced", "separated_baseline")
    }
    return {**metrics, "takes": rows}


def evaluate_query(
    root: Path,
    out: Path,
    segment: dict[str, Any],
    ranked: list[tuple[Candidate, PatchInspection]],
    configs: list[tuple[SearchName, int]],
) -> str:
    ident = str(segment["id"])
    baseline, inspection = ranked[0]
    factory = [info for _, info in ranked]
    dataset = json.loads((root / "dataset.json").read_text())
    renderer = MiniFreakRenderer(
        midi_path=root / "performance.mid",
        config=RenderConfig(tail_seconds=dataset["tail_seconds"]),
    )
    if renderer.plugin_identity != dataset["plugin"] or renderer.midi_info is None:
        raise ValueError("Plugin or MIDI identity changed")
    ref_path = Path(segment["reference"])
    if sha(ref_path) != segment["reference_sha256"]:
        raise ValueError("Reference changed")
    waveform, rate = read_wav(ref_path)
    ref = measure(waveform, rate, renderer.midi_info.note_spans)
    cache = RenderCache(out / "cache", renderer, renderer.config, dataset["midi_sha256"])
    # No target state or isolated audio is read until all refinement searches finish.
    found = []
    for objective, budget in configs:
        directory = out / config_id(objective, budget) / ident
        if (directory / "result.json").exists():
            continue
        directory.mkdir(parents=True, exist_ok=False)
        before = cache.render_count
        if objective == "legacy":
            revised, edits, tuning = _search(
                cache, baseline, inspection, ref, budget, "full", factory
            )
            tuning["reason"] = "legacy_edit_selected" if edits else "legacy_no_edit"
        else:
            revised, edits, tuning = refine(
                baseline,
                renderer,
                inspection,
                ref,
                budget,
                factory,
                lambda e: _evaluate(cache, baseline.artifacts.preset, e, ref),
                objective=objective,
            )
        dump(directory / "search.json", tuning)
        found.append((directory, revised, edits, tuning, cache.render_count - before))
    if not found:
        return ident
    target_dir = root / "renders" / ident
    receipt = json.loads((target_dir / "item.json").read_text())
    truth = receipt["takes"]["target"]
    truth_keys = sorted(truth["edits"])
    clean_audio, rate = read_wav(target_dir / "target.wav")
    clean = usable_features(clean_audio, rate, ref.frame_count, renderer.midi_info.note_spans)
    common = out / "independent-a" / ident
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
        actual_a = independent_measure(
            renderer,
            baseline.artifacts.preset,
            baseline.artifacts.settings,
            common,
            "A",
            ref,
            clean,
        )
        actual_a.update(seed_id=baseline.artifacts.key, seed_sha256=sha(baseline.artifacts.preset))
        dump(common / "result.json", actual_a)
    a_errors = errors(baseline.artifacts.settings, truth["readback"], truth_keys)
    groups: dict[str, list[str]] = {}
    for axis in search_axes(inspection, factory):
        if axis.key in truth["readback"]:
            groups.setdefault(axis.group, []).append(axis.key)
    all_a = {
        group: fmean(errors(baseline.artifacts.settings, truth["readback"], keys).values())
        for group, keys in groups.items()
    }
    for directory, revised, edits, tuning, renders in found:
        shutil.copyfile(baseline.artifacts.preset, directory / "A.vstpreset")
        shutil.copyfile(revised.artifacts.preset, directory / "B.vstpreset")
        actual_b = actual_a
        error = None
        if edits:
            try:
                actual_b = independent_measure(
                    renderer,
                    revised.artifacts.preset,
                    revised.artifacts.settings,
                    directory,
                    "B",
                    ref,
                    clean,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                # A failed fresh final cannot count as improvement; retain the failed B artifact.
                error = str(exc)
        b_errors = (
            errors(revised.artifacts.settings, truth["readback"], truth_keys)
            if error is None
            else a_errors
        )
        all_b = (
            {
                group: fmean(errors(revised.artifacts.settings, truth["readback"], keys).values())
                for group, keys in groups.items()
            }
            if error is None
            else all_a
        )
        dump(
            directory / "result.json",
            {
                "id": ident,
                "seed_id": baseline.artifacts.key,
                "true_group": receipt["group"],
                "retrieval_correct": baseline.artifacts.key == ident,
                "target_edit_keys": truth_keys,
                "snr_db": segment["snr_db"],
                "a": actual_a,
                "b": actual_b,
                "a_errors": a_errors,
                "all_a_group_errors": all_a,
                "all_b_group_errors": all_b,
                "b_errors": b_errors,
                "a_mae": fmean(a_errors.values()),
                "b_mae": fmean(b_errors.values()),
                "edits": edits,
                "final_validation_error": error,
                "search_reason": tuning["reason"],
                "trial_count": len(tuning["trials"]),
                "fresh_search_renders": renders,
                "search_sha256": sha(directory / "search.json"),
                "b_preset_sha256": sha(directory / "B.vstpreset"),
            },
        )
    return ident


def paired(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    left, right = np.asarray(a), np.asarray(b)
    if not len(left) or len(left) != len(right):
        raise ValueError("Need complete paired data")
    delta = right - left
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = rng.integers(0, len(delta), size=(BOOTSTRAP_COUNT, len(delta)))
    intervals = np.quantile(delta[samples].mean(axis=1), [0.025, 0.975])
    return {
        "count": len(left),
        "a_mean": float(left.mean()),
        "b_mean": float(right.mean()),
        "a_sd": float(left.std()),
        "b_sd": float(right.std()),
        "delta": float(delta.mean()),
        "ci95": intervals.tolist(),
        "wins": int(np.sum(delta < -1e-8)),
        "ties": int(np.sum(abs(delta) <= 1e-8)),
        "losses": int(np.sum(delta > 1e-8)),
    }


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for key in ("clean_balanced", "clean_baseline", "separated_balanced", "separated_baseline"):
        metrics[key] = paired([r["a"][key] for r in rows], [r["b"][key] for r in rows])
    metrics["edited_mae"] = paired([r["a_mae"] for r in rows], [r["b_mae"] for r in rows])
    ratios = [r["b"]["clean_balanced"] / max(r["a"]["clean_balanced"], 1e-12) for r in rows]
    metrics["blind_proxy_ratio"] = paired([1.0 for _ in rows], ratios)
    groups = {}
    for group in sorted({r["true_group"] for r in rows}):
        subset = [r for r in rows if r["true_group"] == group]
        groups[group] = paired([r["a_mae"] for r in subset], [r["b_mae"] for r in subset])
    metrics["edited_group_mae"] = groups
    metrics["edited_parameter_errors"] = {
        key: paired(
            [r["a_errors"][key] for r in rows if key in r["a_errors"]],
            [r["b_errors"][key] for r in rows if key in r["b_errors"]],
        )
        for key in sorted({k for r in rows for k in r["a_errors"]})
    }
    metrics["all_covered_group_mae"] = {
        group: paired(
            [r["all_a_group_errors"][group] for r in rows if group in r["all_a_group_errors"]],
            [r["all_b_group_errors"][group] for r in rows if group in r["all_b_group_errors"]],
        )
        for group in sorted({g for r in rows for g in r["all_a_group_errors"]})
    }
    metrics["retrieval_correct"] = sum(bool(r["retrieval_correct"]) for r in rows)
    metrics["edited_count"] = sum(
        bool(r["edits"]) and not r["final_validation_error"] for r in rows
    )
    metrics["final_validation_failures"] = sum(bool(r["final_validation_error"]) for r in rows)
    metrics["mean_search_trials"] = fmean(r["trial_count"] for r in rows)
    metrics["sd_search_trials"] = pstdev(r["trial_count"] for r in rows)
    return metrics


def accept_refinement(metrics: dict[str, Any]) -> bool:
    return bool(
        metrics["clean_balanced"]["delta"] < 0
        and metrics["clean_balanced"]["ci95"][1] < 0
        and metrics["clean_baseline"]["delta"] <= 0
        and metrics["separated_balanced"]["delta"] <= 0
        and metrics["final_validation_failures"] == 0
    )


def run(
    root: Path, out: Path, split: str, configs: list[tuple[SearchName, int]], workers: int
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pairs, failed = build_pairs(root, out, split)
    if len(pairs) < (10 if split == "tune" else 20):
        raise ValueError("Insufficient usable separated references")
    print(split, len(pairs), "usable;", len(failed), "unusable", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(evaluate_query, root, out, segment, ranked, configs)
            for segment, ranked in pairs
        ]
        for f in concurrent.futures.as_completed(futures):
            print(split, f.result(), "complete", flush=True)
    for objective, budget in configs:
        directory = out / config_id(objective, budget)
        rows = [
            json.loads((directory / segment["id"] / "result.json").read_text())
            for segment, _ in pairs
        ]
        metrics = summary(rows)
        dump(
            directory / "summary.json",
            {
                "objective": objective,
                "budget": budget,
                "metrics": metrics,
                "accept_refinement": accept_refinement(metrics),
                "usable_references": len(rows),
                "failed_references": failed,
                "search_code_sha256": sha(SEARCH_CODE),
                "mixture_sha256": sha(root / split / "manifest.json"),
            },
        )


def choose(out: Path, configs: list[tuple[SearchName, int]]) -> tuple[SearchName, int]:
    """Prefer lower clean perceptual error; penalize settings-error regressions in ties."""

    def rank(config: tuple[SearchName, int]) -> tuple[float, float, int]:
        metrics = json.loads((out / config_id(*config) / "summary.json").read_text())["metrics"]
        return metrics["clean_balanced"]["delta"], metrics["edited_mae"]["delta"], config[1]

    return min(configs, key=rank)


def freeze(root: Path, out: Path) -> None:
    tune = out / "tune"
    initial: list[tuple[SearchName, int]] = [
        (objective, OBJECTIVE_BUDGET) for objective in OBJECTIVE_CHOICES
    ]
    winner = choose(tune, [c for c in initial if c[0] != "baseline"])
    configs: list[tuple[SearchName, int]] = [winner, (winner[0], EXTENDED_BUDGET)]
    selected = choose(tune, configs)
    for config in [*initial, configs[1]]:
        details = json.loads((tune / config_id(*config) / "summary.json").read_text())
        if details["search_code_sha256"] != sha(SEARCH_CODE) or (
            details["mixture_sha256"] != sha(root / "tune/manifest.json")
        ):
            raise ValueError("Tuning code or data changed before selection freeze")
    dump(
        out / "frozen.json",
        {
            "objective": selected[0],
            "budget": selected[1],
            "weights": OBJECTIVES[cast(Objective, selected[0])],
            "legacy_control": {"method": "full", "budget": LEGACY_BUDGET},
            "tuning_objective_winner": winner[0],
            "selection_rule": "minimum paired clean balanced delta",
            "search_code_sha256": sha(SEARCH_CODE),
            "split_sha256": sha(root / "split.json"),
            "test_mixture_sha256": sha(root / "test/manifest.json"),
            "legacy_control_sha256": sha(Path(__file__).parents[1] / "minifreak_lab/matcher.py"),
            "tuning_summaries": {
                config_id(*c): sha(tune / config_id(*c) / "summary.json")
                for c in [*initial, configs[1]]
            },
        },
    )


def precache_seed(root: Path, out: Path, ident: str) -> dict[str, Any]:
    dataset = json.loads((root / "dataset.json").read_text())
    renderer = MiniFreakRenderer(
        midi_path=root / "performance.mid",
        config=RenderConfig(tail_seconds=dataset["tail_seconds"]),
    )
    if renderer.plugin_identity != dataset["plugin"]:
        raise ValueError("Plugin identity changed")
    source = root / "renders" / ident / "factory.vstpreset"
    info = renderer.inspect(source)
    cache = RenderCache(out / "cache", renderer, renderer.config, dataset["midi_sha256"])
    axes = search_axes(info, ())
    failed = []
    # Only precompute factory-independent first probes; no reference or target is accessed.
    for axis in axes[: EXTENDED_BUDGET * 2 // 3]:
        if axis.key.endswith("_Type") and axis.group == "oscillator":
            continue
        values = axis.offers(info.raw_values[axis.key], SCREEN_STEP, initial=True)
        if values:
            try:
                cache.render(source, {axis.key: values[0]})
            except (RuntimeError, OSError, ValueError) as exc:
                failed.append({"key": axis.key, "error": str(exc)})
    return {"id": ident, "renders": cache.render_count, "hits": cache.hits, "failed": failed}


def precache_tune(root: Path, out: Path, workers: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sources = json.loads((root / "split.json").read_text())["sources"]
    pending = []
    for item in sources:
        if item["split"] != "tune":
            continue
        folder = root / "renders" / item["id"]
        receipt = folder / "item.json"
        if not receipt.is_file():
            continue
        take = json.loads(receipt.read_text())["takes"].get("factory")
        if take is None:
            continue
        if sha(folder / "factory.vstpreset") != take["preset_sha256"]:
            raise ValueError("Factory seed changed")
        pending.append(item["id"])
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(precache_seed, [root] * len(pending), [out] * len(pending), pending):
            print(json.dumps(result), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--stage",
        choices=("precache-tune", "tune-objective", "tune-budget", "freeze", "test"),
        required=True,
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root, out = args.data, args.out
    out.mkdir(parents=True, exist_ok=True)
    initial: list[tuple[SearchName, int]] = [
        (objective, OBJECTIVE_BUDGET) for objective in OBJECTIVE_CHOICES
    ]
    if args.stage == "precache-tune":
        precache_tune(root, out / "tune", args.workers)
    elif args.stage == "tune-objective":
        run(root, out / "tune", "tune", initial, args.workers)
    elif args.stage == "tune-budget":
        winner = choose(out / "tune", [c for c in initial if c[0] != "baseline"])
        run(root, out / "tune", "tune", [(winner[0], EXTENDED_BUDGET)], args.workers)
    elif args.stage == "freeze":
        freeze(root, out)
    else:
        freeze_path = out / "frozen.json"
        frozen = json.loads(freeze_path.read_text())
        if (
            frozen["search_code_sha256"] != sha(SEARCH_CODE)
            or frozen["split_sha256"] != sha(root / "split.json")
            or frozen["test_mixture_sha256"] != sha(root / "test/manifest.json")
        ):
            raise ValueError("Frozen evaluation identity changed")
        objective, budget = cast(Objective, frozen["objective"]), int(frozen["budget"])
        if list(OBJECTIVES[objective]) != frozen["weights"] or any(
            sha(out / "tune" / name / "summary.json") != digest
            for name, digest in frozen["tuning_summaries"].items()
        ):
            raise ValueError("Frozen objective or tuning evidence changed")
        if (out / "test" / config_id(objective, budget) / "summary.json").exists():
            raise FileExistsError("Frozen test has already been scored")
        if frozen["legacy_control"] != {"method": "full", "budget": LEGACY_BUDGET} or (
            frozen["legacy_control_sha256"]
            != sha(Path(__file__).parents[1] / "minifreak_lab/matcher.py")
        ):
            raise ValueError("Frozen legacy control changed")
        run(
            root,
            out / "test",
            "test",
            [("legacy", LEGACY_BUDGET), (objective, budget)],
            args.workers,
        )
        legacy = out / "test" / config_id("legacy", LEGACY_BUDGET)
        adaptive = out / "test" / config_id(objective, budget)
        rows = [json.loads(p.read_text()) for p in sorted(adaptive.glob("*/result.json"))]
        controls = [json.loads((legacy / row["id"] / "result.json").read_text()) for row in rows]
        comparison = {
            key: paired([r["b"][key] for r in controls], [r["b"][key] for r in rows])
            for key in (
                "clean_balanced",
                "clean_baseline",
                "separated_balanced",
                "separated_baseline",
            )
        }
        comparison["edited_mae"] = paired(
            [r["b_mae"] for r in controls], [r["b_mae"] for r in rows]
        )
        dump(out / "test/comparison-legacy.json", comparison)


if __name__ == "__main__":
    main()
