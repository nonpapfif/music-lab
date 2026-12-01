"""Run a sealed dry OSC1 search, then separately authorize final holdout scoring."""

import argparse
import itertools
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from match_dsp import (
    ENGINES, KNOB_KEYS, LEGACY, METRIC_NAMES, METRIC_WEIGHTS, MIN_NOTE_RMS, DryHost,
    Extractor, Objective, digests, fresh, passage_from_manifest, read_manifest, read_packed,
    render, sha256,
)

SEED = 348528771
MIN_BATCH = 8
TRAIN_PER_ENGINE = 384
SYNTHETIC_VALIDATION_PER_ENGINE = 16
GLOBAL_PER_ENGINE = 2464
LOCAL_ROUNDS = (128, 144, 144, 144, 144, 128, 128, 128)
FINALIST_ENGINES = (16, 12, 10, 8, 6, 5, 5, 5)
LOCAL_SCALES = (0.095, 0.036, 0.014, 0.006, 0.0025, 0.001, 0.001, 0.00055)
CONVERGENCE_CHANGE = 0.00020
HARD_SEARCH_CAP_S = 80 * 60
FINAL_EXPORT_RESERVE_S = 100
CONFIRM_REPEAT_COUNT = 3
CONFIRM_PER_ENGINE = 2
PHASE_SCRIPT = Path(__file__).resolve()
_HOST = None
_EXTRACTOR = None
_EVENTS = None
_DURATION = None


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def atomic_json(path, value):
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
    tmp = path.with_suffix(path.suffix + ".temp")
    tmp.write_text(data + "\n", encoding="utf-8")
    tmp.replace(path)


def update_status(match, state, **extra):
    atomic_json(match / "status.json", {"state": state, "updated_utc": now(), **extra})


def atomic_text(path, value):
    tmp = path.with_suffix(path.suffix + ".temp")
    tmp.write_text(value, encoding="utf-8")
    tmp.replace(path)


def initialize_worker(passage):
    global _HOST, _EXTRACTOR, _EVENTS, _DURATION
    _HOST = DryHost()
    _EXTRACTOR = Extractor(passage)
    _EVENTS = passage.midi_events
    _DURATION = passage.duration


def render_batch(tasks):
    responses = []
    for attempt, engine, knobs, kind in tasks:
        start = time.monotonic()
        try:
            if kind == "confirm_fit":
                preset = _HOST.preset_bytes(engine, knobs)
                audio, _ = fresh(_HOST, engine, knobs, preset, _EVENTS, _DURATION)
            else:
                audio = render(_HOST, engine, knobs, _EVENTS, _DURATION)
            features = _EXTRACTOR(audio)
            error = None
        except (ValueError, RuntimeError, OSError) as exc:
            features = None
            error = f"{type(exc).__name__}: {exc}"
        responses.append((attempt, engine, knobs, kind, time.monotonic() - start, features, error))
    return responses


class Search:
    def __init__(self, match, objective, passage, workers, deadline):
        self.match = match
        self.objective = objective
        self.passage = passage
        self.workers = workers
        self.start = time.monotonic()
        self.stop = min(
            self.start + HARD_SEARCH_CAP_S,
            self.start + deadline.timestamp() - time.time() - FINAL_EXPORT_RESERVE_S,
        )
        self.pool = self.make_pool()
        self.pool_restarts = 0
        self.serial = 0
        self.completed = 0
        self.errors = 0
        self.scored = []
        self.posted_paths = set()
        self.task_seconds = []
        self.journal = (match / "attempts.ndjson").open("x", buffering=1, encoding="utf-8")
        self.stages = []
        self.stop_reason = "planned_rounds_completed"

    def make_pool(self):
        return ProcessPoolExecutor(
            max_workers=self.workers, initializer=initialize_worker, initargs=(self.passage,)
        )

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.journal.close()

    @property
    def elapsed(self):
        return time.monotonic() - self.start

    @property
    def remaining(self):
        return self.stop - time.monotonic()

    def patch_key(self, engine, knobs):
        return engine, tuple(round(float(value) * 65535) for value in knobs)

    def schedule(self, proposals, kind, repeat=False, batch_size=MIN_BATCH, reserve=0.0):
        tasks = []
        for engine, knobs in proposals:
            key = self.patch_key(engine, knobs)
            if key in self.posted_paths and not repeat:
                continue
            self.posted_paths.add(key)
            self.serial += 1
            tasks.append((self.serial, engine, tuple(map(float, knobs)), kind))
        phase_elapsed = self.elapsed
        stage = {
            "stage": kind, "started_utc": now(), "planned_attempts": len(tasks),
            "attempted": 0, "valid": 0,
        }
        self.stages.append(stage)
        responses = []
        wave_size = max(1, batch_size) * self.workers
        for offset in range(0, len(tasks), wave_size):
            if self.remaining <= reserve:
                self.stop_reason = "time_budget_before_next_batch"
                break
            wave = tasks[offset:offset + wave_size]
            batches = [wave[i:i + batch_size] for i in range(0, len(wave), batch_size)]
            try:
                results = list(self.pool.map(render_batch, batches))
            except BrokenProcessPool as exc:
                error = f"Worker pool ended unexpectedly: {exc}"
                results = [[
                    (*task, 0.0, None, error) for task in wave
                ]]
                self.pool.shutdown(wait=True, cancel_futures=True)
                self.pool_restarts += 1
                self.pool = self.make_pool()
            for batch in results:
                for response in batch:
                    item = self.record(response)
                    responses.append(item)
                    stage["attempted"] += 1
                    stage["valid"] += item["error"] is None
            if self.pool_restarts > 2:
                raise RuntimeError("MiniFreak worker pool repeatedly ended unexpectedly")

            if offset == 0 or offset % (wave_size * 10) == 0:
                update_status(
                    self.match, "running", phase=kind, accepted_scores=len(self.scored),
                    total_attempts=self.completed, failed_attempts=self.errors,
                    stage_attempts=stage["attempted"], stage_planned=len(tasks),
                    elapsed_s=round(self.elapsed, 2), remaining_search_s=round(self.remaining, 2),
                    real_target_inference_started=(self.match / "real_target_inference_started.json").is_file(),
                )
        stage["elapsed_s"] = round(self.elapsed - phase_elapsed, 3)
        stage["finished_utc"] = now()
        atomic_json(self.match / "stages.json", self.stages)
        return responses

    def record(self, response):
        attempt, engine, knobs, kind, seconds, features, error = response
        self.completed += 1
        self.task_seconds.append(seconds)
        target_score = features is not None and kind != "synthetic_validation"
        item = {
            "attempt_id": attempt, "engine": engine, "knobs": knobs, "stage": kind,
            "worker_seconds": seconds, "received_utc": now(), "error": error,
            "score": float(self.objective.distance(features)[0]) if target_score else None,
        }
        self.journal.write(json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n")
        if error:
            self.errors += 1
        if target_score:
            self.scored.append(item)
            first_marker = self.match / "real_target_inference_started.json"
            if not first_marker.exists():
                self.journal.flush()
                os.fsync(self.journal.fileno())
                atomic_json(first_marker, {
                    "started_utc": now(), "phase": "fit_only",
                    "first_completed_real_target_score": item,
                    "fit_contract_sha256": sha256(self.match / "search-freeze.json"),
                    "fit_target_features_sha256": digests(self.objective.target),
                    "accepted_scores": 1, "journal": str(self.match / "attempts.ndjson"),
                    "heldout_access": False,
                })
                print("real_target_inference_started", flush=True)
        return {**item, "features": features}

    def ranked(self, by_engine=None):
        return sorted(
            (item for item in self.scored if by_engine is None or item["engine"] == by_engine),
            key=lambda item: (item["score"], item["attempt_id"]),
        )


def radical_inverse(count, radix):
    number = np.arange(1, count + 1, dtype=np.int64)
    result = np.zeros(count)
    denominator = 1.0
    while np.any(number):
        denominator *= radix
        result += (number % radix) / denominator
        number //= radix
    return result


def blocks(base_points, engines, start, end):
    for index in range(start, end):
        for engine in engines:
            yield engine, base_points[engine][index]


def proposals_for_model(bank, objective):
    engines = []
    for engine, (knobs, features) in bank.items():
        scores = objective.distance(features)[0]
        indices = np.argsort(scores, kind="stable")[:24]
        neighbors = knobs[indices]
        differences = features[indices, :, :-1] - objective.target[:, :-1]
        differences = (
            differences * np.sqrt(objective.note_weights)[None, :, None]
        ).reshape(len(indices), -1)
        distance = np.square(differences).sum(axis=1)
        weights = np.exp(-1.6 * (distance - distance.min()) / max(np.quantile(distance, 0.60), 1e-6))
        weights /= weights.sum()
        k0 = weights @ neighbors
        d0 = weights @ differences
        knob_deviation = (neighbors - k0) * np.sqrt(weights)[:, None]
        feature_deviation = (differences - d0) * np.sqrt(weights)[:, None]
        slope = np.linalg.solve(
            knob_deviation.T @ knob_deviation + 2e-5 * np.eye(3),
            knob_deviation.T @ feature_deviation,
        )
        normal = slope @ slope.T
        adjustment = np.linalg.solve(
            normal + (0.05 * np.trace(normal) + 1e-6) * np.eye(3),
            -slope @ d0,
        )
        regression = (k0 + np.clip(adjustment, -0.23, 0.23)).clip(0, 1)
        proposals = [k0, regression]
        for neighbor in neighbors[:4]:
            proposals.extend(((neighbor + regression) * 0.5, (neighbor + k0) * 0.5))
        engines.append((engine, proposals))
    return [(engine, values[index]) for index in range(10) for engine, values in engines]


def build_bank(training):
    result = {}
    for engine in ENGINES:
        selected = [r for r in training if r["engine"] == engine and r["features"] is not None]
        if len(selected) < 24:
            continue
        result[engine] = (
            np.asarray([r["knobs"] for r in selected]),
            np.asarray([r["features"] for r in selected]),
        )
    if not result:
        raise RuntimeError("No engine has 24 valid dry renders for the learned proposal")
    return result


def synthetic_validation(bank, examples, extractor, search, reserve):
    flat_features = np.concatenate([values[1] for values in bank.values()])
    flat_knobs = np.concatenate([values[0] for values in bank.values()])
    labels = np.concatenate([
        np.full(len(features), ENGINES.index(engine)) for engine, (_, features) in bank.items()
    ])
    results = []
    skipped_invalid = 0
    timed_out = False
    for row in examples:
        if search.remaining < reserve:
            timed_out = True
            break
        values = row["features"]
        if values is None or not np.any(values[:, -1] > MIN_NOTE_RMS):
            skipped_invalid += 1
            continue
        objective = Objective(extractor, row["features"])
        scores = objective.distance(flat_features)[0]
        index = int(np.argmin(scores))
        predicted = ENGINES[labels[index]]
        expected_engine = ENGINES.index(row["engine"])
        expected_idx = np.flatnonzero(labels == expected_engine)
        error = None
        if len(expected_idx):
            best_conditional = int(expected_idx[np.argmin(scores[expected_idx])])
            error = float(np.mean(abs(flat_knobs[best_conditional] - row["knobs"])))
        results.append({
            "attempt_id": row["attempt_id"], "expected_engine": row["engine"], "nearest_engine": predicted,
            "nearest_score": float(scores[index]),
            "nearest_true_engine_knob_mae": error,
        })
    errors = [row["nearest_true_engine_knob_mae"] for row in results
              if row["nearest_true_engine_knob_mae"] is not None]
    return {
        "valid": len(results),
        "planned": len(examples),
        "skipped_invalid": skipped_invalid,
        "time_budget_stop": timed_out,
        "nearest_engine_accuracy": (
            sum(r["nearest_engine"] == r["expected_engine"] for r in results) / len(results)
            if results else None
        ),
        "nearest_true_engine_knob_mae": float(np.mean(errors)) if errors else None,
        "rows": results,
    }


def distinct_top(ranked, count, minimum_distance):
    picked = []
    for item in ranked:
        note = np.asarray(item["knobs"])
        if all(np.linalg.norm(note - prior["knobs"]) >= minimum_distance for prior in picked):
            picked.append(item)
        if len(picked) >= count:
            break
    return picked


def local_proposals(search, engines, budget, scale, rng):
    by_engine = []
    for engine in engines:
        centers = distinct_top(search.ranked(engine), 8, max(0.024, scale * 0.55))
        if not centers:
            continue
        values = []
        for index in range(budget):
            center = np.asarray(centers[index % len(centers)]["knobs"])
            if index < 6 * len(centers):
                dim = (index // len(centers)) % 3
                sign = 1.0 if (index // len(centers)) < 3 else -1.0
                delta = np.eye(3)[dim] * sign * scale
            else:
                delta = rng.normal(0.0, scale, size=3)
            values.append((center + delta).clip(0.0, 1.0))
        by_engine.append((engine, values))
    return [(engine, values[i]) for i in range(budget) for engine, values in by_engine]


def confirm_finalists(search):
    items = [
        candidate for engine in ENGINES
        for candidate in distinct_top(search.ranked(engine), CONFIRM_PER_ENGINE, 0.017)
    ]
    if not items:
        raise RuntimeError("No valid MiniFreak V scores")
    proposals = [(item["engine"], item["knobs"]) for item in items] * CONFIRM_REPEAT_COUNT
    repeats = search.schedule(proposals, "confirm_fit", repeat=True, batch_size=3)
    by_patch = {}
    for row in repeats:
        if row["score"] is not None:
            key = search.patch_key(row["engine"], row["knobs"])
            by_patch.setdefault(key, []).append(row["score"])
    ranked = []
    for item in items:
        key = search.patch_key(item["engine"], item["knobs"])
        real_scores = by_patch.get(key, [])
        if len(real_scores) == CONFIRM_REPEAT_COUNT:
            ranked.append({
                **item, "fit_confirmation_scores": real_scores,
                "fit_confirmation_median": float(np.median(real_scores)),
            })
    if not ranked:
        raise RuntimeError("No finalist completed all scheduled rerenders")
    return sorted(ranked, key=lambda row: (row["fit_confirmation_median"], row["attempt_id"]))


def search_phase(args, run, match, deadline):
    fit_path = run / "performance/fit.json"
    fit_wave_path = (run / "performance/fit-audio/target.wav").resolve(strict=True)
    fit_data = read_manifest(fit_path)
    if Path(fit_data["target_wav"]).resolve(strict=True) != fit_wave_path:
        raise RuntimeError("Fit JSON points outside the allowed fit-only audio path")
    passage = passage_from_manifest(fit_data)
    host = DryHost()
    config = host.configuration()
    config.pop("phrase")
    policy = {
        "schema": "minifreak-dry-snippet-search/v1",
        "frozen_utc": now(),
        "sources_sha256": {
            str(path): sha256(path) for path in (PHASE_SCRIPT, PHASE_SCRIPT.with_name("match_dsp.py"),
                                                 LEGACY / "dry_host.py")
        },
        "fit_manifest_sha256": sha256(fit_path),
        "fit_masked_wav_sha256": sha256(fit_wave_path),
        "search_deadline_utc": deadline.isoformat(),
        "hard_search_cap_s": HARD_SEARCH_CAP_S,
        "final_export_reserve_s": FINAL_EXPORT_RESERVE_S,
        "workers": args.workers,
        "seed": SEED,
        "render_configuration": config,
        "packed_fit_passage": passage.record(),
        "metric_names": METRIC_NAMES,
        "base_metric_weights": METRIC_WEIGHTS.tolist(),
        "proposal_model": "seeded shifted Halton Measured features with per-engine local linear inverse",
        "train_per_engine": TRAIN_PER_ENGINE,
        "synthetic_validation_per_engine": SYNTHETIC_VALIDATION_PER_ENGINE,
        "additional_global_per_engine": GLOBAL_PER_ENGINE,
        "local_budget_per_engine": LOCAL_ROUNDS,
        "local_engine_counts": FINALIST_ENGINES,
        "local_knob_scales": LOCAL_SCALES,
        "convergence_score_change_epsilon": CONVERGENCE_CHANGE,
        "fit_selection": "lowest median of three fresh opens of each valid engine's two best separated candidates",
        "heldout_policy": "separate operating-system process after winner and preset hash seal",
        "source_labels_used_in_objective": False,
        "external_calls": 0,
    }
    atomic_json(match / "search-freeze.json", policy)
    update_status(match, "running", phase="fit_features", real_target_inference_started=False)
    extractor = Extractor(passage)
    target_wave = read_packed(fit_wave_path, passage)
    target_features = extractor(target_wave)
    objective = Objective(extractor, target_features)
    np.save(match / "fit-target-features.npy", target_features, allow_pickle=False)
    atomic_json(match / "fit-target-evidence.json", {
        "packed_audio_sha256": digests(target_wave), "feature_sha256": digests(target_features),
        "notes": objective.describe(target_features)["notes"],
    })
    search = Search(match, objective, passage, args.workers, deadline)
    rng = np.random.default_rng(SEED)
    known = TRAIN_PER_ENGINE + GLOBAL_PER_ENGINE + SYNTHETIC_VALIDATION_PER_ENGINE
    common = np.stack([radical_inverse(known, radix) for radix in (2, 3, 5)], axis=1)
    base = {engine: (common + rng.random(3)) % 1.0 for engine in ENGINES}
    try:
        pilot = search.schedule(
            [(engine, (0.5, 0.5, 0.5)) for engine in ENGINES], "fit_pilot", batch_size=1
        )
        if not search.scored:
            raise RuntimeError("No engine passed the real target pilot")
        calibration = float(np.quantile([r["worker_seconds"] for r in pilot if r["score"] is not None], 0.90))
        reserve_final = max(110, calibration * len(ENGINES) * 10 / args.workers + 30)
        train_budget = min(
            TRAIN_PER_ENGINE,
            max(80, int(search.remaining * args.workers * 0.29 / (len(ENGINES) * max(calibration, 0.02)))),
        )
        training = search.schedule(
            blocks(base, ENGINES, 0, train_budget), "learned_corpus",
            reserve=max(reserve_final + 180, search.remaining * 0.46),
        )
        bank = build_bank(training)
        model_path = match / "fit-model.npz"
        models = {
            f"{key}_{i}": array for i, (knobs, features) in enumerate(bank.values())
            for key, array in (("knobs", knobs), ("features", features))
        }
        np.savez_compressed(model_path, engines=np.array(list(bank)), **models)
        atomic_json(match / "model-freeze.json", {
            "frozen_utc": now(), "model_sha256": sha256(model_path),
            "train_render_counts": {engine: len(values[0]) for engine, values in bank.items()},
            "learning_inputs": "dry MiniFreak V rendered from fit-MIDI register and timing",
            "target_audio_used_to_train": False,
        })
        validation = search.schedule(
            blocks(base, ENGINES, known - SYNTHETIC_VALIDATION_PER_ENGINE, known),
            "synthetic_validation", reserve=reserve_final + 100,
        )
        validation_result = synthetic_validation(bank, validation, extractor, search, reserve_final + 50)
        atomic_json(match / "synthetic-validation.json", validation_result)
        search.schedule(proposals_for_model(bank, objective), "learned_proposal", reserve=reserve_final + 25)
        cost = max(float(np.quantile(search.task_seconds[-1000:], 0.80)), 0.02)
        global_budget = min(
            GLOBAL_PER_ENGINE, max(0, int((search.remaining - reserve_final) * args.workers * 0.66 /
                                         (len(ENGINES) * cost))),
        )
        search.schedule(
            blocks(base, ENGINES, train_budget, train_budget + global_budget),
            "global_multistart", reserve=max(reserve_final, search.remaining * 0.28),
        )
        convergence = []
        stable_passes = 0
        for round_index, (budget, count, scale) in enumerate(
            zip(LOCAL_ROUNDS, FINALIST_ENGINES, LOCAL_SCALES, strict=True), 1
        ):
            per_engine = [ranked[0] for engine in ENGINES if (ranked := search.ranked(engine))]
            per_engine.sort(key=lambda row: (row["score"], row["attempt_id"]))
            prioritized = [item["engine"] for item in per_engine[:count]]
            before = per_engine[0]["score"]
            search.schedule(
                local_proposals(search, prioritized, budget, scale, rng),
                f"fit_local_{round_index}", reserve=reserve_final,
            )
            stage = search.stages[-1]
            after = search.ranked()[0]["score"]
            convergence.append({
                "round": round_index, "knob_scale": scale, "engines": prioritized,
                "initial_best_score": before, "ending_best_score": after,
                "score_improvement": before - after, "attempts": stage["attempted"],
                "planned_attempts": stage["planned_attempts"],
            })
            if 0 < stage["attempted"] < stage["planned_attempts"] or search.remaining <= reserve_final:
                search.stop_reason = "fit_time_cap_reserved_final_confirmation"
                break
            if scale <= 0.001:
                stable_passes = stable_passes + 1 if before - after < CONVERGENCE_CHANGE else 0
                if stable_passes == 2:
                    search.stop_reason = "two_fine_passes_below_score_change_threshold"
                    break
        atomic_json(match / "convergence.json", convergence)
        finalists = confirm_finalists(search)
        winner = finalists[0]
        preset_path = match / "selected.vstpreset"
        preset_path.write_bytes(host.preset_bytes(winner["engine"], winner["knobs"]))
        ranked = search.ranked()
        atomic_json(match / "fit-ranking.json", {
            "finalists_ranked_by_repeat_median": finalists,
            "best_single_pass_by_engine": {
                engine: (rows[0] if (rows := search.ranked(engine)) else None) for engine in ENGINES
            },
            "best_single_pass_top_120": ranked[:120], "stages": search.stages,
            "total_attempts": search.completed, "failed_attempts": search.errors,
        })
        result = {
            "schema": "minifreak-dry-snippet-selection/v1",
            "selected_utc": now(),
            "engine": winner["engine"],
            "knobs": list(winner["knobs"]),
            "normalized_state_keys": KNOB_KEYS,
            "engine_control_labels": host.labels[winner["engine"]],
            "fit_confirmation_median": winner["fit_confirmation_median"],
            "fit_confirmation_scores": winner["fit_confirmation_scores"],
            "chosen_attempt_id": winner["attempt_id"],
            "total_attempts": search.completed,
            "failed_attempts": search.errors,
            "accepted_target_scores": len(search.scored),
            "competition_finalists_with_complete_rerenders": len(finalists),
            "elapsed_s": round(search.elapsed, 3),
            "stop_reason": search.stop_reason,
            "worker_pool_restarts": search.pool_restarts,
            "convergence": convergence,
            "engines_offered": len(ENGINES),
            "engines_with_valid_scores": sum(bool(search.ranked(name)) for name in ENGINES),
            "stages": search.stages,
            "fit_winner_diff_to_next": (
                finalists[1]["fit_confirmation_median"] - winner["fit_confirmation_median"]
                if len(finalists) > 1 else None
            ),
            "pilot_result_by_engine": {item["engine"]: item["score"] for item in pilot},
            "search_freeze_sha256": sha256(match / "search-freeze.json"),
            "model_sha256": sha256(model_path),
            "attempts_sha256": sha256(match / "attempts.ndjson"),
            "selected_vstpreset_sha256": sha256(preset_path),
            "never_read_heldout_before_selection": True,
        }
        selected_path = match / "selection.json"
        atomic_json(selected_path, result)
        atomic_text(match / "selection.sha256", sha256(selected_path) + "\n")
        update_status(match, "selected", phase="selection_sealed", selection_sha256=sha256(selected_path),
                      engine=winner["engine"], total_attempts=search.completed)
    finally:
        search.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--deadline-utc", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--phase", choices=("search", "evaluate"), required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve(strict=True)
    match = run / "match"
    match.mkdir(exist_ok=True)
    if args.workers < 1:
        parser.error("At least one worker is required")
    deadline = datetime.fromisoformat(args.deadline_utc.replace("Z", "+00:00"))
    if deadline.tzinfo is None:
        parser.error("Deadline must include an explicit UTC offset")
    try:
        if args.phase == "search":
            if (match / "attempts.ndjson").exists() or (match / "selection.json").exists():
                raise FileExistsError("Search match directory contains an existing scoring run")
            search_phase(args, run, match, deadline)
        else:
            from match_delivery import evaluate_phase

            evaluate_phase(run, match, deadline)
    except BaseException as exc:
        update_status(match, "failed", phase=args.phase, error=f"{type(exc).__name__}: {exc}",
                      traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
