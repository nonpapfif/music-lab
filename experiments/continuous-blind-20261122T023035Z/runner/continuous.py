"""Run versioned synthetic learning and fixed, disjoint paired factory generations."""

import datetime
import fcntl
import os
import secrets
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))

from banks import VERSION, build
from cases import case_run, trusted_stage, verify_first
from processes import ROOT
from core import atomic_bytes, atomic_json, file_digest, read_json
from model_fit import encode_fit, fit_models, read_banks

ROLES = ("bass", "lead", "pluck", "pad")
PILOT_BUDGET = 56
PRODUCTION_BUDGET = 224
MIN_ABSOLUTE_GAIN = .005
WIN_THRESHOLD = 7
POOL_RECHECK_INTERVAL = 8
RESERVOIR_REVISIONS = 3
MODELS = ROOT / "models"


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def status_writer(file, mode, extra=None):
    def record(status):
        atomic_json(file, {
            "mode": mode, "controller_pid": os.getpid(), "updated_utc": stamp(),
            **(extra or {}), **status,
        })
    return record


def frozen(path, data):
    if path.is_file():
        if read_json(path) != data:
            raise RuntimeError(f"Frozen plan changed: {path}")
        return data
    atomic_json(path, data)
    path.chmod(0o400)
    return data


def model_path(name):
    return MODELS / f"{name}.json"


def digest_model(name):
    path = model_path(name)
    return {"identifier": name, "sha256": file_digest(path)}


def load_model(reference):
    path = model_path(reference["identifier"])
    if file_digest(path) != reference["sha256"]:
        raise RuntimeError("The frozen deployment model changed")
    return read_json(path)


def init_incumbent():
    MODELS.mkdir(mode=0o700, parents=True, exist_ok=True)
    identifier = "legacy-36-v1"
    frozen(model_path(identifier), {
        "version": identifier, "model_strategy": "old",
        "banks": [], "profile": {"revision": 0},
        "description": "Archived 36-control kNN and local proposals; matched public metric final",
    })
    return digest_model(identifier)


def extended_model(revision, base, rolling, profile, purpose):
    identifier = f"corpus-{purpose}-{revision:05d}"
    by_version = {base["revision"]: base, **{item["revision"]: item for item in rolling}}
    bank = [shard for snapshot in by_version.values() for shard in snapshot["contexts"].values()]
    descriptor = model_path(identifier)
    weights_file = MODELS / f"{identifier}.npz"
    links = [ROOT / shard["database"] for shard in bank]
    if any(file_digest(path) != shard["sha256"] for path, shard in zip(links, bank, strict=True)):
        raise RuntimeError("Reusable corpus changed before fitting")
    if not weights_file.is_file():
        rows, engines = read_banks(links)
        atomic_bytes(weights_file, encode_fit(fit_models(rows, engines)))
        weights_file.chmod(0o400)
    frozen(descriptor, {
        "version": identifier, "model_strategy": "corpus",
        "banks": bank, "profile": profile,
        "regressor": {"path": str(weights_file.relative_to(ROOT)), "sha256": file_digest(weights_file)},
        "description": "Versioned synthetic nearest neighbors and measured single/pair residual edits",
    })
    return digest_model(identifier)


def update_reservoir(current, snapshot):
    distinct = [old for old in current if old["revision"] != snapshot["revision"]]
    return [*distinct, snapshot][-RESERVOIR_REVISIONS:]


def default_profile(revision):
    return {"revision": revision, "delta_interval": 7, "modulation_interval": 9}


def load_plan(folder, kind, comparison_count):
    plan_file = folder / "plan.json"
    if plan_file.is_file():
        return read_json(plan_file)
    chosen = []
    if kind == "pilot":
        roles = [("pad", "pilot"), ("bass", "pilot")]
    elif kind == "pilot-final":
        roles = [("lead", "technical-verification")]
    elif kind == "pilot-reuse":
        roles = [("pluck", "persisted-model-verification")]
    else:
        official = [(role, "evaluation") for role in ROLES for _ in range(comparison_count)]
        secrets.SystemRandom().shuffle(official)
        roles = [(role, "development") for role in ROLES] + official
    for index, (role, split) in enumerate(roles, start=1):
        chosen.append({
            "case": f"case-{index:02d}", "role": role,
            "split": split, "pair_seed": secrets.randbits(63),
        })
    return frozen(plan_file, chosen)


def prepare_plan(folder, plan, record, wait_disk):
    for item in plan:
        wait_disk()
        location = folder / item["case"]
        if (location / "prepared.json").is_file():
            continue
        record({"stage": "preparing_new_blind_case", "case": location.name})
        if not trusted_stage(location, "prepare", item["role"], item["split"]):
            return False
    return True


def compare(folder, items, references, budget, record, wait_disk):
    models = {side: load_model(model) for side, model in references.items()}
    results = []
    for row in items:
        wait_disk()
        case = folder / row["case"]
        frozen(case / "comparison.json", {"models": references, "objective_budget": budget,
                                         "pair_seed": row["pair_seed"]})
        outcome = case_run(case, budget, row["pair_seed"], models, record)
        results.append({"case": row["case"], "category": outcome["category"],
                        "scores": outcome["objective_distance"]})
    return results


def improvement(row, split):
    metrics = row["scores"][split]
    return metrics["incumbent"]["median"] - metrics["challenger"]["median"]


def promotion_decision(rows):
    if Counter(row["category"] for row in rows) != dict.fromkeys(ROLES, 2):
        raise RuntimeError("Promotion requires a balanced held-out set")
    margins = [improvement(row, "heldout") for row in rows]
    wins = sum(value > 0 for value in margins)
    category_gains = {
        role: median(improvement(row, "heldout") for row in rows if row["category"] == role)
        for role in ROLES
    }
    accepted = wins >= WIN_THRESHOLD and median(margins) >= MIN_ABSOLUTE_GAIN and (
        min(category_gains.values()) >= -.015 and min(margins) > -.07
    )
    return {
        "promoted": accepted, "balanced_heldout_cases": len(rows), "wins": wins,
        "minimum_wins": WIN_THRESHOLD, "median_improvement": median(margins),
        "minimum_median_improvement": MIN_ABSOLUTE_GAIN, "per_role_improvement": category_gains,
        "heldout_individual_improvement": dict(zip((row["case"] for row in rows), margins, strict=True)),
    }


def tuning_from_development(folder, rows, revision):
    profile = default_profile(revision)
    routes = {"delta": [], "modulation": []}
    for row in rows:
        adaptation = read_json(folder / row["case"] / "challenger/sealed/adaptation.json")
        records = {
            "delta": adaptation["numeric_measured_deltas"],
            "modulation": [item for item in adaptation["residual_route_examples"]
                           if item["route"] == "modulation"],
        }
        for name, items in records.items():
            for item in items:
                if item["actual_candidate_public_distance"] is not None:
                    routes[name].append(item["before_public_distance"]
                                        - item["actual_candidate_public_distance"])
    for label in routes:
        deltas = routes[label]
        key = f"{label}_interval"
        if len(deltas) >= 3:
            profile[key] = max(3, profile[key] - 2) if median(deltas) > 0 else profile[key] + 2
    return profile, {label: {"samples": len(delta),
                             "median_public_improvement": median(delta) if delta else None}
                     for label, delta in routes.items()}


def run_pilot(kind):
    file = ROOT / "runner" / f"{kind}-status.json"
    record = status_writer(file, kind)
    folder = ROOT / kind
    folder.mkdir(mode=0o700, exist_ok=True)
    incumbent = init_incumbent()
    base = build(0, lambda state: record({**state, "stage": "build_initial_corpus"}))
    challenger = extended_model(
        0, base, [], default_profile(0), "persisted-validation" if kind == "pilot-final" else kind
    )
    plan = load_plan(folder, kind, 1)
    if not prepare_plan(folder, plan, record, lambda: None):
        raise RuntimeError("The paired pilot could not draw both fresh roles")
    results = compare(folder, plan, {"incumbent": incumbent, "challenger": challenger},
                      PILOT_BUDGET, record, lambda: None)
    report = {
        "stage": "complete", "paired_cases": len(results), "render_budget_per_side": PILOT_BUDGET,
        "same_frozen_challenger": challenger, "distinct_cases": [
            {"case": row["case"], "public_improvement": improvement(row, "public"),
             "heldout_improvement": improvement(row, "heldout")}
            for row in results
        ],
    }
    frozen(folder / "report.json", report)
    record(report)


def bank_status(record):
    return lambda state: record({**state, "stage": "training_synthetic_corpus"})


def wait_for_storage(record):
    from service_admin import storage_ok

    while not storage_ok(ROOT):
        record({"stage": "storage_pause", "low_watermark_gib": 30})
        time.sleep(60)


def synthetic_cleanup(directory, active):
    held = {entry["database"] for snapshot in active for entry in snapshot["contexts"].values()}
    keep = set(sorted(MODELS.glob("corpus-synthetic-only-*.json"))[-RESERVOIR_REVISIONS:])
    for descriptor in MODELS.glob("*.json"):
        model = read_json(descriptor)
        if descriptor in keep or not model["version"].startswith("corpus-synthetic-only-"):
            held.update(entry["database"] for entry in model["banks"])
    for manifest in sorted(directory.glob("bank-1??????/manifest.json")):
        meta = read_json(manifest)
        for context, entry in meta["contexts"].items():
            path = ROOT / entry["database"]
            intended = manifest.parent / context / "work/features.sqlite3"
            if (path == intended and entry["database"] not in held and path.is_file()
                    and not path.is_symlink() and file_digest(path) == entry["sha256"]):
                path.unlink()
    for descriptor in MODELS.glob("corpus-synthetic-only-*.json"):
        if descriptor in keep:
            continue
        artifact = read_json(descriptor).get("regressor")
        if artifact:
            path = ROOT / artifact["path"]
            if path.parent == MODELS and path.is_file() and file_digest(path) == artifact["sha256"]:
                path.unlink()


def verify_pilot():
    for name in ("pilot-final", "pilot-reuse"):
        anchor = ROOT / name
        report = read_json(anchor / "report.json")
        case = anchor / "case-01"
        result = read_json(case / "results/result.json")
        if report["paired_cases"] != 1 or not result["readback_passed"]:
            raise RuntimeError("The paired validation did not pass")
        for side in ("incumbent", "challenger"):
            sealed = case / side / "sealed"
            first = verify_first(case, side, sealed, PILOT_BUDGET)
            if result["first_sha256"][side] != first["candidate_sha256"]:
                raise RuntimeError("The paired pilot evaluation had different inputs")
        events = read_json(case / "challenger/sealed/adaptation.json")
        if not any(item.get("register_gate_examples") and
                   item.get("actual_candidate_public_distance") is not None
                   for item in events["numeric_measured_deltas"]):
            raise RuntimeError("Paired pilot did not use measured control adaptation")
        if name == "pilot-reuse":
            model = load_model(report["same_frozen_challenger"])
            usage = read_json(case / "challenger/work/model.json")
            artifact = model["regressor"]
            if (usage["fitted_engine_jacobians"] != 23
                    or usage["reused_fitted_model"]["sha256"] != artifact["sha256"]
                    or file_digest(ROOT / artifact["path"]) != artifact["sha256"]):
                raise RuntimeError("The numeric model reuse smoke is not bound to its fitted weights")


def run_service():
    from service_admin import verify_deployment

    verify_deployment()
    verify_pilot()
    control = ROOT / "runner"
    record = status_writer(control / "status.json", "production")
    ledger = control / "generation-state.json"
    initial = init_incumbent()
    wait_for_storage(record)
    base = build(0, bank_status(record))
    if not ledger.exists():
        atomic_json(ledger, {"next_generation": 1, "champion": initial, "pool_exhausted": False,
                             "synthetic_round": 0, "rolling_corpus": []})
    while True:
        state = read_json(ledger)
        rank = state["next_generation"]
        incumbent = state["champion"]
        record = status_writer(control / "status.json", "production", {
            "generation": rank, "champion": incumbent,
        })
        wait_for_storage(record)
        generation = ROOT / "generations" / f"g-{rank:04d}"
        cases = generation / "cases"
        cases.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not state["pool_exhausted"]:
            shard = build(rank, bank_status(record))
            rolling = update_reservoir(state["rolling_corpus"], shard)
            plan = load_plan(generation, "production", 2)
            if not prepare_plan(cases, plan, record, lambda: wait_for_storage(record)):
                state.update({"pool_exhausted": True, "rolling_corpus": rolling})
                atomic_json(ledger, state)
                record({"stage": "factory_pool_exhausted_synthetic_continues"})
                continue
            dev = [item for item in plan if item["split"] == "development"]
            heldout = [item for item in plan if item["split"] == "evaluation"]
            base_model = extended_model(rank, base, rolling, default_profile(rank), "development")
            dev_scores = compare(cases, dev, {"incumbent": incumbent, "challenger": base_model},
                                 PRODUCTION_BUDGET, record, lambda: wait_for_storage(record))
            profile, learning = tuning_from_development(cases, dev_scores, rank)
            challenger = extended_model(rank, base, rolling, profile, "evaluation")
            frozen(generation / "frozen-evaluation.json", {
                "paired_render_budget": PRODUCTION_BUDGET,
                "cases": [item["case"] for item in heldout],
                "models": {"incumbent": incumbent, "challenger": challenger},
                "selection_already_fixed": True, "public_development_learning": learning,
                "prepared_input_record_hashes": {
                    item["case"]: file_digest(cases / item["case"] / "prepared.json")
                    for item in heldout
                },
                "criteria": {"minimum_wins": WIN_THRESHOLD, "minimum_median": MIN_ABSOLUTE_GAIN},
            })
            result = compare(cases, heldout, {"incumbent": incumbent, "challenger": challenger},
                             PRODUCTION_BUDGET, record, lambda: wait_for_storage(record))
            decision = promotion_decision(result)
            champion = challenger if decision["promoted"] else incumbent
            frozen(generation / "decision.json", {
                **decision, "incumbent": incumbent, "challenger": challenger, "champion": champion,
            })
            atomic_json(ledger, {**state, "next_generation": rank + 1, "champion": champion, "rolling_corpus": rolling})
            record({"stage": "generation_decided", **decision, "champion": champion})
            continue
        synthetic_round = state["synthetic_round"] + 1
        pool_dir = ROOT / "datasets" / VERSION
        pure_rank = 1000000 + synthetic_round
        pure = build(pure_rank, bank_status(record))
        rolling = update_reservoir(state["rolling_corpus"], pure)
        model = extended_model(pure_rank, base, rolling, default_profile(pure_rank), "synthetic-only")
        state = {**state, "synthetic_round": synthetic_round,
                 "rolling_corpus": rolling, "synthetic_model": model}
        atomic_json(ledger, state)
        synthetic_cleanup(pool_dir, rolling)
        record({"stage": "synthetic_only", "synthetic_round": synthetic_round,
                "latest_synthetic_model": model, "official_promotion_suspended": True})
        if synthetic_round % POOL_RECHECK_INTERVAL == 0:
            atomic_json(ledger, {**state, "pool_exhausted": False})


def main():
    os.umask(0o077)
    mode = sys.argv[1]
    if mode not in ("pilot", "pilot-final", "pilot-reuse", "production"):
        raise ValueError("Expected pilot or production")
    with (ROOT / "runner/controller.lock").open("a") as controller:
        fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode != "production":
            run_pilot(mode)
        else:
            try:
                run_service()
            except Exception as error:
                log = ROOT / "runner" / "failure-state.json"
                previous = read_json(log) if log.is_file() else {}
                reason = str(error)
                streak = previous.get("consecutive", 0) + 1 if previous.get("reason") == reason else 1
                failure = {"stage": "retry_wait", "consecutive": streak, "reason": reason,
                           "retry_delay_seconds": min(300, 30 * streak)}
                atomic_json(log, failure)
                status_writer(ROOT / "runner/status.json", "production")(failure)
                print(f"Production stage failed: {reason}", file=sys.stderr, flush=True)
                time.sleep(failure["retry_delay_seconds"])
                raise


if __name__ == "__main__":
    main()
