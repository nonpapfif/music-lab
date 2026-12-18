"""Explicit full-cohort baseline refresh; never used to forgive an acceptance failure."""

import os
import re
from copy import deepcopy
from shutil import copyfileobj

from .core import aggregate, digest, load, remap, write


def case_map(items):
    result = {}
    for row in items:
        key = (row["cohort"], row["id"])
        if key in result:
            raise ValueError(f"Duplicate frozen case: {key}")
        result[key] = row["expected"]
    return result


def respell(mapping, fix=lambda value: value):
    result = {}
    for path, value in mapping.items():
        key = remap(path)
        if key in result:
            raise ValueError(f"Duplicate path after remap: {key}")
        result[key] = fix(value)
    return result


def respell_receipt(receipt):
    return {**receipt, "previous": remap(receipt["previous"])}


def validate_inventory(previous, current):
    """Allow explicitly added coverage, never replacement of existing truth or inputs."""
    files = respell(current["files"])
    for path, checksum in respell(previous["files"]).items():
        if files.get(path) != checksum:
            raise ValueError(f"Existing frozen input removed or changed: {path}")
    successors = respell(current.get("receipt_successors", {}), respell_receipt)
    for path, receipt in respell(previous.get("receipt_successors", {}), respell_receipt).items():
        if successors.get(path) != receipt:
            raise ValueError(f"Existing reviewed receipt successor changed: {path}")
    for mode in ("full", "fast"):
        before, after = case_map(previous[mode]), case_map(current[mode])
        for key, metrics in before.items():
            if key not in after:
                raise ValueError(f"Existing held-out {mode} case removed: {key}")
            for metric, value in metrics.items():
                if metric not in after[key] or after[key][metric] != value:
                    raise ValueError(f"Historical case metric changed: {key}/{metric}")


def receipt_items(inventory, recorded, area):
    if recorded["area"] != area or recorded["mode"] != "full" or recorded["injected"]:
        raise ValueError("Current-master baseline must be a normal full replay")
    old = case_map(inventory["full"])
    current = {}
    for row in recorded["items"]:
        key = (row["cohort"], row["id"])
        if key in current or key not in old or row["expected"] != old[key]:
            raise ValueError("Current-master receipt uses a different frozen case")
        if row["actual"].keys() != old[key].keys():
            raise ValueError("Current-master baseline has different metrics")
        current[key] = row["actual"]
    if current.keys() != old.keys():
        raise ValueError("Current-master baseline is missing frozen cases")
    aggregate(recorded["items"])  # Validate finite values and metric identities.
    return current


def new_coverage_failures(previous, rows):
    """New gates must reproduce predecessor receipts exactly before adoption."""
    known = case_map(previous["full"]) if previous else {}
    failures = []
    for row in rows:
        prior = known.get((row["cohort"], row["id"]), {})
        for name, expected in row["expected"].items():
            if name not in prior and row["actual"].get(name) != expected:
                failures.append(
                    f"New coverage differs from predecessor: {row['cohort']}/{row['id']}/{name}: "
                    f"{row['actual'].get(name)} != {expected}"
                )
    return failures


def invariant_failures(area, rows):
    """A baseline refresh may record reviewed accuracy trade-offs, not invalid artifacts."""
    failures = []
    for row in rows:
        for name, value in row["actual"].items():
            target = None
            if area == "alias-equivalence" or name in {
                "parity",
                "evidence_sealed",
                "resume_identical",
                "key_schedule_equal",
                "notes_admitted_equal",
                "guitar_unchanged",
                "route_equal",
                "route_method_equal",
                "config_sha256_equal",
                "scores_equal",
                "winner_equal",
                "other_effects_equal",
                "pad_unchanged",
            }:
                target = 1.0
            elif name.endswith(("physical_violations", "/violations")):
                target = 0.0
            if target is not None and value != target:
                failures.append(f"{row['cohort']}/{row['id']}/{name}: {value} != {target}")
    return failures


def master_entry(area, data, output, master, prior):
    inv_path, result_path = output / "inventory.json", output / "result.json"
    inventory, recorded = load(inv_path), load(result_path)
    if not recorded.get("refresh") or recorded.get("invariant_failures"):
        raise ValueError(f"Invalid refresh receipt: {area}")
    if recorded["inventory_sha256"] != digest(inv_path):
        raise ValueError(f"Refresh inventory hash mismatch: {area}")
    items = receipt_items(inventory, recorded, area)
    modes = {}
    noise = dict(prior["noise"] if prior else {})
    for mode in ("fast", "full"):
        rows = [
            {**row, "expected": value, "actual": value}
            for row in inventory[mode]
            for value in (items[(row["cohort"], row["id"])],)
        ]
        metrics = aggregate(rows) if rows else {}
        modes[mode] = {
            "cases": len(rows),
            "metrics": {
                key: {"value": row["expected"], "n": row["expected_n"]}
                for key, row in metrics.items()
            },
        }
        for key in metrics:
            noise.setdefault(key, 1e-9)
    return {
        "inventory": str(inv_path.relative_to(data)),
        "sha256": digest(inv_path),
        "baseline": modes,
        "current_receipt": {
            "path": str(result_path.relative_to(data)),
            "sha256": digest(result_path),
            "baseline_commit": master,
        },
        "noise": noise,
        "noise_basis": prior["noise_basis"]
        if prior
        else "Exact frozen predecessor replay; 1e-9 floor",
    }


def adopted_items(entry, data, area):
    path = data / entry["inventory"]
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Frozen inventory changed: {path}")
    inventory = load(path)
    if "current_receipt" not in entry:
        return case_map(inventory["full"])
    override = entry["current_receipt"]
    path = data / override["path"]
    if digest(path) != override["sha256"]:
        raise ValueError(f"Current-master baseline receipt changed: {path}")
    return receipt_items(inventory, load(path), area)


def receipt_metrics(entry, data, items):
    """Derive aggregate values from the adopted receipt, not claimed summaries."""
    inventory = load(data / entry["inventory"])
    return {
        mode: {
            key: {"value": metric["actual"], "n": metric["actual_n"]}
            for key, metric in aggregate(
                [
                    {**row, "expected": value, "actual": value}
                    for row in inventory[mode]
                    for value in (items[(row["cohort"], row["id"])],)
                ]
            ).items()
        }
        if inventory[mode]
        else {}
        for mode in ("fast", "full")
    }


def baseline_changes(previous, current, data):
    """Compare full adopted case eligibility as well as fast/full aggregate values."""
    changes = {}
    for area, entry in current["areas"].items():
        prior = previous["areas"].get(area)
        area_changes = {}
        before = adopted_items(prior, data, area) if prior else {}
        after = adopted_items(entry, data, area)
        before_aggregate = (
            receipt_metrics(prior, data, before) if prior else {"fast": {}, "full": {}}
        )
        after_aggregate = receipt_metrics(entry, data, after)
        for mode, current_metrics in after_aggregate.items():
            old = before_aggregate[mode]
            changed = {}
            for metric in sorted(old.keys() | current_metrics.keys()):
                prior_value = old.get(metric)
                new = current_metrics.get(metric)
                if prior_value != new:
                    changed[metric] = {"previous": prior_value, "current": new}
            if changed:
                area_changes[mode] = changed
        eligibility = []
        item_changes = []
        for (cohort, case_id), metrics in sorted(before.items()):
            current_metrics = after[(cohort, case_id)]
            for metric, value in sorted(metrics.items()):
                new = current_metrics[metric]
                if value == new:
                    continue
                change = {
                    "cohort": cohort,
                    "id": case_id,
                    "metric": metric,
                    "previous": value,
                    "current": new,
                }
                if (value is None) != (new is None):
                    eligibility.append(change)
                else:
                    item_changes.append(change)
        old_successors = (
            load(data / prior["inventory"]).get("receipt_successors", {}) if prior else {}
        )
        successors = load(data / entry["inventory"]).get("receipt_successors", {})
        added = {
            path: receipt for path, receipt in successors.items() if path not in old_successors
        }
        if added:
            area_changes["receipt_successors"] = added
        if eligibility:
            area_changes["eligibility_changes"] = eligibility
        if item_changes:
            area_changes["item_metric_changes"] = item_changes
        if area_changes:
            changes[area] = area_changes
    return changes


def value_changes(changes):
    """Count changes in each mode independently; None transitions are eligibility changes."""
    aggregate_drops = []
    aggregate_increases = []
    item_drops = 0
    item_increases = 0
    for area, detail in changes.items():
        for mode in ("fast", "full"):
            for metric, pair in detail.get(mode, {}).items():
                before, after = pair["previous"], pair["current"]
                if before is None or after is None:
                    continue
                a, b = before["value"], after["value"]
                if a is None or b is None or a == b:
                    continue
                target = aggregate_drops if b < a else aggregate_increases
                target.append(
                    {
                        "area": area,
                        "mode": mode,
                        "metric": metric,
                        "previous": a,
                        "current": b,
                    }
                )
        for pair in detail.get("item_metric_changes", []):
            if pair["current"] < pair["previous"]:
                item_drops += 1
            else:
                item_increases += 1
    return aggregate_drops, aggregate_increases, item_drops, item_increases


def persist_baseline(candidate, data):
    """Copy accepted receipts into permanent, content-checked baseline storage."""
    source_commit = candidate.get("baseline_source_commit", candidate.get("baseline_commit"))
    if not isinstance(source_commit, str) or not re.fullmatch(r"[0-9a-f]{7,40}", source_commit):
        raise ValueError("Baseline needs an immutable source commit")
    destination = data / "accuracy-suite/baselines" / source_commit[:7]
    permanent = deepcopy(candidate)
    copies = []
    for area, entry in permanent["areas"].items():
        receipt = entry["current_receipt"]
        for record, field, name in (
            (entry, "inventory", "inventory.json"),
            (receipt, "path", "result.json"),
        ):
            source = data / record[field]
            checksum = record["sha256"]
            target = destination / area / name
            if digest(source) != checksum:
                raise ValueError(f"Refresh receipt changed: {source}")
            if target.exists() and digest(target) != checksum:
                raise FileExistsError(f"Permanent baseline differs: {target}")
            copies.append((source, target, checksum))
            record[field] = str(target.relative_to(data))
    for source, target, checksum in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with target.open("xb") as stream, source.open("rb") as original:
                copyfileobj(original, stream)
        except FileExistsError:
            # An identical receipt may have been published already.
            pass
        if digest(target) != checksum:
            raise ValueError(f"Permanent baseline copy differs: {target}")
    return permanent


def adopt_refresh(
    previous,
    candidate,
    data,
    output,
    lock_path,
    previous_sha,
    *,
    accept=False,
    accept_value_decreases=False,
):
    """Publish review before replacing the lock; reject unapproved metric losses."""
    changes = baseline_changes(previous, candidate, data)
    count = sum(len(area.get("eligibility_changes", [])) for area in changes.values())
    drops, increases, item_drops, item_increases = value_changes(changes)
    for change in drops:
        print(
            f"Decreased aggregate {change['area']}/{change['mode']}/{change['metric']}: "
            f"{change['previous']} -> {change['current']}",
            flush=True,
        )
    write(output / "baseline-changes.json", changes)
    result = {
        "baseline_changes": str(output / "baseline-changes.json"),
        "eligibility_change_count": count,
        "eligibility_changes_accepted": bool(count and accept),
        "aggregate_value_decrease_count": len(drops),
        "aggregate_value_increase_count": len(increases),
        "item_value_decrease_count": item_drops,
        "item_value_increase_count": item_increases,
        "accept_value_decreases": accept_value_decreases,
        "accepted_value_decreases": [],
        "refresh_adopted": False,
    }
    if count and not accept:
        result["refresh_rejected"] = (
            "Scoring eligibility changed; inspect baseline-changes.json before explicitly "
            "rerunning with --accept-eligibility-changes"
        )
        write(output / "baseline-candidate.json", candidate)
        return result
    if drops and not accept_value_decreases:
        result["refresh_rejected"] = (
            "Aggregate values decreased; inspect baseline-changes.json before explicitly "
            "rerunning with --accept-value-decreases"
        )
        write(output / "baseline-candidate.json", candidate)
        return result
    for area, entry in candidate["areas"].items():
        actual = receipt_metrics(entry, data, adopted_items(entry, data, area))
        if any(entry["baseline"][mode]["metrics"] != metrics for mode, metrics in actual.items()):
            result["refresh_rejected"] = f"Candidate aggregate summary differs from receipt: {area}"
            write(output / "baseline-candidate.json", candidate)
            return result
    if digest(lock_path) != previous_sha:
        raise ValueError("Prior lock changed during refresh; candidate not adopted")
    candidate = persist_baseline(candidate, data)
    if digest(lock_path) != previous_sha:
        raise ValueError("Prior lock changed while copying receipts; candidate not adopted")
    write(output / "baseline-candidate.json", candidate)
    pending = lock_path.with_suffix(".json.pending")
    write(pending, candidate)
    os.replace(pending, lock_path)
    result["refresh_adopted"] = True
    result["accepted_value_decreases"] = drops if accept_value_decreases else []
    result["refreshed_lock_sha256"] = digest(lock_path)
    return result
