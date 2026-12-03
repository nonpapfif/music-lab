"""Explicit full-cohort baseline refresh; never used to forgive an acceptance failure."""

from .core import aggregate, digest, load


def case_map(items):
    result = {}
    for row in items:
        key = (row["cohort"], row["id"])
        if key in result:
            raise ValueError(f"Duplicate frozen case: {key}")
        result[key] = row["expected"]
    return result


def validate_inventory(previous, current):
    """Allow explicitly added coverage, never replacement of existing truth or inputs."""
    for path, checksum in previous["files"].items():
        if current["files"].get(path) != checksum:
            raise ValueError(f"Existing frozen input removed or changed: {path}")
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


def invariant_failures(area, rows):
    """A baseline refresh may record reviewed accuracy trade-offs, not invalid artifacts."""
    failures = []
    for row in rows:
        for name, value in row["actual"].items():
            target = None
            if area == "alias-equivalence" or name == "parity":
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
    noise = dict(prior["noise"])
    for mode in ("fast", "full"):
        rows = [
            {**row, "expected": value, "actual": value}
            for row in inventory[mode]
            for value in (items[(row["cohort"], row["id"])],)
        ]
        metrics = aggregate(rows)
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
        "noise_basis": prior["noise_basis"],
    }


def baseline_changes(previous, current):
    """Record both gains and losses, with native metric units and scored counts."""
    changes = {}
    for area, entry in current["areas"].items():
        area_changes = {}
        for mode, summary in entry["baseline"].items():
            old = previous["areas"][area]["baseline"][mode]["metrics"]
            changed = {}
            for metric in sorted(old.keys() | summary["metrics"].keys()):
                before = old.get(metric)
                new = summary["metrics"].get(metric)
                if before != new:
                    changed[metric] = {"previous": before, "current": new}
            if changed:
                area_changes[mode] = changed
        if area_changes:
            changes[area] = area_changes
    return changes
