"""Common frozen-cohort accounting for the local accuracy suite."""

import hashlib
import json
import math
import os
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


MOVED = json.loads(Path(__file__).with_name("20261203.json").read_text()).get("moved_from", {})


def remap(value):
    text = str(value)
    for old, new in MOVED.items():
        if text.startswith(old + "/"):
            return new + text[len(old) :]
    return value


def remapped(value):
    if isinstance(value, str):
        return str(moved(value)) if remap(value) != value else value
    if isinstance(value, list):
        return [remapped(v) for v in value]
    if isinstance(value, dict):
        return {remap(k): remapped(v) for k, v in value.items()}
    return value


def reachable(path):
    current = Path("/")
    for part in Path(remap(path)).parts[1:]:
        current = current / part
        if current.is_symlink():
            target = Path(remap(os.readlink(current)))
            current = target if target.is_absolute() else current.parent / target
    return current


def moved(value):
    path = Path(remap(value))
    return path if path.exists() or not path.is_absolute() else reachable(path)


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False, sort_keys=True)
        stream.write("\n")


@dataclass
class Case:
    cohort: str
    id: str
    expected: dict
    evaluate: Callable
    inputs: tuple = ()
    quick: bool = True


class Context:
    def __init__(self, root, assets, output, frozen=None, full=False, inject=False):
        self.root = root
        self.assets = assets
        self.output = output
        self.frozen = frozen
        self.full = full
        self.inject = inject
        self.hashes = {}
        self.cases = []
        self.fast_limit = 3
        self.fast_limits = {}
        self.receipt_successors = {}

    def file(self, path, expected=None):
        name = str(Path(remap(path)))
        path = moved(path)
        if name not in self.hashes:
            actual = digest(path)
            if expected is not None and actual != expected:
                raise ValueError(f"Original checksum mismatch: {path}")
            if self.frozen is not None and self.frozen["files"].get(name) != actual:
                raise ValueError(f"Frozen input missing or changed: {path}")
            self.hashes[name] = actual
        elif expected is not None and self.hashes[name] != expected:
            raise ValueError(f"Conflicting checksums: {path}")
        return path

    def mirror(self, root, name):
        base = self.output / "frozen" / hashlib.sha256(str(root).encode()).hexdigest()[:12]
        link = base / name
        if not link.is_symlink():
            base.mkdir(parents=True, exist_ok=True)
            link.symlink_to(moved(Path(root) / name))
        return base

    def view(self, root):
        base = self.output / "frozen" / hashlib.sha256(str(root).encode()).hexdigest()[:12]
        if base.exists():
            return base
        base.mkdir(parents=True)
        for entry in Path(root).iterdir():
            if entry.suffix == ".json":
                write(base / entry.name, remapped(load(entry)))
            else:
                (base / entry.name).symlink_to(moved(entry))
        return base

    def read(self, path):
        return load(self.file(path))

    def record_successor(self, previous, successor, changes, reason):
        previous = str(self.file(previous))
        successor = str(self.file(successor))
        self.receipt_successors[successor] = {
            "previous": previous,
            "previous_sha256": self.hashes[previous],
            "successor_sha256": self.hashes[successor],
            "reason": reason,
            "changes": changes,
        }

    def add(self, cohort, item_id, expected, evaluate, inputs=(), *, quick=True):
        self.cases.append(Case(cohort, item_id, expected, evaluate, tuple(inputs), quick))

    def selected(self, full):
        groups = defaultdict(list)
        for c in self.cases:
            groups[c.cohort].append(c)
        result = []
        for cohort, cases in sorted(groups.items()):
            if len({c.id for c in cases}) != len(cases):
                raise ValueError(f"Duplicate case ID in {cohort}")
            # Deterministic, performance-independent sampling of the frozen split.
            cases.sort(key=lambda c: hashlib.sha256(c.id.encode()).hexdigest())
            limit = self.fast_limits.get(cohort, self.fast_limit)
            result.extend(cases if full else [c for c in cases if c.quick][:limit])
        return result

    def inventory(self):
        for c in self.cases:
            for path, expected in c.inputs:
                self.file(path, expected)
        return {
            "files": self.hashes,
            "full": identity(self.selected(True)),
            "fast": identity(self.selected(False)),
            **({"receipt_successors": self.receipt_successors} if self.receipt_successors else {}),
        }

    def run(self):
        cases = self.selected(self.full)
        name = "full" if self.full else "fast"
        if self.frozen[name] != identity(cases):
            raise ValueError(f"{name} case identities or recorded metrics changed")
        rows = []
        for c in cases:
            for path, expected in c.inputs:
                self.file(path, expected)
            print(f"{c.cohort}: {c.id}", flush=True)
            current = c.evaluate()
            expected = self.frozen.get("current_items", {}).get((c.cohort, c.id), c.expected)
            row = {"cohort": c.cohort, "id": c.id, "expected": expected, "actual": current}
            if expected != c.expected:
                row["historical_expected"] = c.expected
            rows.append(row)
        return rows


def identity(cases):
    return [{"cohort": c.cohort, "id": c.id, "expected": c.expected} for c in cases]


def aggregate(rows):
    """All metrics are oriented with higher being better; preserve conditional counts."""
    groups = defaultdict(list)
    eligibility = defaultdict(list)
    for row in rows:
        if row["actual"].keys() - row["expected"].keys():
            raise ValueError(f"Unexpected metric for {row['cohort']}/{row['id']}")
        for name, value in row["expected"].items():
            actual = row["actual"].get(name)
            if name not in row["actual"]:
                raise ValueError(f"Missing metric {row['id']}/{name}")
            if actual is not None and not math.isfinite(actual):
                raise ValueError(f"Nonfinite metric {row['id']}/{name}")
            if value is not None and not math.isfinite(value):
                raise ValueError(f"Nonfinite baseline {row['id']}/{name}")
            key = f"{row['cohort']}/{name}"
            groups[key].append((value, actual))
            if (value is None) != (actual is None):
                eligibility[key].append(
                    {"id": row["id"], "expected": value is not None, "actual": actual is not None}
                )
    if not groups:
        raise ValueError("No scored metrics")
    result = {
        key: {
            "expected": mean(a for a, _ in pairs if a is not None)
            if any(a is not None for a, _ in pairs)
            else None,
            "actual": mean(b for _, b in pairs if b is not None)
            if any(b is not None for _, b in pairs)
            else None,
            "expected_n": sum(a is not None for a, _ in pairs),
            "actual_n": sum(b is not None for _, b in pairs),
            "cases": len(pairs),
            "expected_population_sd": pstdev(a for a, _ in pairs if a is not None)
            if any(a is not None for a, _ in pairs)
            else None,
            "actual_population_sd": pstdev(b for _, b in pairs if b is not None)
            if any(b is not None for _, b in pairs)
            else None,
        }
        for key, pairs in sorted(groups.items())
    }
    for key, changes in eligibility.items():
        result[key]["eligibility_changes"] = changes
    # Binary presence heads expose per-class hit rates. Recombine counts into the
    # published F1 and balanced recall, without using item-wise F1 averages.
    binary = {
        name.replace("/negative/", "/positive/")
        for name in result
        if "/positive/" in name or "/negative/" in name
    }
    missing_class = {"expected": 0, "actual": 0, "expected_n": 0, "actual_n": 0, "cases": 0}
    for name in sorted(binary):
        positive = result.get(name, missing_class)
        negative = result.get(name.replace("/positive/", "/negative/"), missing_class)
        for kind in ("f1", "balanced"):
            values = {}
            for side in ("expected", "actual"):
                tp = positive[side] * positive[f"{side}_n"]
                fn = positive[f"{side}_n"] - tp
                fp = (1 - negative[side]) * negative[f"{side}_n"]
                denominator = 2 * tp + fn + fp
                if kind == "f1":
                    values[side] = 2 * tp / denominator if denominator else 0.0
                else:
                    values[side] = mean(
                        cls[side] for cls in (positive, negative) if cls[f"{side}_n"]
                    )
                values[f"{side}_n"] = positive[f"{side}_n"] + negative[f"{side}_n"]
            values["cases"] = positive["cases"] + negative["cases"]
            result[name.replace("/positive/", f"/{kind}/")] = values
    for kind in ("f1", "balanced"):
        by_cohort = defaultdict(list)
        for name, value in result.items():
            marker = f"/{kind}/"
            if marker in name:
                by_cohort[name.split(marker, 1)[0]].append(value)
        for cohort, values in by_cohort.items():
            result[f"{cohort}/macro_{kind}"] = {
                side: mean(v[side] for v in values) for side in ("expected", "actual")
            } | {"expected_n": len(values), "actual_n": len(values), "cases": len(values)}
    # Match the guitar FX report's macro recall over comparable subtype labels.
    classes = defaultdict(list)
    for name, value in result.items():
        if "/class/" in name:
            cohort, rest = name.split("/class/", 1)
            head, _ = rest.split("/", 1)
            classes[cohort, head].append(value)
    heads = defaultdict(list)
    for (cohort, head), values in classes.items():
        if head == "reverb" and len(values) == 1:
            continue
        row = {side: mean(v[side] for v in values) for side in ("expected", "actual")}
        row |= {"expected_n": len(values), "actual_n": len(values), "cases": len(values)}
        heads[cohort].append(row)
        result[f"{cohort}/class_balanced/{head}"] = row
    for cohort, values in heads.items():
        result[f"{cohort}/macro_class"] = {
            side: mean(v[side] for v in values) for side in ("expected", "actual")
        } | {"expected_n": len(values), "actual_n": len(values), "cases": len(values)}
    return result


def regressions(metrics, noise):
    failures = []
    for name, row in metrics.items():
        baseline, actual = row["expected"], row["actual"]
        tolerance = noise.get(name, 1e-9)
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError(f"Invalid noise band: {name}")
        if changes := row.get("eligibility_changes"):
            failures.append(f"{name}: eligibility changed for {len(changes)} item(s)")
        if row["actual_n"] < row["expected_n"]:
            failures.append(f"{name}: scored count decreased")
        if baseline is not None and (actual is None or actual < baseline - tolerance):
            failures.append(f"{name}: {actual} < {baseline} - {tolerance}")
    return failures
