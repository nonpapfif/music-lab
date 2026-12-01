"""Explainable setting vectors, pair distances, and medoid-based groups."""

import argparse
import csv
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .__main__ import output_directory, write_json
from .exchange import flatten
from .presets import digest

Array = NDArray[np.float64]


def feature_specs() -> list[dict[str, str]]:
    specs: list[dict[str, str]] = []

    def add(group: str, prefix: str, names: str) -> None:
        for name in names.split():
            specs.append({"group": group, "parameter": prefix + name})

    for slot in (1, 2):
        add(f"oscillator_{slot}", f"Osc{slot}_", "Type Volume CoarseTune FineTune")
        for name in ("Param1", "Param2", "Param3"):
            specs.append(
                {
                    "group": f"oscillator_{slot}",
                    "parameter": f"Osc{slot}_{name}",
                    "context": f"Osc{slot}_Type",
                }
            )
        add(f"lfo_{slot}", f"LFO{slot}_", "Wave Loop Retrig SyncEn SyncFilter")
        specs.append(
            {
                "group": f"lfo_{slot}",
                "parameter": f"LFO{slot}_Rate",
                "gate": f"LFO{slot}_SyncEn",
                "gate_value": "Off",
            }
        )
        specs.append(
            {
                "group": f"lfo_{slot}",
                "parameter": f"LFO{slot}_RateSync",
                "gate": f"LFO{slot}_SyncEn",
                "gate_value": "On",
            }
        )
    add("filter", "Vcf_", "Type Cutoff Resonance EnvAmount")
    add("envelope", "Env_", "Attack Decay Sustain Release AttackCurve DecayCurve ReleaseCurve")
    add("cycling_envelope", "CycEnv_", "Mode Rise Fall Hold RiseCurve FallCurve TempoSync")
    add("voices", "Gen_", "NoteMode LegatoMode RetrigMode UnisonCount UnisonSpread UnisonMode")
    add("voices", "Osc_", "Glide GlideMode Freerun")
    for slot in (1, 2, 3):
        prefix = f"FX{slot}_"
        add(f"effect_{slot}", prefix, "Enable")
        for name in ("Type", "Param1", "Param2", "Param3"):
            spec = {
                "group": f"effect_{slot}",
                "parameter": prefix + name,
                "gate": prefix + "Enable",
                "gate_value": "On",
            }
            if name != "Type":
                spec["context"] = prefix + "Type"
            specs.append(spec)
    for index in range(28):
        suffix = str(index) if index < 27 else "Last"
        specs.append(
            {"group": "fixed_modulation", "parameter": f"Mx_Dot_{suffix}", "transform": "bipolar"}
        )
    for index in range(63):
        suffix = str(index) if index < 62 else "Last"
        column = str(index % 9) if index % 9 < 8 else "Last"
        specs.append(
            {
                "group": "assigned_modulation",
                "parameter": f"Mx_AssignDot_{suffix}",
                "context": f"Mx_ColId_{column}",
                "transform": "bipolar",
                "context_note": "Opaque route ID; rounded to 5 decimal places",
            }
        )
    return specs


def feature_value(spec: dict[str, str], values: dict[str, Any]) -> tuple[str, float]:
    if "gate" in spec and values.get(spec["gate"]) != spec["gate_value"]:
        return "inactive", 0.0
    value = values.get(spec["parameter"])
    if value is None:
        return "missing", 1.0
    context = values.get(spec.get("context", ""), "")
    if isinstance(context, (int, float)):
        context = f"route:{context:.5f}"
    suffix = f"context={context}"
    if isinstance(value, str):
        return suffix + f"|category={value}", 1 / math.sqrt(2)
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"Out-of-range feature: {spec['parameter']}: {number}")
    if spec.get("transform") == "bipolar":
        # Zero-depth routes disappear; +/- full depth remain one unit apart.
        number -= 0.5
        if abs(number) < 0.00002:
            number = 0.0
    return suffix, number


def vectorize(values: list[dict[str, Any]]) -> tuple[Array, list[dict[str, Any]]]:
    specs = [s for s in feature_specs() if any(s["parameter"] in v for v in values)]
    counts = Counter(s["group"] for s in specs)
    columns = []
    features = []
    for spec in specs:
        entries = [feature_value(spec, value) for value in values]
        vocabulary = sorted({label for label, amount in entries if amount != 0})
        if not vocabulary:
            vocabulary = ["constant_zero"]
        scale = math.sqrt(1 / len(counts) / counts[spec["group"]])
        for label in vocabulary:
            columns.append(
                [amount * scale if category == label else 0.0 for category, amount in entries]
            )
            features.append({**spec, "coordinate": label, "scale": scale})
    return np.asarray(columns, dtype=np.float64).T, features


def distances(vectors: Array) -> Array:
    squared_norm = np.sum(vectors * vectors, axis=1)
    squared = squared_norm[:, None] + squared_norm[None, :] - 2 * (vectors @ vectors.T)
    result: Array = np.sqrt(np.maximum(squared, 0.0))
    np.fill_diagonal(result, 0.0)
    return result


def explain(
    left: Array,
    right: Array,
    features: list[dict[str, Any]],
    left_values: dict[str, Any],
    right_values: dict[str, Any],
) -> dict[str, Any]:
    contributions: dict[str, float] = {}
    groups: dict[str, float] = {}
    for feature, amount in zip(features, np.square(left - right), strict=True):
        key = feature["parameter"]
        contributions[key] = contributions.get(key, 0) + float(amount)
        group = feature["group"]
        groups[group] = groups.get(group, 0) + float(amount)
    total = sum(contributions.values())
    fields = []
    for key, amount in sorted(contributions.items(), key=lambda pair: -pair[1]):
        if amount <= 1e-14:
            continue
        spec = next(s for s in features if s["parameter"] == key)
        fields.append(
            {
                "parameter": key,
                "left": left_values.get(key),
                "right": right_values.get(key),
                "squared_contribution": amount,
                "share": amount / total if total else 0,
                "context_parameter": spec.get("context"),
                "left_context": left_values.get(spec.get("context", "")),
                "right_context": right_values.get(spec.get("context", "")),
            }
        )
    return {
        "distance": math.sqrt(total),
        "squared_distance": total,
        "group_squared_contributions": dict(sorted(groups.items(), key=lambda p: -p[1])),
        "parameters": fields,
    }


def cluster(distance: Array, count: int) -> list[list[int]]:
    if not 1 <= count <= len(distance):
        raise ValueError("Cluster count must be between 1 and the number of presets")
    medoids = [int(np.argmin(distance.mean(axis=1)))]
    while len(medoids) < count:
        nearest = distance[:, medoids].min(axis=1)
        nearest[medoids] = -1
        medoids.append(int(np.argmax(nearest)))
    for _ in range(100):
        current = distance[:, medoids]
        labels = np.argmin(current, axis=1)
        nearest = current.min(axis=1)
        second = (
            np.partition(current, 1, axis=1)[:, 1] if count > 1 else np.full(len(distance), np.inf)
        )
        candidates = [i for i in range(len(distance)) if i not in medoids]
        best_cost = float(nearest.sum())
        best_swap = None
        for position in range(count):
            if not candidates:
                break
            remaining = np.where(labels == position, second, nearest)
            costs = np.minimum(remaining[:, None], distance[:, candidates]).sum(axis=0)
            choice = int(np.argmin(costs))
            if float(costs[choice]) < best_cost - 1e-10:
                best_cost = float(costs[choice])
                best_swap = (position, candidates[choice])
        if best_swap is None:
            labels[medoids] = np.arange(count)
            groups = [list(map(int, np.flatnonzero(labels == i))) for i in range(count)]
            return sorted(groups, key=lambda group: group[0])
        medoids[best_swap[0]] = best_swap[1]
    raise RuntimeError("Medoid grouping did not converge within 100 iterations")


def profiles(
    groups: list[list[int]],
    distance: Array,
    rows: list[dict[str, Any]],
    values: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    result = []
    for number, group in enumerate(groups, 1):
        medoid = group[int(np.argmin(distance[np.ix_(group, group)].mean(axis=1)))]
        types = {}
        for key in ("Osc1_Type", "Osc2_Type", "Vcf_Type", "FX1_Type", "FX2_Type", "FX3_Type"):
            labels = []
            for i in group:
                enabled = not key.startswith("FX") or values[i].get(key[:4] + "Enable") == "On"
                labels.append(str(values[i].get(key)) if enabled else "Off")
            types[key] = dict(Counter(labels).most_common())
        ranges = {}
        for key in (
            "Vcf_Cutoff",
            "Vcf_Resonance",
            "Env_Attack",
            "Env_Decay",
            "Env_Sustain",
            "Env_Release",
        ):
            sample = [float(values[i][key]) for i in group if key in values[i]]
            if sample:
                ranges[key] = dict(
                    zip(
                        ("q25", "median", "q75"),
                        map(float, np.quantile(sample, [0.25, 0.5, 0.75])),
                        strict=True,
                    )
                )
        categories = Counter(str(rows[i].get("category") or "Unspecified") for i in group)
        result.append(
            {
                "cluster": number,
                "count": len(group),
                "medoid": rows[medoid]["id"],
                "medoid_name": rows[medoid]["name"],
                "members": [rows[i]["id"] for i in group],
                "designer_categories": dict(categories.most_common()),
                "type_counts": types,
                "normalized_ranges": ranges,
            }
        )
    return result


def write_browser(destination: Path, report: dict[str, Any]) -> None:
    payload = json.dumps(report, ensure_ascii=False).replace("<", "\\u003c")
    template = (Path(__file__).parent / "space.html").read_text()
    (destination / "index.html").write_text(template.replace("__DATA__", payload))


def analyze(library: Path, destination: Path, count: int, tutorials: bool = False) -> None:
    index = json.loads((library / "library.json").read_text())
    rows = [r for r in index["presets"] if tutorials or r["kind"] == "factory"]
    values = []
    for row in rows:
        path = library / row["json"]
        if digest(path.read_bytes()) != row["json_sha256"]:
            raise ValueError(f"Library JSON changed; analyze a fresh conversion: {row['id']}")
        values.append(flatten(json.loads(path.read_text())))
    vectors, features = vectorize(values)
    pair_distances = distances(vectors)
    groups = cluster(pair_distances, count)
    descriptions = profiles(groups, pair_distances, rows, values)
    destination = output_directory(destination)
    direct = {f["parameter"] for f in features}
    context = {f[key] for f in features for key in ("context", "gate") if key in f}
    included = direct | context
    all_keys = set().union(*(v.keys() for v in values))
    model = {
        "format": "minifreak-lab.setting-space.v1",
        "metric": "weighted_euclidean",
        "scope": "Static settings distance, not acoustic or perceptual similarity",
        "group_weights": "Equal total weight per group; equal weight per parameter within group",
        "enum_encoding": "One-hot / sqrt(2), never integer distance between model IDs",
        "context_encoding": "Model-specific controls occupy separate model coordinates",
        "inactive_effects": "Type and controls ignored when FX Enable is Off",
        "routing": "Assigned depths use categorical raw route IDs rounded to 5 decimals",
        "zero_modulation": "Values within 0.00002 of 0.5 are treated as zero depth",
        "clustering": "PAM k-medoids with farthest-first initialization; exploratory group count",
        "cluster_count": count,
        "presets": len(rows),
        "dimensions": len(features),
        "included_parameters": sorted(included),
        "direct_parameters": sorted(direct),
        "additional_context_parameters": sorted(context - direct),
        "excluded_parameters": sorted(all_keys - included),
        "limitations": [
            "Sequence, automation, macro routes, LFO shaper points and opaque data excluded",
            "Wavetable/sample content and model-specific option codes excluded",
            "OSC2 processors retained at zero Volume; no blanket oscillator mute rule",
            "LFO routing and oscillator level do not fully gate every dependent control",
            "Modulation route IDs are preserved as categories; destination names remain undecoded",
            "Equal group weights are a documented heuristic, not learned perceptual weights",
            "Groups describe associations, not necessary or sufficient conditions for a tone",
        ],
        "source_library": str(library.resolve()),
        "source_library_sha256": digest((library / "library.json").read_bytes()),
    }
    write_json(destination / "model.json", model)
    write_json(destination / "features.json", features)
    write_json(destination / "presets.json", rows)
    write_json(destination / "clusters.json", descriptions)
    category_names = sorted({str(row.get("category") or "Unspecified") for row in rows})
    category_groups = [
        [i for i, row in enumerate(rows) if str(row.get("category") or "Unspecified") == name]
        for name in category_names
    ]
    category_profiles = profiles(category_groups, pair_distances, rows, values)
    for name, profile in zip(category_names, category_profiles, strict=True):
        profile["category"] = name
        del profile["cluster"]
    write_json(destination / "category-profiles.json", category_profiles)
    np.savez_compressed(destination / "vectors.npz", vectors=vectors, distances=pair_distances)
    with (destination / "vectors.jsonl").open("w") as handle:
        for row, vector in zip(rows, vectors, strict=True):
            handle.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "coordinates": {str(i): float(x) for i, x in enumerate(vector) if x != 0},
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    with (destination / "distances.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["preset_id", *[r["id"] for r in rows]])
        for row, distances_row in zip(rows, pair_distances, strict=True):
            writer.writerow([row["id"], *[f"{value:.10g}" for value in distances_row]])
    nearest = []
    for i, row in enumerate(rows):
        neighbors = [int(j) for j in np.argsort(pair_distances[i], kind="stable") if j != i][:10]
        items = []
        for j in neighbors:
            detail = explain(vectors[i], vectors[j], features, values[i], values[j])
            detail["parameters"] = detail["parameters"][:8]
            items.append({"id": rows[j]["id"], "name": rows[j]["name"], **detail})
        nearest.append({"id": row["id"], "name": row["name"], "neighbors": items})
    write_json(destination / "neighbors.json", nearest)
    browser_rows = [
        {
            **r,
            "json_link": os.path.relpath(library / r["json"], destination),
            "cluster": next(d["cluster"] for d in descriptions if r["id"] in d["members"]),
        }
        for r in rows
    ]
    write_browser(
        destination,
        {"model": model, "presets": browser_rows, "neighbors": nearest, "clusters": descriptions},
    )
    print(
        f"Analyzed {len(rows)} presets, {len(features)} dimensions, "
        f"{len(groups)} groups: {destination}"
    )


def compare(space: Path, left: str, right: str) -> dict[str, Any]:
    rows = json.loads((space / "presets.json").read_text())
    model = json.loads((space / "model.json").read_text())
    library = Path(model["source_library"])
    indices = []
    values = []
    for name in (left, right):
        matches = [i for i, row in enumerate(rows) if name in (row["id"], row["name"])]
        if len(matches) != 1:
            raise ValueError(f"Expected one preset for {name!r}; use the full ID")
        index = matches[0]
        indices.append(index)
        path = library / rows[index]["json"]
        if digest(path.read_bytes()) != rows[index]["json_sha256"]:
            raise ValueError("The JSON changed after vectorization")
        values.append(flatten(json.loads(path.read_text())))
    with np.load(space / "vectors.npz") as saved:
        vectors = saved["vectors"]
    features = json.loads((space / "features.json").read_text())
    return {
        "left": rows[indices[0]]["id"],
        "right": rows[indices[1]]["id"],
        **explain(vectors[indices[0]], vectors[indices[1]], features, values[0], values[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("library", type=Path)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--clusters", type=int, default=8)
    build.add_argument("--include-tutorials", action="store_true")
    pair = commands.add_parser("compare")
    pair.add_argument("space", type=Path)
    pair.add_argument("left")
    pair.add_argument("right")
    pair.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        analyze(args.library, args.out, args.clusters, args.include_tutorials)
    else:
        result = compare(args.space, args.left, args.right)
        if args.out.exists():
            raise FileExistsError(args.out)
        write_json(args.out, result)
        print(f"Distance {result['distance']:.6f}; full contribution report: {args.out}")


if __name__ == "__main__":
    main()
