"""One-shot independent verification of the exact frozen separated MiniFreak ranker."""

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from minifreak_lab._file_hash import sha
from minifreak_lab.match_stem_features import PAIR_COLUMNS
from minifreak_lab.match_stem_ranker import rank_scores
from minifreak_lab.presets import LIBRARY, catalog, read_preset
from research.synth_fresh_rank import load_items
from research.synth_stem_benchmark import TARGETS, category
from research.synth_stem_rank import _normalize, load_matrix, paired_evidence, summarize
from research.synth_tone_eval import build, labeled_category

FROZEN = Path(__file__).parents[1] / "minifreak_lab" / "separated_ranker_v1.json"
FROZEN_SHA = "1bddc219f224293da2fd928650aeb18a5cf4166055824d5f0c0efb347d76624d"
MODEL_SHA = "fdc3451adf207dec813102f3e213c4031870eb2c9939eab6c36d33256ff250b5"
RECEIPT_NAMES = {
    "dataset.json",
    "item.json",
    "modulation.json",
    "manifest.json",
    "entry.json",
    "groups.json",
    "selection.json",
    "verified-artifacts.json",
    "test-metrics.json",
    "wasure-live-factory-list.json",
    "wasure-live-factory-list-receipt.json",
    "product-preview-spec.json",
    "heldout-selection.json",
}


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)


def _state_hash(path: Path) -> str:
    # Ignore serialized names and archive/vendor metadata, but preserve every parameter.
    values = read_preset(path).values
    canonical = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def verify_frozen() -> dict[str, Any]:
    if sha(FROZEN) != FROZEN_SHA:
        raise ValueError("Frozen ranker config changed")
    config: dict[str, Any] = json.loads(FROZEN.read_text())
    if config["columns"] != list(PAIR_COLUMNS):
        raise ValueError("Frozen feature columns changed")
    for name, digest in config["implementation_sha256"].items():
        if sha(FROZEN.parents[1] / name) != digest:
            raise ValueError(f"Frozen implementation changed: {name}")
    return config


def select_paths(prior_roots: list[Path], output: Path, total: int = 72) -> list[Path]:
    """Exclude previous source names, paths, byte hashes and copied parameter states."""
    verify_frozen()
    rows = [
        r
        for r in catalog()
        if Path(r["file_path"]).is_relative_to(LIBRARY / "Factory")
        and Path(r["file_path"]).is_file()
    ]
    names = {r["name"].casefold() for r in rows}
    paths = {r["file_path"] for r in rows}
    prior_names: set[str] = set()
    prior_paths: set[str] = set()
    prior_hashes: set[str] = set()
    receipts: dict[str, str] = {}
    state_sources: dict[str, list[str]] = defaultdict(list)
    state_failures: dict[str, str] = {}
    for root in prior_roots:
        for path in sorted(root.rglob("*.json")):
            if path.name not in RECEIPT_NAMES or path.is_relative_to(output):
                continue
            receipts[str(path)] = sha(path)
            for value in _strings(json.loads(path.read_text())):
                name = value.casefold()
                if name in names:
                    prior_names.add(name)
                if value in paths:
                    prior_paths.add(value)
                if value.startswith("/"):
                    # Archived VST3 copies often retain their original factory filename.
                    stem = Path(value).name.removesuffix(".vstpreset").casefold()
                    if stem in names:
                        prior_names.add(stem)
                if re.fullmatch(r"[0-9a-f]{64}", value):
                    prior_hashes.add(value)
        for path in sorted(root.rglob("*.vstpreset")):
            if path.is_relative_to(output):
                continue
            prior_hashes.add(sha(path))
            try:
                state_sources[_state_hash(path)].append(str(path))
            except (OSError, ValueError) as exc:
                state_failures[str(path)] = str(exc)
    # Also compare prior native factory states, independently of named VST3 copies.
    for row in rows:
        path = Path(row["file_path"])
        if str(path) in prior_paths or row["name"].casefold() in prior_names:
            try:
                state_sources[_state_hash(path)].append(str(path))
            except (OSError, ValueError) as exc:
                state_failures[str(path)] = str(exc)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    excluded = []
    for row in rows:
        path = Path(row["file_path"])
        digest = sha(path)
        try:
            state = _state_hash(path)
        except (OSError, ValueError) as exc:
            excluded.append({"path": str(path), "name": row["name"], "reason": str(exc)})
            continue
        reasons = []
        if str(path) in prior_paths:
            reasons.append("prior path")
        if row["name"].casefold() in prior_names:
            reasons.append("prior name")
        if digest in prior_hashes:
            reasons.append("prior serialized bytes")
        if state in state_sources:
            reasons.append("prior parameter state")
        item = {
            "path": str(path),
            "name": row["name"],
            "source_sha256": digest,
            "state_sha256": state,
            "label": category(
                {
                    "label": labeled_category(row),
                    "category": row["category"],
                    "factory_comment": row["comment"],
                }
            ),
        }
        if reasons:
            excluded.append({**item, "reasons": reasons})
        elif item["label"] != "other":
            groups[item["label"]].append(item)
    rng = random.Random(2026120303)
    for group in groups.values():
        group.sort(key=lambda row: row["path"])
        rng.shuffle(group)
    selected: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    seen_hashes: set[str] = set()
    seen_states: set[str] = set()
    for index in range(max(map(len, groups.values()))):
        for label in sorted(groups):
            if index >= len(groups[label]):
                continue
            row = groups[label][index]
            if (
                row["name"].casefold() in seen_names
                or row["source_sha256"] in seen_hashes
                or row["state_sha256"] in seen_states
            ):
                continue
            selected.append(row)
            seen_names.add(row["name"].casefold())
            seen_hashes.add(row["source_sha256"])
            seen_states.add(row["state_sha256"])
            if len(selected) == total:
                break
        if len(selected) == total:
            break
    if len(selected) != total:
        raise ValueError("Insufficient disjoint preset identities")
    output.mkdir(parents=True, exist_ok=False)
    (output / "exclusion.json").write_text(
        json.dumps(
            {
                "prior_roots": [str(root) for root in prior_roots],
                "receipt_sha256": receipts,
                "prior_names": sorted(prior_names),
                "prior_paths": sorted(prior_paths),
                "prior_hashes": sorted(prior_hashes),
                "prior_state_sources": state_sources,
                "state_parse_failures": state_failures,
                "excluded_factory": excluded,
                "remaining_by_category": {label: len(group) for label, group in groups.items()},
            },
            indent=2,
        )
    )
    (output / "selection.json").write_text(
        json.dumps(
            {
                "frozen_sha256": FROZEN_SHA,
                "exclusion_sha256": sha(output / "exclusion.json"),
                "sources": selected,
                "seed": 2026120303,
            },
            indent=2,
        )
    )
    return [Path(row["path"]) for row in selected]


def audit_cache(output: Path, cache: Path, receipt: Path) -> None:
    """Verify the exact archived VST3 states used by the earlier cache experiment."""
    verify_frozen()
    matched = []
    for row in json.loads(receipt.read_text()):
        key = row["key"]
        path = cache / key[:2] / key / "rendered.vstpreset"
        if sha(path) != row["preset_sha256"]:
            raise ValueError(f"Prior serialized candidate changed: {path}")
        matched.append(
            {
                "path": str(path),
                "preset_sha256": row["preset_sha256"],
                "state_sha256": _state_hash(path),
            }
        )
    with (output / "external-cache-state-audit.json").open("x") as handle:
        json.dump({"verified_artifacts_sha256": sha(receipt), "states": matched}, handle, indent=2)


def prior_states_and_hashes(
    output: Path, exclusion: dict[str, Any]
) -> tuple[set[str], set[str], str | None]:
    states = set(exclusion["prior_state_sources"])
    hashes = set(exclusion["prior_hashes"])
    path = output / "external-cache-state-audit.json"
    if not path.is_file():
        return states, hashes, None
    receipt = json.loads(path.read_text())
    states.update(r["state_sha256"] for r in receipt["states"])
    hashes.update(r["preset_sha256"] for r in receipt["states"])
    return states, hashes, sha(path)


def render(output: Path) -> None:
    verify_frozen()
    selection = json.loads((output / "selection.json").read_text())
    if (
        selection["frozen_sha256"] != FROZEN_SHA
        or sha(output / "exclusion.json") != selection["exclusion_sha256"]
    ):
        raise ValueError("Frozen selection or prior exclusion receipt changed")
    paths = [Path(row["path"]) for row in selection["sources"]]
    if any(
        sha(path) != row["source_sha256"]
        for path, row in zip(paths, selection["sources"], strict=True)
    ):
        raise ValueError("Selected source changed")
    build(output / "heldout", factory_paths=paths, fixed_split="test")


def validate_rendered(output: Path) -> None:
    """Freeze the technically eligible sources before separation or measuring retrieval."""
    verify_frozen()
    selection = json.loads((output / "selection.json").read_text())
    exclusion = json.loads((output / "exclusion.json").read_text())
    if (
        selection["frozen_sha256"] != FROZEN_SHA
        or sha(output / "exclusion.json") != selection["exclusion_sha256"]
    ):
        raise ValueError("Frozen selection or prior exclusion receipt changed")
    prior_states, prior_hashes, cache_sha = prior_states_and_hashes(output, exclusion)
    root = output / "heldout"
    metadata = json.loads((root / "dataset.json").read_text())
    selected = selection["sources"]
    if metadata["source_paths"] != [r["path"] for r in selected]:
        raise ValueError("Render source list changed")
    usable = {r["source"]: r for r in load_items(root)}
    accepted, rejected = [], []
    used_states: set[str] = set()
    for source in selected:
        item = usable.get(source["path"])
        if item is None:
            rejected.append({"source": source, "reason": "factory render failed"})
            continue
        if item["source_sha256"] != source["source_sha256"]:
            raise ValueError("Rendered source hash changed")
        if any(
            kind not in item["takes"] or "error" in item["takes"][kind]
            for kind in ("factory", "repeat", "single", "complex")
        ):
            rejected.append({"source": source, "reason": "incomplete four-take render"})
            continue
        states = set()
        hashes = set()
        for kind, take in item["takes"].items():
            states.add(_state_hash(root / item["id"] / f"{kind}.vstpreset"))
            hashes.add(take["preset_sha256"])
        if (
            source["state_sha256"] in prior_states
            or source["source_sha256"] in prior_hashes
            or hashes & prior_hashes
            or states & (prior_states | used_states)
        ):
            rejected.append({"source": source, "reason": "duplicate serialized parameter state"})
            continue
        accepted.append(item)
        used_states.update(states)
    if len(accepted) < 60:
        raise ValueError("Fewer than sixty complete state-disjoint holdout sources")
    destination = output / "heldout-eligible"
    destination.mkdir(exist_ok=False)
    (destination / "performance.mid").symlink_to(root / "performance.mid")
    new_metadata = {**metadata, "source_paths": [], "split": {}}
    for index, item in enumerate(accepted):
        source = item["source"]
        (destination / f"{index:02}").symlink_to(root / item["id"], target_is_directory=True)
        new_metadata["source_paths"].append(source)
        new_metadata["split"][source] = "test"
    (destination / "dataset.json").write_text(json.dumps(new_metadata, indent=2))
    (output / "eligible.json").write_text(
        json.dumps(
            {
                "selection_sha256": sha(output / "selection.json"),
                "cache_audit_sha256": cache_sha,
                "dataset_sha256": sha(destination / "dataset.json"),
                "accepted": [r["source"] for r in accepted],
                "rejected": rejected,
            },
            indent=2,
        )
    )
    print(f"Eligible: {len(accepted)} of {len(selected)}", flush=True)


def accept_ranker(paired: dict[str, Any]) -> bool:
    return bool(
        paired["top1"]["delta"] > 0
        and paired["top1"]["cluster_bootstrap_95"][0] > 0
        and paired["top5"]["delta"] >= 0
        and paired["mae"]["delta"] <= 0
    )


def evaluate(output: Path) -> None:
    destination = output / "test/results.json"
    if destination.exists():
        raise FileExistsError("Independent holdout has already been scored")
    config = verify_frozen()
    manifest = json.loads((output / "test/manifest.json").read_text())
    if (
        manifest["split"] != "test"
        or Path(manifest["dataset"]) != output / "heldout-eligible"
        or manifest["model_sha256"] != MODEL_SHA
        or manifest["targets"] != list(TARGETS)
    ):
        raise ValueError("Independent holdout inputs differ from the prespecified design")
    receipt, matrix = load_matrix(output / "test")
    if receipt["columns"] != config["columns"]:
        raise ValueError("Frozen feature columns changed")
    selection = json.loads((output / "selection.json").read_text())
    exclusion = json.loads((output / "exclusion.json").read_text())
    if (
        selection["frozen_sha256"] != FROZEN_SHA
        or sha(output / "exclusion.json") != selection["exclusion_sha256"]
    ):
        raise ValueError("Holdout selection or exclusion changed")
    prior_states, prior_hashes, cache_sha = prior_states_and_hashes(output, exclusion)
    expected = {row["path"]: row for row in selection["sources"]}
    candidates = receipt["candidates"]
    for row in candidates:
        source = expected[row["source"]]
        if (
            row["source_sha256"] != source["source_sha256"]
            or row["source_sha256"] in prior_hashes
            or source["state_sha256"] in prior_states
            or row["name"].casefold() in set(exclusion["prior_names"])
            or row["source"] in set(exclusion["prior_paths"])
        ):
            raise ValueError("Prior source identity overlaps holdout")
    eligible = json.loads((output / "eligible.json").read_text())
    eligible_root = output / "heldout-eligible"
    if (
        eligible["selection_sha256"] != sha(output / "selection.json")
        or eligible["cache_audit_sha256"] != cache_sha
        or eligible["dataset_sha256"] != sha(eligible_root / "dataset.json")
        or eligible["accepted"] != [r["source"] for r in candidates]
    ):
        raise ValueError("Eligible source identity changed")
    items = load_items(eligible_root)
    used_states: set[str] = set()
    for row in items:
        states: set[str] = set()
        for kind, take in row["takes"].items():
            if "error" in take:
                continue
            path = eligible_root / row["id"] / f"{kind}.vstpreset"
            state = _state_hash(path)
            if take["preset_sha256"] in prior_hashes or state in prior_states | used_states:
                raise ValueError(f"Prior rendered state overlaps holdout: {path}")
            states.add(state)
        used_states.update(states)
    truth = matrix["truth"]
    counts = np.bincount(truth, minlength=len(candidates))
    if len(candidates) < 60 or not np.all(counts == 3):
        raise ValueError("Insufficient independent complete three-take sources")
    kinds: dict[int, set[str]] = defaultdict(set)
    for row, index in zip(receipt["query_rows"], truth, strict=True):
        if row["target_index"] != index:
            raise ValueError("Heldout query index changed")
        kinds[int(index)].add(row["kind"])
    if any(v != {"repeat", "single", "complex"} for v in kinds.values()):
        raise ValueError("Heldout query takes changed")
    pair = matrix["pair"]
    scores = {
        "baseline": pair[:, :, PAIR_COLUMNS.index(config["baseline_column"])],
        "route": pair[:, :, PAIR_COLUMNS.index(config["route_column"])],
        "ranker": _normalize(pair) @ np.asarray(config["rank_weights"]),
    }
    runtime = np.stack([rank_scores(rows) for rows in pair])
    if not np.allclose(runtime, scores["ranker"], rtol=1e-13, atol=1e-13) or not np.array_equal(
        np.argsort(runtime, axis=1, kind="stable"),
        np.argsort(scores["ranker"], axis=1, kind="stable"),
    ):
        raise ValueError("Runtime ranking differs from the frozen benchmark")
    metrics = {name: summarize(score, matrix, name) for name, score in scores.items()}
    compared = {
        name: paired_evidence(metrics["baseline"], metrics[name], truth.tolist())
        for name in ("route", "ranker")
    }
    categories = {}
    labels = np.asarray([r["label"] for r in receipt["query_rows"]])
    for label in sorted(set(labels.tolist())):
        mask = labels == label
        subset = {
            key: matrix[key][mask]
            for key in ("truth", "mae", "spectral", "mfcc", "fine_synth", "fine_route")
        }
        categories[label] = {
            name: summarize(score[mask], subset, name) for name, score in scores.items()
        }
    accept = accept_ranker(compared["ranker"])
    with destination.open("x") as handle:
        json.dump(
            {
                "frozen_sha256": FROZEN_SHA,
                "selection_sha256": sha(output / "selection.json"),
                "feature_sha256": receipt["features_sha256"],
                "runtime_ranker_parity": True,
                "metrics": metrics,
                "paired": compared,
                "categories": categories,
                "accept_as_default": accept,
            },
            handle,
            indent=2,
        )
    print("accept_as_default", accept, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--stage", choices=("select", "audit-cache", "render", "validate", "test"), required=True
    )
    parser.add_argument("--prior", type=Path, nargs="+")
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--cache-receipt", type=Path)
    args = parser.parse_args()
    if args.stage == "select" and args.prior:
        select_paths(args.prior, args.output)
    elif args.stage == "audit-cache" and args.cache_root and args.cache_receipt:
        audit_cache(args.output, args.cache_root, args.cache_receipt)
    elif args.stage == "render":
        render(args.output)
    elif args.stage == "validate":
        validate_rendered(args.output)
    elif args.stage == "test":
        evaluate(args.output)
    else:
        parser.error("select requires --prior")
