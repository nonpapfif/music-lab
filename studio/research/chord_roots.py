"""Root evidence and change-position priors for printed chords on frozen chord caches.

Reuses the chords-2 caches (cached.json, features.npz, studio/source.json). Folds: fit on
GuitarSet train players without progression g, select on player 03 without g, test players
04-05 on g only. The product setting is fit on all train players and selected on all tune data.
"""

import argparse
import copy
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from acoustic.chord_estimation import (
    SYMBOLS,
    TEMPLATES,
    apply_chord_path,
    key_prior,
    model_logits,
    rotated_features,
    template_scores,
    viterbi,
)
from acoustic.chord_model import WEIGHTS
from acoustic.chord_roots import FEATURES, note_features, root_features
from acoustic.features import Audio
from research.chord_accuracy import boundaries, markings, metrics, mir_eval, write
from research.chord_tuning import Item, carry_path, frame_votes, load_items

Record = dict[str, Any]
SEED = 20261203
SHIPPED = {"key_weight": 0.12, "switch_cost": 0.16}
KEYS = ("root", "majmin", "sevenths", "seg", "overseg", "underseg")


@dataclass
class Prepared:
    item: Item
    roots: np.ndarray
    durations: Audio
    positions: np.ndarray
    learned: Audio
    root_cache: tuple[int, Audio] | None = None


def cell_roots(reference: list[list[Any]], clock: Audio) -> np.ndarray:
    middle = (clock[:-1] + clock[1:]) / 2
    result = np.full(len(middle), -1)
    for start, end, label in reference:
        root, _, _ = mir_eval.chord.encode(label, False)
        result[(middle >= start) & (middle < end)] = root
    return result


def prepare(items: list[Item]) -> list[Prepared]:
    result = []
    for item in items:
        f = item.features
        clock = boundaries(item.cache["source"])
        positions = np.asarray(
            [
                step
                for bar in item.cache["source"]["timeline"]
                for step in range(len(bar["cell_starts"]))
            ]
        )
        learned = model_logits(rotated_features(f["chroma"], f["bass"]), np.asarray(WEIGHTS))
        result.append(
            Prepared(
                item, cell_roots(item.cache["reference"], clock), np.diff(clock), positions, learned
            )
        )
    return result


def blocks(item: Item) -> dict[str, Audio]:
    return {k: item.features[k] for k in ("chroma", "bass", "note_chroma", "note_bass")}


def steps(item: Item) -> int:
    return int(item.cache["source"]["steps_per_beat"])


def fit(prepared: list[Prepared], regularization: float = 0.003) -> Audio:
    """Duration-weighted multinomial root model with transposition-tied weights."""
    xs, ys, ws = [], [], []
    for p in prepared:
        selected = p.roots >= 0
        xs.append(root_features(blocks(p.item), steps(p.item))[selected])
        ys.append(p.roots[selected])
        ws.append(p.durations[selected])
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    w = w / w.sum()
    rows = np.arange(len(y))

    def objective(theta: Audio) -> tuple[float, Audio]:
        logits = x @ theta
        log_prob = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -float(np.sum(w * log_prob[rows, y])) + regularization * float(theta @ theta)
        error = np.exp(log_prob)
        error[rows, y] -= 1
        error *= w[:, None]
        return loss, np.einsum("nr,nrf->f", error, x) + 2 * regularization * theta

    result = minimize(
        objective, np.zeros(FEATURES), jac=True, method="L-BFGS-B", options={"maxiter": 400}
    )
    return np.asarray(result.x)


def regional_prior(source: Record) -> Audio:
    """Per-cell key prior: regional key where one exists, else the global key."""
    local = {
        bar: region["name"]
        for region in source.get("local_key_candidates", [])
        for bar in range(region["start_bar"], region["end_bar"] + 1)
    }
    return np.asarray(
        [
            key_prior(local.get(bar["bar"], source.get("key_candidate")))
            for bar in source["timeline"]
            for _ in bar["cell_starts"]
        ]
    )


def rhythm_costs(scores: Audio, base: float, period: int, on: float, off: float) -> Audio:
    """Two-pass harmonic-rhythm prior: find the dominant change phase of a first decode."""
    path = viterbi(scores, base)
    roots = np.where(path < len(SYMBOLS), path % 12, -1)
    changes = np.flatnonzero(roots[1:] != roots[:-1]) + 1
    if len(changes) < 3 or period < 2:
        return np.full(len(scores), base)
    best = (-1.0, period, 0)
    for size in (period, period // 2):
        for phase in range(size):
            distance = (changes - phase) % size
            cover = float(np.mean(np.minimum(distance, size - distance) == 0))
            if cover > best[0] + 1e-9:
                best = (cover, size, phase)
    _, size, phase = best
    distance = (np.arange(len(scores)) - phase) % size
    return base * np.where(np.minimum(distance, size - distance) == 0, on, off)


def decode(p: Prepared, config: Record, weights: Audio | None) -> np.ndarray:
    f = p.item.features
    source = p.item.cache["source"]
    chroma, bass, strength = f["chroma"], f["bass"], f["strength"]
    key_weight = config.get("key_weight", SHIPPED["key_weight"])
    scores = template_scores(
        chroma, bass, None, bass_weight=0.0, key_weight=0.0, seventh_bias=-0.02
    )
    prior = (
        regional_prior(source)
        if config.get("regional_key")
        else np.tile(key_prior(source.get("key_candidate")), (len(chroma), 1))
    )
    scores = scores + key_weight * prior + 0.01 * p.learned
    if weights is not None and config.get("root_weight"):
        if p.root_cache is None or p.root_cache[0] != id(weights):
            logits = root_features(blocks(p.item), steps(p.item)) @ weights
            p.root_cache = (id(weights), logits - logsumexp(logits, axis=1, keepdims=True))
        log_prob = p.root_cache[1]
        scores = scores + config["root_weight"] * np.tile(log_prob, (1, len(TEMPLATES) // 12))
    supported = (
        (strength >= 0.18) & ((chroma >= 0.06).sum(axis=1) >= 3) & (chroma.max(axis=1) <= 0.70)
    )
    scores[~supported] = -2.0
    scores = np.column_stack((scores, np.where(supported, -2.0, 0.0)))
    base = config.get("switch_cost", SHIPPED["switch_cost"])
    if config.get("rhythm"):
        period = int(source["beats_per_bar"]) * steps(p.item)
        return viterbi(scores, rhythm_costs(scores, base, period, 0.5, 1.5))
    return viterbi(scores, base)


def fast_score(prepared: list[Prepared], config: Record, weights: Audio | None) -> Record:
    """Cell-level root/majmin of the carried path (matches the printed carry rule)."""
    rows = []
    for p in prepared:
        path = decode(p, config, weights)
        carried = carry_path(path)
        root = np.where(carried < len(SYMBOLS), carried % 12, -2)
        valid = p.roots >= 0
        accuracy = float((p.durations * (root == p.roots))[valid].sum() / p.durations[valid].sum())
        majmin, _ = frame_votes(p.item, path)
        rows.append((accuracy, majmin))
    mean = np.nanmean(np.asarray(rows, dtype=float), axis=0)
    return {"root": float(mean[0]), "majmin": float(mean[1]), "score": float(mean.mean())}


def exact_rows(prepared: list[Prepared], config: Record, weights: Audio | None) -> list[Record]:
    rows = []
    for p in prepared:
        path = decode(p, config, weights)
        source = copy.deepcopy(p.item.cache["source"])
        apply_chord_path(source, path, p.item.features["chroma"])
        reference = p.item.cache["reference"]
        # The cached source holds the legacy note-grid map; the product marks are separate.
        shipped = {
            **p.item.cache["source"],
            "ensemble_chord_candidates": p.item.cache["product"]["marks"],
        }
        rows.append(
            {
                "id": p.item.record["id"],
                "group": p.item.record["group"],
                "role": p.item.record["role"],
                "master": metrics(reference, markings(shipped)),
                "candidate": metrics(reference, markings(source)),
                "candidate_marks": source["ensemble_chord_candidates"],
            }
        )
    return rows


def compare(rows: list[Record], baseline: str = "master") -> Record:
    """Paired group-bootstrap intervals of candidate minus baseline item means."""
    rng = np.random.default_rng(SEED)
    result = {}
    for key in KEYS:
        valid = [
            r for r in rows if r[baseline][key] is not None and r["candidate"][key] is not None
        ]
        if not valid:
            continue
        base = np.array([r[baseline][key] for r in valid])
        candidate = np.array([r["candidate"][key] for r in valid])
        delta = candidate - base
        groups = sorted({r["group"] for r in valid})
        blocks_ = [delta[[r["group"] == g for r in valid]] for g in groups]
        sums = np.array([b.sum() for b in blocks_])
        counts = np.array([len(b) for b in blocks_])
        draws = rng.integers(len(blocks_), size=(5000, len(blocks_)))
        means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        result[key] = {
            "n": len(valid),
            "groups": len(groups),
            "baseline_mean": float(base.mean()),
            "baseline_sd": float(base.std()),
            "candidate_mean": float(candidate.mean()),
            "candidate_sd": float(candidate.std()),
            "delta": float(delta.mean()),
            "paired_group_ci": np.quantile(means, [0.025, 0.975]).tolist(),
            "wins": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()),
        }
    return result


def grid() -> list[Record]:
    configs: list[Record] = [{}]
    for root_weight, switch, key, regional, rhythm in itertools.product(
        (0.0, 0.01, 0.015, 0.02, 0.03),
        (0.16, 0.2, 0.25),
        (0.06, 0.12, 0.2),
        (False, True),
        (False, True),
    ):
        configs.append(
            {
                "root_weight": root_weight,
                "switch_cost": switch,
                "key_weight": key,
                "regional_key": regional,
                "rhythm": rhythm,
            }
        )
    return configs


def select(
    routes: dict[str, list[Prepared]], weights: Audio, guard: list[Prepared] | None = None
) -> tuple[Record, list[Record]]:
    """Mean (root, majmin) over routes, both equally weighted; exact re-rank of the top 8."""
    history: list[Record] = []
    for config in grid():
        scores = {name: fast_score(items, config, weights) for name, items in routes.items()}
        history.append(
            {
                "config": config,
                "fast": scores,
                "objective": float(np.mean([s["score"] for s in scores.values()])),
            }
        )
    history.sort(key=lambda h: -h["objective"])
    shipped = next(h for h in history if not h["config"])
    for row in [*history[:8], shipped]:
        exact = {}
        for name, items in [*routes.items(), *([("guard", guard)] if guard else [])]:
            rows = exact_rows(items, row["config"], weights)
            exact[name] = {
                k: float(
                    np.mean([r["candidate"][k] for r in rows if r["candidate"][k] is not None])
                )
                for k in ("root", "majmin", "sevenths")
            }
        row["exact"] = exact
        row["exact_objective"] = float(
            np.mean([np.mean([exact[n]["root"], exact[n]["majmin"]]) for n in routes])
        )
    ranked = sorted(history[:8], key=lambda h: -h["exact_objective"])
    chosen = ranked[0]
    if guard:
        # The guard (AAM DSP mix tune) must not fall below the shipped decoder by >1 pp.
        for row in ranked:
            if all(
                row["exact"]["guard"][k] >= shipped["exact"]["guard"][k] - 0.01
                for k in ("root", "majmin")
            ):
                chosen = row
                break
    if chosen["exact_objective"] <= shipped["exact_objective"]:
        chosen = shipped
    return chosen["config"], [shipped, *history[:8]]


def verify_note_features(items: list[Item], cache: Path) -> Record:
    """Recompute note features from each cached source.json; they must equal the cache."""
    worst = 0.0
    for item in items:
        source = json.loads((cache / item.record["id"] / "studio" / "source.json").read_text())
        chroma, bass = note_features(source["tracks"], boundaries(source))
        worst = max(
            worst,
            float(np.abs(chroma - item.features["note_chroma"]).max(initial=0)),
            float(np.abs(bass - item.features["note_bass"]).max(initial=0)),
        )
    return {"items": len(items), "max_abs_difference": worst}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chords2", type=Path, help="chords-2 experiment folder (read only)")
    parser.add_argument("output", type=Path)
    parser.add_argument("--action", choices=("verify", "select", "test"), required=True)
    parser.add_argument("--fold", choices=("1", "2", "3", "product"), required=True)
    args = parser.parse_args()
    e, out = args.chords2, args.output / args.fold
    cache = e / "rebuilt-cache"
    if args.fold == "product":
        manifests = {
            "auto": (e / "guitar-auto4.json", cache / "guitar-auto4"),
            "dsp": (e / "guitar-dsp4.json", cache / "guitar-dsp4"),
        }
        fit_sets = {
            "auto": (e / "guitarset-auto-manifest.json", cache / "guitar-auto"),
            "dsp": (e.parent / "chords/guitarset-manifest.json", cache / "guitar-dsp"),
        }
    else:
        manifests = fit_sets = {
            "auto": (e / "guitarset-auto-manifest.json", cache / "guitar-auto"),
            "dsp": (e.parent / "chords/guitarset-manifest.json", cache / "guitar-dsp"),
        }

    def keep(item: Item, test: bool) -> bool:
        return args.fold == "product" or item.record["group"].endswith(args.fold) == test

    def read(route: str, split: str, test: bool = False, sets: dict = manifests) -> list[Item]:
        manifest, folder = sets[route]
        return [i for i in load_items(manifest, folder, split) if keep(i, test)]

    if args.action == "verify":
        write(
            out / "note-features.json",
            {
                route: verify_note_features(read(route, "tune"), manifests[route][1])
                for route in manifests
            },
        )
        return
    if args.action == "select":
        if (out / "selection.json").exists():
            raise ValueError("Selection already exists; refusing to reselect")
        train = prepare([i for r in fit_sets for i in read(r, "train", sets=fit_sets)])
        weights = fit(train)
        routes = {r: prepare(read(r, "tune")) for r in manifests}
        guard = None
        if args.fold == "product":
            guard = prepare(load_items(e / "aam-tune-dsp-manifest.json", cache / "aam-dsp", "tune"))
        config, history = select(routes, weights, guard)
        write(out / "weights.json", weights.tolist())
        write(out / "selection.json", config)
        write(out / "tuning.json", history)
        return
    if not (args.output / "FROZEN.sha256").exists():
        raise ValueError("Freeze selections before scoring a test split")
    config = json.loads((out / "selection.json").read_text())
    weights = np.asarray(json.loads((out / "weights.json").read_text()))
    sets = dict(manifests)
    if args.fold == "product":
        sets["aam-dsp"] = (e / "aam-test-dsp-manifest.json", cache / "aam-dsp")
    for route, (manifest, folder) in sets.items():
        items = [i for i in load_items(manifest, folder, "test") if keep(i, True)]
        rows = exact_rows(prepare(items), config, weights)
        target = out / "test" / route
        write(target / "rows.json", rows)
        write(target / "all.json", compare(rows))
        for role in sorted({r["role"] for r in rows}):
            write(target / f"{role}.json", compare([r for r in rows if r["role"] == role]))


if __name__ == "__main__":
    main()
