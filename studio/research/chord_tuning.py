"""Tune spectral chord emissions on a fixed split and score frozen settings."""

import argparse
import copy
import itertools
import json
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from acoustic.chord_estimation import (
    QUALITIES,
    SYMBOLS,
    ChordSettings,
    apply_chord_path,
    decode_chords,
    model_logits,
    rotated_features,
)
from acoustic.features import Audio
from research.chord_accuracy import LABELS, Record, boundaries, markings, metrics, mir_eval, write


@dataclass
class Item:
    record: Record
    cache: Record
    features: dict[str, Audio]
    targets: Audio
    denominators: Audio
    fixed_path: np.ndarray


@cache
def comparisons(label: str) -> Audio:
    return np.asarray(
        [
            getattr(mir_eval.chord, name)([label] * len(LABELS), LABELS)
            for name in ("majmin", "sevenths")
        ]
    )


def targets(reference: list[list[Any]], clock: Audio) -> tuple[Audio, Audio]:
    result = np.zeros((len(clock) - 1, 2, len(LABELS)))
    denominators = np.zeros(2)
    for a, b, label in reference:
        duration = np.maximum(0, np.minimum(clock[1:], b) - np.maximum(clock[:-1], a))
        values = comparisons(label)
        result += duration[:, None, None] * np.maximum(values, 0)[None, :, :]
        denominators += duration.sum() * (values[:, 0] >= 0)
    return result, denominators


def load_items(manifest: Path, root: Path, split: str) -> list[Item]:
    result = []
    for record in json.loads(manifest.read_text()):
        if record["split"] != split:
            continue
        folder = root / record["id"]
        cache = json.loads((folder / "cached.json").read_text())
        with np.load(folder / "features.npz") as data:
            features = dict(data.items())
        matrix, duration = targets(cache["reference"], boundaries(cache["source"]))
        # In the fill-only ablation, preserve every existing ensemble chord's
        # covered bar, not merely its opening cell.
        source = cache["source"]
        fixed = np.full(len(matrix), -1, dtype=int)
        old = source["ensemble_chord_candidates"]
        covered = {bar for chord in old for bar in range(chord["bar"], chord["through_bar"] + 1)}
        offset = 0
        for bar in source["timeline"]:
            count = len(bar["cell_starts"])
            if bar["bar"] in covered:
                fixed[offset : offset + count] = len(SYMBOLS)
                for chord in old:
                    if chord["bar"] == bar["bar"]:
                        label = chord["symbol"].split("/")[0]
                        if label in SYMBOLS:
                            fixed[offset + chord["step"]] = SYMBOLS.index(label)
            offset += count
        result.append(Item(record, cache, features, matrix, duration, fixed))
    return result


def carry_path(path: np.ndarray) -> np.ndarray:
    indices = np.where(path < len(SYMBOLS), np.arange(len(path)), -1)
    previous = np.maximum.accumulate(indices)
    return np.where(previous < 0, len(SYMBOLS), path[previous])


def frame_votes(item: Item, path: np.ndarray, preserve_existing: bool = False) -> Audio:
    # Search the same carried-chord interpretation used in final score markings.
    # Legacy per-stem fallback is recomputed for the selected settings only.
    if preserve_existing:
        path = np.where(item.fixed_path >= 0, item.fixed_path, path)
    carried = carry_path(path)
    counts = item.targets[np.arange(len(path)), :, carried].sum(axis=0)
    return np.divide(counts, item.denominators, out=np.full(2, np.nan), where=item.denominators > 0)


def fit_model(items: list[Item], *, notes: bool = False) -> Audio:
    features, labels, sample_weights = [], [], []
    for item in items:
        chroma = item.features["chroma"]
        bass = item.features["bass"]
        clock = boundaries(item.cache["source"])
        midpoints = (clock[:-1] + clock[1:]) / 2
        by_cell = np.full(len(chroma), -1)
        for a, b, label in item.cache["reference"]:
            root, pcs, _ = mir_eval.chord.encode(label, False)
            if root < 0:
                continue
            # Train on exact supported qualities, not synthesized labels for
            # unknown or ambiguous extensions.
            matches = [
                q
                for q, (_, notes) in enumerate(QUALITIES)
                if set(np.flatnonzero(pcs == 1)) == set(notes)
            ]
            if len(matches) != 1:
                continue
            by_cell[(midpoints >= a) & (midpoints < b)] = matches[0] * 12 + root
        selected = by_cell >= 0
        spectral = rotated_features(chroma[selected], bass[selected])
        if notes:
            note = rotated_features(
                item.features["note_chroma"][selected], item.features["note_bass"][selected]
            )
            spectral = np.concatenate((spectral[..., :-1], note), axis=-1)
        features.append(spectral)
        labels.extend(by_cell[selected].tolist())
        sample_weights.extend(np.diff(clock)[selected].tolist())
    x = np.concatenate(features)
    y = np.asarray(labels)
    sample = np.asarray(sample_weights)
    sample /= sample.sum()
    shape = (len(QUALITIES), x.shape[-1])

    def objective(flat: Audio) -> tuple[float, Audio]:
        weights = flat.reshape(shape)
        logits = model_logits(x, weights)
        log_prob = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -float(np.sum(sample * log_prob[np.arange(len(y)), y])) + 0.001 * float(flat @ flat)
        error = np.exp(log_prob)
        error[np.arange(len(y)), y] -= 1
        error *= sample[:, None]
        gradient = np.einsum("nqr,nrf->qf", error.reshape(len(y), len(QUALITIES), 12), x)
        return loss, gradient.ravel() + 0.002 * flat

    fit = minimize(
        objective, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B", options={"maxiter": 120}
    )
    return np.asarray(fit.x).reshape(shape)


def predictions(
    item: Item, settings: ChordSettings, variant: str, learned: Audio | None = None
) -> np.ndarray:
    f = item.features
    prefix = "legacy_" if variant == "legacy" else ""
    chroma, bass, strength = (f[prefix + key] for key in ("chroma", "bass", "strength"))
    return decode_chords(
        chroma, bass, strength, item.cache["source"]["key_candidate"], settings, learned
    )


def grid(extended: bool = False) -> Any:
    for variant, bass, key, seventh, switch in itertools.product(
        ("spectral", "legacy"),
        (0.0, 0.08, 0.16, 0.25),
        (0.0, 0.06, 0.12),
        (-0.02, 0.0, 0.025, 0.055, 0.09) if extended else (-0.02, 0.0, 0.025),
        (0.0, 0.03, 0.08, 0.16, 0.28, 0.48, 0.8),
    ):
        yield variant, ChordSettings(bass, key, seventh, switch)


def tune(
    items: list[Item], weights: Audio | None = None, *, multi_stem: bool = False
) -> list[Record]:
    results = []
    logits = (
        [
            model_logits(rotated_features(i.features["chroma"], i.features["bass"]), weights)
            for i in items
        ]
        if weights is not None
        else []
    )
    for variant, settings in grid(multi_stem):
        paths = [predictions(item, settings, variant) for item in items]
        for preserve in (False, True) if multi_stem else (False,):
            votes = [frame_votes(item, path, preserve) for item, path in zip(items, paths)]
            mean = np.nanmean(votes, axis=0)
            results.append(
                {
                    "variant": variant,
                    "settings": asdict(settings),
                    "model_weight": 0.0,
                    "preserve_existing": preserve,
                    "majmin": float(mean[0]),
                    "sevenths": float(mean[1]),
                    "score": float(mean.mean()),
                }
            )
    if weights is not None:
        spectral = sorted(
            [r for r in results if r["variant"] == "spectral"],
            key=lambda r: r["score"],
            reverse=True,
        )[:8]
        for row, weight in itertools.product(spectral, (0.01, 0.02, 0.04, 0.08, 0.16)):
            settings = ChordSettings(**row["settings"])
            votes = [
                frame_votes(
                    item,
                    predictions(item, settings, "spectral", weight * score),
                    row["preserve_existing"],
                )
                for item, score in zip(items, logits)
            ]
            mean = np.nanmean(votes, axis=0)
            results.append(
                {
                    "variant": "spectral",
                    "settings": row["settings"],
                    "model_weight": weight,
                    "preserve_existing": row["preserve_existing"],
                    "majmin": float(mean[0]),
                    "sevenths": float(mean[1]),
                    "score": float(mean.mean()),
                }
            )
    return sorted(results, key=lambda r: r["score"], reverse=True)


def evaluate(items: list[Item], selection: Record, weights: Audio | None = None) -> list[Record]:
    rows = []
    for item in items:
        variant = selection["variant"]
        settings = ChordSettings(**selection["settings"])
        chroma_key = "legacy_chroma" if variant == "legacy" else "chroma"
        f = item.features
        learned = (
            selection["model_weight"]
            * model_logits(rotated_features(f["chroma"], f["bass"]), weights)
            if weights is not None and selection["model_weight"]
            else None
        )
        path = predictions(item, settings, variant, learned)
        source = copy.deepcopy(item.cache["source"])
        apply_chord_path(
            source, path, f[chroma_key], preserve_existing=selection.get("preserve_existing", False)
        )
        reference = item.cache["reference"]
        baseline = item.cache["source"]
        lead = item.cache["lead_sheet"]
        rows.append(
            {
                "id": item.record["id"],
                "group": item.record["group"],
                "role": item.record["role"],
                "master": metrics(reference, markings(baseline)),
                "candidate": metrics(reference, markings(source)),
                "master_no_carry": metrics(reference, markings(baseline, carry=False)),
                "candidate_no_carry": metrics(reference, markings(source, carry=False)),
                "master_lead_sheet": metrics(lead, markings(baseline)) if lead else None,
                "candidate_lead_sheet": metrics(lead, markings(source)) if lead else None,
                "candidate_marks": source["ensemble_chord_candidates"],
                "product_equivalent": item.cache.get("product", {}).get("marks")
                == source["ensemble_chord_candidates"],
                "product_model_status": item.cache.get("product", {}).get("note_model_status"),
            }
        )
    return rows


def summarize(rows: list[Record]) -> Record:
    rng = np.random.default_rng(20261203)
    output = {}
    for key in ("root", "majmin", "sevenths", "seg", "overseg", "underseg"):
        valid = [
            r for r in rows if r["master"][key] is not None and r["candidate"][key] is not None
        ]
        master = np.array([r["master"][key] for r in valid])
        candidate = np.array([r["candidate"][key] for r in valid])
        delta = candidate - master
        groups = sorted({r["group"] for r in valid})
        blocks = [delta[np.array([r["group"] == g for r in valid])] for g in groups]
        ci = np.quantile(
            [
                np.concatenate(
                    [blocks[n] for n in rng.integers(len(blocks), size=len(blocks))]
                ).mean()
                for _ in range(5000)
            ],
            (0.025, 0.975),
        )
        output[key] = {
            "n": len(valid),
            "groups": len(groups),
            "master_mean": float(master.mean()),
            "master_sd": float(master.std()),
            "candidate_mean": float(candidate.mean()),
            "candidate_sd": float(candidate.std()),
            "delta": float(delta.mean()),
            "paired_group_ci": ci.tolist(),
            "wins": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--action", choices=("tune", "evaluate"), required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--fit-model", action="store_true")
    parser.add_argument("--multi-stem", action="store_true")
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.action == "tune":
        items = load_items(args.manifest, args.cache, "tune")
        weights = (
            fit_model(load_items(args.manifest, args.cache, "train"))
            if args.fit_model
            else np.asarray(json.loads(args.weights.read_text()))
            if args.weights
            else None
        )
        if weights is not None:
            write(args.output / "weights.json", weights.tolist())
        results = tune(items, weights, multi_stem=args.multi_stem)
        if args.multi_stem:
            # The fast tuning grid approximates per-stem fallback. Re-rank the
            # top candidates using the exact ScoreMarkings export path.
            for row in results[:20]:
                summary = summarize(evaluate(items, row, weights))
                row["exact_score"] = float(
                    np.mean([summary[k]["candidate_mean"] for k in ("majmin", "sevenths")])
                )
            results[:20] = sorted(results[:20], key=lambda r: r["exact_score"], reverse=True)
        write(args.output / "tuning.json", results)
        write(args.output / "selection.json", results[0])
        rows = evaluate(items, results[0], weights)
        write(args.output / "tune-rows.json", rows)
        write(args.output / "tune-summary.json", summarize(rows))
    else:
        selection = json.loads((args.output / "selection.json").read_text())
        weight_file = args.output / "weights.json"
        weights = np.asarray(json.loads(weight_file.read_text())) if weight_file.exists() else None
        rows = evaluate(load_items(args.manifest, args.cache, args.split), selection, weights)
        write(args.output / f"{args.split}-rows.json", rows)
        write(args.output / f"{args.split}-summary.json", summarize(rows))
        for role in sorted({r["role"] for r in rows}):
            write(
                args.output / f"{args.split}-{role}-summary.json",
                summarize([r for r in rows if r["role"] == role]),
            )


if __name__ == "__main__":
    main()
