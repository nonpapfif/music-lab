"""Frozen multi-stem retrieval evaluation with separated-only calibration."""

import argparse
import json
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

from minifreak_lab._file_hash import sha
from minifreak_lab.match_features import Audio, PhraseFeatures, distance, measure, read_wav
from minifreak_lab.match_midi import read_midi
from minifreak_lab.match_stem_features import (
    PAIR_COLUMNS,
    ROUTES,
    StemProfile,
    base_distance,
    measure_references,
    measure_stem,
    paired_components,
)
from minifreak_lab.matcher import _align
from research.synth_fresh_rank import load_items
from research.synth_rank_eval import mfcc
from research.synth_stem_benchmark import RATE, category

COLUMNS = PAIR_COLUMNS


def _mae(take: dict[str, Any], candidate: dict[str, Any]) -> float:
    values = [
        abs(take["readback"][key] - candidate["readback"][key])
        for key in take["edits"]
        if key in take["readback"] and key in candidate["readback"]
    ]
    return fmean(values) if values else float("nan")


def build_matrix(root: Path) -> None:
    """Read only verified complete stem batches and calculate paired numeric features."""
    manifest = json.loads((root / "manifest.json").read_text())
    dataset = Path(manifest["dataset"])
    if sha(dataset / "performance.mid") != manifest["midi_sha256"]:
        raise ValueError("MIDI hash changed")
    items = [r for r in load_items(dataset) if category(r) != "other"]
    indexes = {r["id"]: i for i, r in enumerate(items)}
    phrase = read_midi(dataset / "performance.mid")
    features: list[PhraseFeatures] = []
    profiles: list[StemProfile] = []
    mfccs = []
    alternatives: list[list[tuple[str, PhraseFeatures, dict[str, Any]]]] = []
    count = None
    for item in items:
        raw, rate = read_wav(dataset / item["id"] / "factory.wav")
        count = raw.shape[1] if count is None else count
        raw = _align(raw, count)
        found = measure(raw, rate, phrase.note_spans)
        features.append(found)
        profiles.append(measure_stem(found, rate, phrase.note_spans, noisy=False))
        mfccs.append(mfcc(raw, rate))
        variants = [("factory", found, item["takes"]["factory"])]
        for kind in ("single", "complex"):
            take = item["takes"].get(kind)
            if take is not None and "error" not in take:
                variant, _ = read_wav(dataset / item["id"] / f"{kind}.wav")
                variants.append(
                    (kind, measure(_align(variant, count), rate, phrase.note_spans), take)
                )
        alternatives.append(variants)
    if count is None:
        raise ValueError("No candidates")
    print("candidate count", len(features), flush=True)
    labels = [category(r) for r in items]
    route_indices = np.asarray([ROUTES.index(label) if label in ROUTES else 0 for label in labels])
    candidate_embeddings = np.stack([r.embedding for r in profiles])
    pair_rows, mae_rows, spectral_rows, mfcc_rows, true_rows = [], [], [], [], []
    query_embeddings, clean_embeddings = [], []
    fine_synth, fine_general, fine_route = [], [], []
    query_rows = []
    stem_hashes: dict[str, str] = {}
    for job_path in manifest["jobs"]:
        job = json.loads(Path(job_path).read_text())
        out = Path(job["output"])
        receipt = json.loads((out / "raw-manifest.json").read_text())
        if (
            receipt["status"] != "complete"
            or receipt["model_sha256"] != job["model_sha256"]
            or receipt["input_sha256"] != job["input_sha256"]
        ):
            raise ValueError(f"Separation receipt mismatch {out}")
        stems = {}
        for name in manifest["targets"]:
            path = out / f"{name}.wav"
            stem_hashes[str(path)] = sha(path)
            stems[name] = read_wav(path, RATE)[0]
        rows = [s for s in manifest["segments"] if s["batch"] == str(out.parent)]
        for row in rows:
            target_index = indexes[row["id"]]
            item = items[target_index]
            take = item["takes"][row["kind"]]
            raw = _align(read_wav(dataset / row["id"] / f"{row['kind']}.wav")[0], count)
            clean = measure(raw, RATE, phrase.note_spans)
            clean_mfcc = mfcc(raw, RATE)
            clean_embed = measure_stem(clean, RATE, phrase.note_spans, noisy=False).embedding
            slices = {
                name: _align(signal[:, row["offset"] : row["offset"] + row["count"]], count)
                for name, signal in stems.items()
            }
            refs = measure_references(slices, RATE, phrase.note_spans)
            references = refs.routed
            query_embeddings.append(np.stack([refs.profiles[route].embedding for route in ROUTES]))
            clean_embeddings.append(clean_embed)
            comparisons, errors, spectra, cepstra = [], [], [], []
            fine_s: list[float] = []
            fine_g: list[float] = []
            fine_r: list[float] = []
            for i, found in enumerate(features):
                route = ROUTES[route_indices[i]]
                comparisons.append(paired_components(refs, found, profiles[i], route))
                errors.append(_mae(take, items[i]["takes"]["factory"]))
                eligible = [
                    (v, state)
                    for kind, v, state in alternatives[i]
                    if kind == "factory"
                    or i != target_index
                    or (
                        kind != row["kind"]
                        and state["readback"] != take["readback"]
                        and state["edits"] != take["edits"]
                    )
                ]
                for route_name, results in (
                    ("synth", fine_s),
                    ("general", fine_g),
                    (route, fine_r),
                ):
                    if take["edits"]:
                        best_state = min(
                            eligible,
                            key=lambda pair: base_distance(references[route_name], pair[0]),
                        )[1]
                        results.append(_mae(take, best_state))
                    else:
                        results.append(float("nan"))
                spectra.append(float(distance(clean, found)["components"]["spectrum"]))
                cepstra.append(float(np.mean(np.abs(clean_mfcc - mfccs[i]))))
            pair_rows.append(comparisons)
            mae_rows.append(errors)
            spectral_rows.append(spectra)
            mfcc_rows.append(cepstra)
            true_rows.append(target_index)
            fine_synth.append(fine_s)
            fine_general.append(fine_g)
            fine_route.append(fine_r)
            query_rows.append(
                {
                    **row,
                    "name": item["name"],
                    "target_index": target_index,
                    "reference_rms": {name: value.rms for name, value in refs.singles.items()},
                }
            )
            print(manifest["split"], row["id"], row["kind"], item["name"], flush=True)
    np.savez_compressed(
        root / "features.npz",
        pair=np.asarray(pair_rows),
        mae=np.asarray(mae_rows),
        spectral=np.asarray(spectral_rows),
        mfcc=np.asarray(mfcc_rows),
        truth=np.asarray(true_rows),
        candidate_embedding=candidate_embeddings,
        query_embedding=np.asarray(query_embeddings),
        clean_embedding=np.asarray(clean_embeddings),
        route_indices=route_indices,
        fine_synth=np.asarray(fine_synth),
        fine_general=np.asarray(fine_general),
        fine_route=np.asarray(fine_route),
    )
    (root / "feature-receipt.json").write_text(
        json.dumps(
            {
                "columns": COLUMNS,
                "routes": ROUTES,
                "query_rows": query_rows,
                "candidates": [
                    {
                        "id": r["id"],
                        "name": r["name"],
                        "label": category(r),
                        "source": r["source"],
                        "source_sha256": r["source_sha256"],
                    }
                    for r in items
                ],
                "stem_hashes": stem_hashes,
                "manifest_sha256": sha(root / "manifest.json"),
                "features_sha256": sha(root / "features.npz"),
            },
            indent=2,
        )
    )


def load_matrix(root: Path) -> tuple[dict[str, Any], dict[str, np.ndarray[Any, Any]]]:
    receipt = json.loads((root / "feature-receipt.json").read_text())
    if receipt["features_sha256"] != sha(root / "features.npz"):
        raise ValueError("Feature matrix identity changed")
    if receipt["manifest_sha256"] != sha(root / "manifest.json"):
        raise ValueError("Mixture manifest changed")
    with np.load(root / "features.npz") as data:
        matrix = {key: data[key] for key in data.files}
    return receipt, matrix


def _fit_embedding(
    matrix: dict[str, np.ndarray[Any, Any]],
    indices: np.ndarray[Any, Any],
    regularization: float = 10.0,
) -> dict[str, Audio]:
    truth = matrix["truth"][indices]
    x = matrix["query_embedding"][indices, matrix["route_indices"][truth]]
    y = matrix["clean_embedding"][indices]
    xmean, ymean = x.mean(axis=0), y.mean(axis=0)
    xstd = np.maximum(x.std(axis=0), 0.05)
    ystd = np.maximum(y.std(axis=0), 0.05)
    xnorm, ynorm = (x - xmean) / xstd, (y - ymean) / ystd
    weights = np.linalg.solve(
        xnorm.T @ xnorm + regularization * np.eye(xnorm.shape[1]), xnorm.T @ ynorm
    )
    return {"xmean": xmean, "ymean": ymean, "xstd": xstd, "ystd": ystd, "weights": weights}


def _embedding_scores(
    matrix: dict[str, np.ndarray[Any, Any]], fit: dict[str, Audio], indices: np.ndarray[Any, Any]
) -> Audio:
    raw = matrix["query_embedding"][indices][:, matrix["route_indices"], :]
    predicted = ((raw - fit["xmean"]) / fit["xstd"]) @ fit["weights"]
    actual = (matrix["candidate_embedding"] - fit["ymean"]) / fit["ystd"]
    return np.sqrt(np.mean((predicted - actual[None, :, :]) ** 2, axis=2))


def _normalize(pair: Audio) -> Audio:
    """Normalize pairwise columns within a query; no test-global statistics."""
    center = np.median(pair, axis=1, keepdims=True)
    scale = np.maximum(
        np.quantile(pair, 0.75, axis=1, keepdims=True)
        - np.quantile(pair, 0.25, axis=1, keepdims=True),
        0.03,
    )
    return np.clip((pair - center) / scale, -12, 12)


def _fit_ranker(pair: Audio, truth: np.ndarray[Any, Any], indices: np.ndarray[Any, Any]) -> Audio:
    # Nonnegative pairwise logistic coefficients calibrated only on source-disjoint tune folds.
    x = _normalize(pair[indices])
    delta = x - x[np.arange(len(indices)), truth[indices]][:, None, :]
    differences = delta.reshape(-1, delta.shape[-1])
    weight = np.ones(delta.shape[-1]) / delta.shape[-1]
    for _ in range(250):
        logits = np.clip(differences @ weight, -40, 40)
        grad = -(differences.T @ (1 / (1 + np.exp(logits)))) / len(logits) + 0.08 * weight
        weight = np.maximum(weight - 0.1 * grad, 0)
    return np.asarray(weight / max(float(weight.sum()), 1e-12))


def score_methods(pair: Audio, learned_embedding: Audio, learned_scores: Audio) -> dict[str, Audio]:
    x = {name: pair[:, :, i] for i, name in enumerate(COLUMNS)}
    return {
        "baseline": x["synth"],
        "shared": x["shared"],
        "general": x["general"],
        "route": x["routed"],
        "route_shared": x["routed_shared"],
        "blend": 0.5 * x["general"] + 0.5 * x["routed"],
        "best": 0.5 * x["routed"] + 0.5 * x["best_compatible"],
        "mask": 0.45 * x["routed"]
        + 0.25 * x["masked_spectral"]
        + 0.2 * x["masked_envelope"]
        + 0.1 * x["missing_support"]
        + x["route_level_penalty"],
        "general_mask": 0.65 * x["general"] + 0.35 * x["general_masked"],
        "embedding": 0.65 * x["routed"] + 0.35 * x["embedding"],
        "calibrated_embedding": 0.6 * x["routed"] + 0.4 * np.minimum(learned_embedding, 2) / 2,
        "ranker": learned_scores,
    }


def summarize(
    scores: Audio, matrix: dict[str, np.ndarray[Any, Any]], method: str = "baseline"
) -> dict[str, Any]:
    order = np.argsort(scores, axis=1, kind="stable")
    target = matrix["truth"]
    ranks = np.argmax(order == target[:, None], axis=1) + 1
    index = np.arange(len(ranks))
    chosen = order[:, 0]
    mae = matrix["mae"][index, chosen]
    fine_key = (
        "fine_synth"
        if method in ("baseline", "shared")
        else ("fine_general" if method in ("general", "general_mask") else "fine_route")
    )
    refined = matrix.get(fine_key, matrix["mae"])[index, chosen]
    return {
        "n": len(ranks),
        "top1": float(np.mean(ranks == 1)),
        "top5": float(np.mean(ranks <= 5)),
        "mean_rank": float(np.mean(ranks)),
        "rank_sd": float(np.std(ranks)),
        "mae": float(np.nanmean(mae)),
        "mae_sd": float(np.nanstd(mae)),
        "refined_mae": float(np.nanmean(refined)),
        "refined_mae_sd": float(np.nanstd(refined)),
        "refined_mae_per_query": [None if np.isnan(v) else float(v) for v in refined],
        "spectral": float(np.mean(matrix["spectral"][index, chosen])),
        "mfcc": float(np.mean(matrix["mfcc"][index, chosen])),
        "ranks": ranks.tolist(),
        "chosen": chosen.tolist(),
        "mae_per_query": [None if np.isnan(v) else float(v) for v in mae],
    }


def select(tune: Path) -> None:
    receipt, matrix = load_matrix(tune)
    if json.loads((tune / "manifest.json").read_text())["split"] != "tune":
        raise ValueError("Calibration must use tuning split")
    pair, truth = matrix["pair"], matrix["truth"]
    indices = np.arange(len(truth))
    unique = sorted(set(truth.tolist()))
    rng = np.random.default_rng(20261203)
    rng.shuffle(unique)
    folds = {ident: pos % 3 for pos, ident in enumerate(unique)}
    embeds = np.zeros(pair.shape[:2])
    ranker = np.zeros(pair.shape[:2])
    for fold in range(3):
        train = np.asarray([i for i in indices if folds[truth[i]] != fold])
        valid = np.asarray([i for i in indices if folds[truth[i]] == fold])
        fit = _fit_embedding(matrix, train)
        embeds[valid] = _embedding_scores(matrix, fit, valid)
        ranker[valid] = _normalize(pair[valid]) @ _fit_ranker(pair, truth, train)
    methods = score_methods(pair, embeds, ranker)
    metrics = {name: summarize(value, matrix, name) for name, value in methods.items()}
    # Exact source top-1 first, then top-5, then edited parameter MAE and mean rank.
    baseline = metrics["baseline"]
    qualifying = [
        name
        for name, result in metrics.items()
        if name != "baseline"
        and result["top1"] > baseline["top1"]
        and result["top5"] > baseline["top5"]
        and result["mae"] < baseline["mae"]
    ]
    selected = min(
        qualifying or list(metrics),
        key=lambda name: (
            -metrics[name]["top1"],
            -metrics[name]["top5"],
            metrics[name]["mae"],
            metrics[name]["mean_rank"],
        ),
    )
    fit = _fit_embedding(matrix, indices)
    rank_weights = _fit_ranker(pair, truth, indices)
    result = {
        "method": selected,
        "metrics": metrics,
        "folds": folds,
        "fit": {key: value.tolist() for key, value in fit.items()},
        "rank_weights": rank_weights.tolist(),
        "tune_features_sha256": receipt["features_sha256"],
        "tune_sources": [r["source"] for r in receipt["candidates"]],
        "tune_source_hashes": [r["source_sha256"] for r in receipt["candidates"]],
    }
    frozen = tune.parent / "frozen-ranking.json"
    with frozen.open("x") as handle:
        json.dump(result, handle, indent=2)
    print(
        selected,
        {
            k: {
                a: b
                for a, b in v.items()
                if a not in ("ranks", "chosen", "mae_per_query", "refined_mae_per_query")
            }
            for k, v in metrics.items()
        },
        flush=True,
    )


def paired_evidence(
    base: dict[str, Any], changed: dict[str, Any], source_ids: list[int]
) -> dict[str, Any]:
    ids = np.asarray(source_ids)
    unique = np.unique(ids)
    rng = np.random.default_rng(2026120302)
    base_rank, new_rank = np.asarray(base["ranks"]), np.asarray(changed["ranks"])
    base_mae = np.asarray([np.nan if v is None else v for v in base["mae_per_query"]])
    new_mae = np.asarray([np.nan if v is None else v for v in changed["mae_per_query"]])
    fields = {
        "top1": (new_rank == 1).astype(float) - (base_rank == 1).astype(float),
        "top5": (new_rank <= 5).astype(float) - (base_rank <= 5).astype(float),
        "mae": new_mae - base_mae,
    }
    output = {}
    for name, values in fields.items():
        samples = []
        for _ in range(2000):
            selected = rng.choice(unique, len(unique), replace=True)
            idx = np.concatenate([np.flatnonzero(ids == source) for source in selected])
            if np.any(np.isfinite(values[idx])):
                samples.append(float(np.nanmean(values[idx])))
        output[name] = {
            "delta": float(np.nanmean(values)),
            "cluster_bootstrap_95": np.quantile(samples, [0.025, 0.975]).tolist(),
            "positive_count": int(np.sum(values > 0)),
            "negative_count": int(np.sum(values < 0)),
        }
    return output


def evaluate(test: Path, frozen: Path) -> None:
    receipt, matrix = load_matrix(test)
    selection = json.loads(frozen.read_text())
    if json.loads((test / "manifest.json").read_text())["split"] != "test":
        raise ValueError("Evaluation requires a held-out split")
    if set(selection["tune_sources"]) & {r["source"] for r in receipt["candidates"]} or set(
        selection["tune_source_hashes"]
    ) & {r["source_sha256"] for r in receipt["candidates"]}:
        raise ValueError("Held-out source identity overlaps tuning")
    fit = {key: np.asarray(value) for key, value in selection["fit"].items()}
    indices = np.arange(len(matrix["truth"]))
    embedded = _embedding_scores(matrix, fit, indices)
    ranker = _normalize(matrix["pair"]) @ np.asarray(selection["rank_weights"])
    methods = score_methods(matrix["pair"], embedded, ranker)
    metrics = {
        name: summarize(methods[name], matrix, name) for name in ("baseline", selection["method"])
    }
    result = {
        "selected": selection["method"],
        "metrics": metrics,
        "frozen_sha256": sha(frozen),
        "feature_receipt": receipt,
        "paired": paired_evidence(
            metrics["baseline"], metrics[selection["method"]], matrix["truth"].tolist()
        ),
    }
    with (test / "results.json").open("x") as handle:
        json.dump(result, handle, indent=2)
    print(
        {
            k: {
                a: b
                for a, b in v.items()
                if a not in ("ranks", "chosen", "mae_per_query", "refined_mae_per_query")
            }
            for k, v in metrics.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stage", required=True, choices=("matrix", "select", "test"))
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    if args.stage == "matrix":
        build_matrix(args.root)
    elif args.stage == "select":
        select(args.root)
    elif args.frozen is not None:
        evaluate(args.root, args.frozen)
    else:
        parser.error("test requires --frozen")
