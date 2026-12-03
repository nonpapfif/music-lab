"""Train and score a grouped, source-disjoint synth decoder without test adaptation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit

from acoustic import note_release
from acoustic.features import Audio
from acoustic.general_synth_pitch import SHIFTS, VARIANTS, Hypotheses, decode, hypotheses
from acoustic.note_model import BasicPitch, NoteSpan
from acoustic.synth_pitch import (
    correct_onsets,
    hypothesis_features,
    select_hypotheses,
    spectral_features,
)
from research.synth_duration import paired_interval, spans
from research.synth_pitch import (
    Record,
    common_register,
    item_audio,
    pitch_metrics,
    summarize,
    verify_items,
)


def domain(item: Record) -> str:
    return item["condition"].split("-")[0]


def collect(manifest: Path, output: Path) -> None:
    rows = json.loads(manifest.read_text())
    verify_items(rows)
    output.mkdir(parents=True, exist_ok=True)
    saved = output / "manifest.json"
    if saved.exists() and saved.read_text() != manifest.read_text():
        raise ValueError("Cache manifest mismatch")
    if not saved.exists():
        saved.write_text(manifest.read_text())
    model = BasicPitch()
    release = note_release.refine_synth_releases
    for row in rows:
        stem = output / row["id"]
        if stem.with_suffix(".json").is_file() and stem.with_suffix(".npz").is_file():
            continue
        x = item_audio(row)
        with patch.object(note_release, "refine_synth_releases", wraps=release) as capture:
            notes = model.predict(x, family="synth")
        if notes:
            _, _, activity, attacks, step = capture.call_args.args
            spectral = spectral_features(x, notes)
            corrected = correct_onsets(x, notes)
            batch = hypotheses(
                x, notes, activity, attacks, step, spectral=spectral, corrected=corrected
            )
            ranker = select_hypotheses(corrected, hypothesis_features(corrected, spectral))
        else:
            batch = hypotheses(x, [], np.empty((0, 88)), np.empty((0, 88)), 1)
            ranker = []
        np.savez(
            output / f"{row['id']}.npz",
            features=batch.features,
            starts=batch.starts,
            valid=batch.valid,
        )
        (output / f"{row['id']}.json").write_text(
            json.dumps({"base": [asdict(n) for n in notes], "ranker": [asdict(n) for n in ranker]})
            + "\n"
        )
        print(row["id"], len(notes), flush=True)


def load(directory: Path) -> list[tuple[Record, Hypotheses, list[NoteSpan]]]:
    rows = json.loads((directory / "manifest.json").read_text())
    result = []
    for item in rows:
        stem = directory / item["id"]
        notes = json.loads(stem.with_suffix(".json").read_text())
        with np.load(stem.with_suffix(".npz")) as data:
            batch = Hypotheses(
                spans(notes["base"]), data["starts"], data["features"], data["valid"]
            )
        result.append((item, batch, spans(notes["ranker"])))
    return result


def labels(batch: Hypotheses, ref: list[NoteSpan]) -> Audio:
    if not batch.notes:
        return np.zeros((0, 0))
    pitches = np.array([n.pitch for n in batch.notes])[:, None] + np.repeat(SHIFTS, VARIANTS)
    matches = (pitches[:, :, None] == [r.pitch for r in ref]) & (
        np.abs(batch.starts[:, :, None] - [r.start for r in ref]) <= 0.05
    )
    return np.any(matches, axis=2).astype(float)


def fit(data: list[tuple[Record, Hypotheses, list[NoteSpan]]], l2: float) -> Audio:
    # Balance domains and source items, not the number of layers emitted by a baseline.
    domains = {
        domain(i): sum(domain(j) == domain(i) for j, b, _ in data if b.notes) for i, _, _ in data
    }
    features, targets, weights = [], [], []
    for item, batch, _ in data:
        if not batch.notes:
            continue
        features.append(batch.features[batch.valid])
        targets.append(labels(batch, spans(item["reference"]))[batch.valid])
        weights.append(
            np.full(int(batch.valid.sum()), 1 / (batch.valid.sum() * domains[domain(item)]))
        )
    x = np.concatenate(features)
    y = np.concatenate(targets)
    w = np.concatenate(weights)
    w = w / w.sum()
    # Regularization in standardized feature coordinates; return raw-coordinate weights.
    mean = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
    mean[0] = 0
    scale[0] = 1
    scale = np.maximum(scale, 0.05)
    z = (x - mean) / scale

    def loss(beta: Audio) -> tuple[float, Audio]:
        logits = z @ beta
        penalty = l2 * np.dot(beta[1:], beta[1:])
        grad = z.T @ (w * (expit(logits) - y))
        grad[1:] += 2 * l2 * beta[1:]
        return float(np.sum(w * (np.logaddexp(0, logits) - y * logits)) + penalty), grad

    opt = minimize(
        loss, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": 350}
    )
    if not opt.success:
        raise RuntimeError(str(opt.message))
    raw = opt.x / scale
    raw[0] -= mean @ raw
    return raw


def fast_metrics(ref: list[NoteSpan], pred: list[NoteSpan]) -> tuple[float, float, float]:
    if not ref or not pred:
        return 0.0, 0.0, float("nan")
    onset = np.abs(np.array([r.start for r in ref])[:, None] - [p.start for p in pred])
    error = np.abs(np.array([r.pitch for r in ref])[:, None] - [p.pitch for p in pred])
    valid = (onset <= 0.05) & (error == 0)
    a, b = linear_sum_assignment(~valid)
    f1 = 2 * float(valid[a, b].sum()) / (len(ref) + len(pred))
    offset = np.abs(np.array([r.end for r in ref])[:, None] - [p.end for p in pred])
    valid_end = valid & (
        offset <= np.maximum(0.05, [0.2 * (r.end - r.start) for r in ref])[:, None]
    )
    a, b = linear_sum_assignment(~valid_end)
    offset_f1 = 2 * float(valid_end[a, b].sum()) / (len(ref) + len(pred))
    # Match same classes with timing first, smallest register error second.
    same = (onset <= 0.05) & (error % 12 == 0)
    a, b = linear_sum_assignment(np.where(same, error + onset, 1000.0))
    errors = error[a, b][same[a, b]]
    return f1, offset_f1, float(np.mean(errors)) if len(errors) else float("nan")


def select(data: list[tuple[Record, Hypotheses, list[NoteSpan]]], output: Path) -> None:
    if any(item["split"] != "tune" for item, _, _ in data):
        raise ValueError("Calibration is restricted to tuning items")
    groups = sorted({item["group"] for item, _, _ in data})
    fold = {g: i % 5 for i, g in enumerate(groups)}
    refs = [spans(i["reference"]) for i, _, _ in data]
    base = np.array([fast_metrics(r, b.notes) for r, (_, b, _) in zip(refs, data)])
    conditions = sorted({domain(i) for i, _, _ in data})
    indices = [
        np.array([j for j, (i, _, _) in enumerate(data) if domain(i) == d]) for d in conditions
    ]
    results = []
    for l2 in (0.001, 0.01, 0.05):
        models = [fit([r for r in data if fold[r[0]["group"]] != f], l2) for f in range(5)]
        z = [
            b.features @ models[fold[i["group"]]] if b.notes else np.empty((0, 0))
            for i, b, _ in data
        ]
        for allowed in ("filter", "timing", "pitch", "all"):
            for threshold in (-3.2, -2.5, -1.8, -1.1, -0.4):
                for shift_bias in (0.0, 0.7, 1.5) if allowed in ("pitch", "all") else (0.0,):
                    for onset_bias in (0.0, 0.6) if allowed in ("timing", "all") else (0.0,):
                        params = {
                            "threshold": threshold,
                            "shift_bias": shift_bias,
                            "onset_bias": onset_bias,
                            "allowed": allowed,
                        }
                        metrics = np.array(
                            [
                                fast_metrics(
                                    ref,
                                    decode(
                                        b,
                                        logit,
                                        threshold=threshold,
                                        shift_bias=shift_bias,
                                        onset_bias=onset_bias,
                                        allowed=allowed,
                                    ),
                                )
                                for ref, (_, b, _), logit in zip(refs, data, z)
                            ]
                        )
                        differences = metrics - base
                        effects = np.array(
                            [np.nanmean(differences[idx], axis=0) for idx in indices]
                        )
                        # Equal domain weight, conservative worst-domain penalty, preserve offsets.
                        objective = effects[:, 0] + 0.3 * effects[:, 1] - 0.02 * effects[:, 2]
                        score = float(np.mean(objective) + 0.6 * min(0, np.min(objective)))
                        record = {"l2": l2, **params, "effects": effects.tolist(), "score": score}
                        results.append(record)
        (output / "sweep.json").write_text(json.dumps(results, indent=2) + "\n")
        print(l2, sorted(results, key=lambda r: -r["score"])[:2], flush=True)
    best = max(results, key=lambda r: r["score"])
    coefficients = fit(data, best["l2"])
    (output / "calibration.json").write_text(
        json.dumps(
            {
                "domains": conditions,
                "base": [np.nanmean(base[idx], axis=0).tolist() for idx in indices],
                "best": best,
                "weights": coefficients.tolist(),
            },
            indent=2,
        )
        + "\n"
    )


def route(
    data: list[tuple[Record, Hypotheses, list[NoteSpan]]], source: Path, output: Path
) -> None:
    """Select a conservative shift margin under a no-domain-regression tuning gate."""
    if any(item["split"] != "tune" for item, _, _ in data):
        raise ValueError("Routing selection is restricted to tuning items")
    initial = json.loads((source / "calibration.json").read_text())
    prior = json.loads((source / "sweep.json").read_text())
    l2 = initial["best"]["l2"]
    groups = sorted({item["group"] for item, _, _ in data})
    fold = {g: i % 5 for i, g in enumerate(groups)}
    refs = [spans(i["reference"]) for i, _, _ in data]
    base = np.array([fast_metrics(r, b.notes) for r, (_, b, _) in zip(refs, data)])
    conditions = initial["domains"]
    indices = [
        np.array([j for j, (i, _, _) in enumerate(data) if domain(i) == d]) for d in conditions
    ]
    models = [fit([r for r in data if fold[r[0]["group"]] != f], l2) for f in range(5)]
    z = [b.features @ models[fold[i["group"]]] if b.notes else np.empty((0, 0)) for i, b, _ in data]
    rows = []
    for allowed in ("all", "supported", "strict"):
        for threshold in (-3.2, -2.5, -1.8, -1.1):
            for shift_bias in (1.5, 2.5, 3.5, 4.5):
                for onset_bias in (0.0, 0.6):
                    metrics = np.array(
                        [
                            fast_metrics(
                                ref,
                                decode(
                                    b,
                                    logit,
                                    threshold=threshold,
                                    shift_bias=shift_bias,
                                    onset_bias=onset_bias,
                                    allowed=allowed,
                                ),
                            )
                            for ref, (_, b, _), logit in zip(refs, data, z)
                        ]
                    )
                    effects = np.array(
                        [np.nanmean((metrics - base)[idx], axis=0) for idx in indices]
                    )
                    obj = effects[:, 0] + 0.3 * effects[:, 1] - 0.02 * effects[:, 2]
                    rows.append(
                        {
                            "l2": l2,
                            "allowed": allowed,
                            "shift_bias": shift_bias,
                            "onset_bias": onset_bias,
                            "threshold": threshold,
                            "effects": effects.tolist(),
                            "score": float(np.mean(obj) + 0.6 * min(0, np.min(obj))),
                        }
                    )
    # The primary task requires register as well as onset improvements, not just an
    # aggregate utility. Prefer a model with nonnegative onset and nonpositive
    # register deltas in every tuning domain, including the earlier simpler ablations.
    eligible = [r for r in prior + rows if all(e[0] >= 0 and e[2] <= 0 for e in r["effects"])]
    if not eligible:
        raise ValueError("No candidate met the domain-wise tuning gate")
    best = max(eligible, key=lambda r: r["score"])
    weights = initial["weights"] if best["l2"] == l2 else fit(data, best["l2"]).tolist()
    output.mkdir(parents=True, exist_ok=False)
    (output / "sweep.json").write_text(json.dumps(rows, indent=2) + "\n")
    (output / "calibration.json").write_text(
        json.dumps(
            {
                **initial,
                "best": best,
                "weights": weights,
                "eligible": len(eligible),
                "gate": "every tuning domain: onset >= baseline and register <= baseline",
            },
            indent=2,
        )
        + "\n"
    )
    print(best, flush=True)


def diagnostics(rows: list[Record]) -> Record:
    fields = ("exact", "octave", "fifth", "semitone", "other", "layer_extra", "misses", "extras")
    groups = {"all": rows}
    for row in rows:
        item = row["item"]
        groups.setdefault(domain(item), []).append(row)
        groups.setdefault(item["condition"], []).append(row)
        groups.setdefault("family-" + item["family"], []).append(row)
    result: Record = {}
    for name, group in groups.items():
        disagree = [r for r in group if r.get("ranker_changed", False)]
        counts = {
            mode: {f: sum(r[mode][f] for r in group) for f in fields}
            for mode in ("base", "ranker", "candidate")
        }
        common = [r["common_register"] for r in group if r["common_register"]["n"]]
        result[name] = {
            "items": len(group),
            "ranker_disagreement_items": len(disagree),
            "counts": counts,
            "ranker_disagreement_counts": {
                mode: {f: sum(r[mode][f] for r in disagree) for f in fields}
                for mode in ("base", "ranker", "candidate")
            },
            "common_reference": {
                "notes": sum(r["n"] for r in common),
                "base": float(np.mean([r["base"] for r in common])) if common else None,
                "candidate": float(np.mean([r["candidate"] for r in common])) if common else None,
                "paired": paired_interval(
                    [r["base"] for r in common], [r["candidate"] for r in common]
                )
                if common
                else {},
            },
        }
    return result


def evaluate(directory: Path, calibration: Path, output: Path) -> None:
    data = load(directory)
    config = json.loads(calibration.read_text())
    coef = np.array(config["weights"])
    params = {
        key: config["best"][key] for key in ("threshold", "shift_bias", "onset_bias", "allowed")
    }
    output.mkdir(parents=True, exist_ok=False)
    results: list[Record] = []
    ranker_results: list[Record] = []
    for item, batch, ranker in data:
        ref = spans(item["reference"])
        logit = batch.features @ coef if batch.notes else np.empty((0, 0))
        candidate = decode(batch, logit, **params)
        base = pitch_metrics(ref, batch.notes)
        row = {
            "item": item,
            "base": base,
            "candidate": pitch_metrics(ref, candidate),
            "common_register": common_register(ref, batch.notes, candidate),
            "ranker": pitch_metrics(ref, ranker),
            "ranker_changed": ranker != batch.notes,
        }
        results.append(row)
        ranker_results.append({"item": item, "base": base, "candidate": row["ranker"]})
        (output / (item["id"] + ".json")).write_text(
            json.dumps(
                {
                    **row,
                    "baseline_notes": [asdict(n) for n in batch.notes],
                    "ranker_notes": [asdict(n) for n in ranker],
                    "candidate_notes": [asdict(n) for n in candidate],
                    "ranker": ranker_results[-1]["candidate"],
                },
                indent=2,
            )
            + "\n"
        )
    (output / "diagnostics.json").write_text(json.dumps(diagnostics(results), indent=2) + "\n")
    for name, rows in (("combined", results), ("ranker", ranker_results)):
        by_domain = [{**r, "item": {**r["item"], "condition": domain(r["item"])}} for r in rows]
        total = [{**r, "item": {**r["item"], "condition": "all"}} for r in rows]
        by_family = [
            {**r, "item": {**r["item"], "condition": "family-" + r["item"]["family"]}} for r in rows
        ]
        summary = summarize(rows + by_domain + total + by_family)
        (output / (name + "-summary.json")).write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("collect")
    prepare.add_argument("manifest", type=Path)
    prepare.add_argument("output", type=Path)
    calibrate = sub.add_parser("calibrate")
    calibrate.add_argument("cache", type=Path)
    calibrate.add_argument("output", type=Path)
    router = sub.add_parser("route")
    router.add_argument("cache", type=Path)
    router.add_argument("source", type=Path)
    router.add_argument("output", type=Path)
    verify = sub.add_parser("evaluate")
    verify.add_argument("cache", type=Path)
    verify.add_argument("calibration", type=Path)
    verify.add_argument("output", type=Path)
    a = p.parse_args()
    if a.command == "collect":
        collect(a.manifest, a.output)
    elif a.command == "calibrate":
        a.output.mkdir(parents=True, exist_ok=False)
        select(load(a.cache), a.output)
    elif a.command == "route":
        route(load(a.cache), a.source, a.output)
    else:
        evaluate(a.cache, a.calibration, a.output)


if __name__ == "__main__":
    main()
