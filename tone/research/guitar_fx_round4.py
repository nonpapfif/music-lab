"""Instrument-disjoint supervised family adaptation with protected controlled domains."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard.io import AudioFile

from guitar_fx import SR, features, predict, read_audio
from guitar_fx_detail import (
    detail_features,
    evaluate_detail,
    modulation_features,
    predict_modulation_rate,
)
from guitar_fx_real import FAMILIES, adapted_families, family_vector
from research.guitar_fx_au_grid3 import read_grid
from research.guitar_fx_real_evaluate import real_row
from research.guitar_fx_real_round4_data import dry_key, instrument
from research.guitar_fx_round2_fit import balanced, domain_weights, solve
from research.guitar_fx_round3 import TARGETS, metrics, validate_training_players

PRESENCE = tuple(f"presence_{name}" for name in FAMILIES)
PROTECTED = {"synthetic", "au", "au_grid", "separated"}
FOLDS = ("mixed", "cross_hardware")


def real_truth(item: dict[str, Any]) -> dict[str, Any]:
    row = real_row(item, item["dataset"])
    # In this round only the four categorical labels are fitted. Source groups
    # retain the repeated dry note identity rather than treating variants as musicians.
    row.update(source=f"{item['instrument']}:{item['dry_key']}",
               domain=item["instrument"], split=item["split"], instrument=item["instrument"])
    return row


def measure(row: dict[str, Any]) -> dict[str, Any]:
    if "error" in row:
        return row
    audio = read_audio(Path(row["path"]), row.get("start_s", 0), 4)
    try:
        vector, measurements = features(audio)
        extra, detail = detail_features(audio)
    except ValueError as exc:
        return dict(row, error=str(exc))
    return dict(row, features=vector, extra=extra, measurements=measurements | detail)


def collect_manifest(root: Path, prior: Path) -> None:
    split = json.loads((root/"split.json").read_text())
    records = []
    for folder in ("idmt-first", "idmt-second", "bass", "egfx-fresh"):
        records.extend(json.loads((root/"data"/folder/"manifest.json").read_text()))
    for item in json.loads((prior/"data/egfx/official/manifest.json").read_text()):
        records.append(dict(item, dataset="egfx", category=item["archive"],
                            instrument=instrument(item["name"], "egfx"),
                            dry_key=dry_key(item["name"], "egfx"), previous_sample=True))
    seen = set()
    for item in records:
        key = (item["dataset"], item["name"])
        if key in seen:
            raise ValueError(f"Duplicate real recording: {key}")
        seen.add(key)
    for fold in FOLDS:
        groups = split["instrument_splits"][fold]
        output = []
        for item in records:
            setting = item["instrument"]
            if setting not in groups:
                continue
            if setting == "egfx-strat":
                # Old EGFxSet is training only in mixed, fresh notes are test only
                # in cross-hardware, where no EGFxSet audio is fitted.
                if bool(item.get("previous_sample")) != (fold == "mixed"):
                    continue
            output.append(dict(item, split=groups[setting]))
        identities: dict[str, str] = {}
        for r in output:
            if identities.setdefault(r["instrument"], r["split"]) != r["split"]:
                raise ValueError("Physical instrument leakage")
        manifest = root/f"{fold}-manifest.json"
        payload = json.dumps(output, indent=2)
        if manifest.exists() and manifest.read_text() != payload:
            raise ValueError(f"Frozen real manifest changed: {manifest}")
        if not manifest.exists():
            manifest.write_text(payload)
    files = [root/"split.json", *(root/f"{fold}-manifest.json" for fold in FOLDS)]
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    receipt = root/"split-hashes.json"
    if receipt.exists() and json.loads(receipt.read_text()) != hashes:
        raise ValueError("Frozen split receipt changed")
    if not receipt.exists():
        receipt.write_text(json.dumps(hashes, indent=2))
    print("Frozen real manifests", len(records), flush=True)


def verify_split(root: Path) -> None:
    receipt = json.loads((root/"split-hashes.json").read_text())
    for name, checksum in receipt.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Frozen split changed: {name}")


def real_features(root: Path, fold: str, split: str) -> list[dict[str, Any]]:
    cache = root/f"{fold}-{split}-real-features.json"
    manifest = json.loads((root/f"{fold}-manifest.json").read_text())
    expected = [item for item in manifest if item["split"] == split]
    if cache.exists():
        cached: list[dict[str, Any]] = json.loads(cache.read_text())
        if [(r["path"], r["split"], r["instrument"]) for r in cached] != [
                (r["path"], r["split"], r["instrument"]) for r in expected]:
            raise ValueError("Cached real feature identities do not match frozen split")
        return cached
    rows = []
    for item in expected:
        if hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Real audio changed: {item['path']}")
        rows.append(measure(real_truth(item)))
        if len(rows)%100 == 0:
            print(fold, split, len(rows), flush=True)
    cache.write_text(json.dumps(rows))
    return rows


def controlled(prior: Path, split: str) -> list[dict[str, Any]]:
    rows = json.loads((prior/f"features-{split}.json").read_text())
    rows.extend(read_grid(prior/"au-grid", split))
    return rows  # type: ignore[no-any-return]


def impulse_augmentation(root: Path, prior: Path) -> list[dict[str, Any]]:
    cache = root/"ir-train-features.json"
    if cache.exists():
        return json.loads(cache.read_text())  # type: ignore[no-any-return]
    folder = root/"data/ir"
    cab = [read_audio(p, 0, .2)[0] for p in sorted(folder.glob("*4x12*.wav"))]
    room = [read_audio(folder/p, 0, .5)[0] for p in ("rir_0000.wav", "rir_0008.wav")]
    if len(cab) < 2:
        raise ValueError("Two measured cabinet IRs required")
    rng = np.random.default_rng(7254)
    source = [r for r in controlled(prior, "train")
              if r["domain"] == "note" and "error" not in r]
    chosen = rng.choice(len(source), min(300, len(source)), replace=False)
    output = root/"ir-train"
    output.mkdir(exist_ok=True)
    rows = []

    def convolve(a: np.ndarray, ir: np.ndarray) -> np.ndarray:
        ir = ir[int(np.argmax(abs(ir))):]
        size = 1 << (a.shape[1]+len(ir)-1).bit_length()
        wet = np.fft.irfft(np.fft.rfft(a, size)*np.fft.rfft(ir, size))[:, :a.shape[1]]
        return np.asarray(wet/max(float(np.sqrt(np.mean(wet**2))), 1e-9))

    for i in chosen:
        original = source[int(i)]
        audio = read_audio(Path(original["path"]), 0, 4)
        y = convolve(audio, cab[int(rng.integers(len(cab)))])
        # Small ambient room nuisance, not a new family label.
        y = .94*y+.06*convolve(y, room[int(rng.integers(len(room)))])
        y = np.asarray(y*(.12/max(float(np.sqrt(np.mean(y**2))), 1e-9)), np.float32)
        path = output/(original["id"]+".wav")
        with AudioFile(str(path), "w", SR, y.shape[0]) as out:
            out.write(y)
        row = dict(original, id="ir:"+original["id"], path=str(path), domain="ir_note")
        rows.append(measure(row))
    cache.write_text(json.dumps(rows))
    return rows


def prior_predict(row: dict[str, Any], artifact: dict[str, Any],
                  *, numeric: bool = False) -> dict[str, Any]:
    if "error" in row:
        return {}
    old, _ = predict(row["features"], artifact, row["measurements"])
    result = evaluate_detail(row["features"], row["extra"], row["measurements"], old,
                             artifact["detail"])
    if numeric and "mod_rate_hz" in row["truth"] and "modulation_detail" in artifact:
        audio = read_audio(Path(row["path"]), row.get("start_s", 0), 4)
        m, direct = modulation_features(audio)
        result["mod_rate_hz"] = predict_modulation_rate(
            row["features"], row["extra"], m.tolist(), direct, artifact["modulation_detail"],
            result["mod_rate_hz"])
    return result


def known(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if "error" not in r and all(k in r["truth"] for k in PRESENCE)]


def class_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([[r["truth"][k] == "on" for k in PRESENCE] for r in rows])


def baseline_matrix(rows: list[dict[str, Any]], artifact: dict[str, Any]) -> np.ndarray:
    return np.asarray([[v.get(k) == "on" for k in PRESENCE]
                       for v in (prior_predict(r, artifact) for r in rows)])


def class_weights(rows: list[dict[str, Any]], labels: np.ndarray,
                  real_weight: float) -> np.ndarray:
    cells = [(r["domain"], str(label)) for r, label in zip(rows, labels, strict=True)]
    counts: dict[tuple[str, str], int] = {}
    for key in cells:
        counts[key] = counts.get(key, 0)+1
    w = np.asarray([(real_weight if r["domain"].startswith(("idmt", "egfx")) else 1.)
                    /counts[key] for r, key in zip(rows, cells, strict=True)])
    return w/w.mean()


def fit(train: list[dict[str, Any]], tune: list[dict[str, Any]],
        aug: list[dict[str, Any]], artifact: dict[str, Any],
        minimum_margin: float = .001) -> tuple[dict[str, Any], list[Any]]:
    tr0, va = known(train), known(tune)
    if any(r["split"] != "train" for r in tr0+aug) or any(r["split"] != "tune" for r in va):
        raise ValueError("Unexpected split")
    validate_training_players([r for r in tr0+va if r["domain"] in PROTECTED|{"note"}])
    guitar_groups = {r["instrument"] for r in tr0 if "instrument" in r}
    if guitar_groups & {r["instrument"] for r in va if "instrument" in r}:
        raise ValueError("Real instrument crossed train and tune")
    real_tune = np.asarray([r["domain"].startswith("idmt") for r in va])
    note_tune = np.asarray([r["domain"] == "note" for r in va])
    protected = np.asarray([r["domain"] in PROTECTED for r in va])
    truth_tune = class_matrix(va)
    original = baseline_matrix(va, artifact)
    trials = []
    best: tuple[float, dict[str, Any], np.ndarray, list[dict[str, Any]]] | None = None

    for with_ir in (False, True):
        tr = tr0+known(aug) if with_ir else tr0
        labels = class_matrix(tr)
        note = np.asarray([r["domain"] not in PROTECTED for r in tr], dtype=bool)
        w = domain_weights(tr)
        for mode in ("raw", "shape"):
            raw = np.asarray([family_vector(r["features"], r["extra"], mode) for r in tr])
            tv = np.asarray([family_vector(r["features"], r["extra"], mode) for r in va])
            mean = np.average(raw, axis=0, weights=w)
            scale = np.maximum(np.sqrt(np.average((raw-mean)**2, axis=0, weights=w)), .001)
            x, t = (np.clip((a-mean)/scale, -8, 8) for a in (raw, tv))
            centers = x[np.random.default_rng(8641).choice(len(x), min(384, len(x)), replace=False)]

            def kernel(a: np.ndarray, gamma: float, c: np.ndarray = centers) -> np.ndarray:
                return np.asarray(np.exp(-gamma*np.maximum(
                    (a**2).mean(axis=1)[:, None]+(c**2).mean(axis=1)[None, :]
                    -2*a@c.T/a.shape[1], 0)))

            for rep, gamma, reg in (("ridge", 0., 30.), ("ridge", 0., 300.),
                                    ("kernel", 1., 1.), ("kernel", 4., 1.)):
                a, b = (x, t) if rep == "ridge" else (kernel(x, gamma), kernel(t, gamma))
                a, b = np.c_[np.ones(len(a)), a], np.c_[np.ones(len(b)), b]
                gate_weights = solve(a, note.astype(float), w, reg)
                gate_tr, gate_tune = a@gate_weights, b@gate_weights
                # Preserve every protected train/tune prediction, with a margin
                # selected from note tuning only. No dataset identity at runtime.
                floor = max(float(gate_tr[~note].max()), float(gate_tune[protected].max()))
                for real_weight in (1., 3.):
                    single = labels.sum(axis=1) <= 1
                    names = np.asarray(["none" if not any(v) else FAMILIES[int(v.argmax())]
                                        for v in labels[single]])
                    classes = ["none", *FAMILIES]
                    subset = [r for r, keep in zip(tr, single, strict=True) if keep]
                    target = np.eye(len(classes))[[classes.index(v) for v in names]]
                    joint = solve(a[single], target, class_weights(subset, names, real_weight), reg)
                    independent = {}
                    for i, f in enumerate(FAMILIES):
                        independent[f] = solve(a, labels[:, i].astype(float),
                                               class_weights(tr, labels[:, i], real_weight), reg)
                    joint_predictions = np.asarray(
                        [[label == f for f in FAMILIES]
                         for label in np.asarray(classes)[(b@joint).argmax(axis=1)]])
                    per_family = np.stack([b@independent[f] >= .5 for f in FAMILIES], axis=1)
                    for class_mode, estimates in (("single", joint_predictions),
                                                  ("independent", per_family)):
                        for margin in (.001, .02, .05, .1):
                            if margin < minimum_margin:
                                continue
                            threshold = floor+margin
                            route = gate_tune >= threshold
                            result = np.where(route[:, None], estimates, original)
                            exact = np.all(result == truth_tune, axis=1)
                            real_score = float(exact[real_tune].mean())
                            note_score = float(exact[note_tune].mean())
                            score = .8*real_score+.2*note_score
                            trial = {"ir": with_ir, "mode": mode, "rep": rep, "gamma": gamma,
                                     "reg": reg, "real_weight": real_weight,
                                     "class_mode": class_mode, "margin": margin,
                                     "threshold": threshold, "score": score,
                                     "real_exact": real_score, "note_exact": note_score,
                                     "real_routes": int(sum(route & real_tune)),
                                     "protected_routes": int(sum(route & protected))}
                            trials.append(trial)
                            if best is not None and score <= best[0]:
                                continue
                            model = {
                                "version": 1, "input": mode, "representation": rep,
                                "mean": mean.tolist(), "scale": scale.tolist(),
                                "gamma": gamma,
                                "centers": centers.tolist() if rep == "kernel" else [],
                                "gate_weights": gate_weights.tolist(), "threshold": threshold,
                                "class_mode": class_mode, "single_classes": classes,
                                "single_weights": joint.tolist(),
                                "family_weights": {f: v.tolist() for f, v in independent.items()},
                                "selection": trial,
                            }
                            best = score, model, a, tr
    if best is None:
        raise ValueError("No model candidates")
    _, model, a, tr = best
    model["subtypes"] = {}
    for family in FAMILIES:
        idx = [i for i, r in enumerate(tr) if r["truth"].get(family) not in {None, "none"}]
        labels = np.asarray([tr[i]["truth"][family] for i in idx])
        active_names = sorted(set(labels.tolist()))
        target = np.eye(len(active_names))[[active_names.index(v) for v in labels]]
        w = class_weights([tr[i] for i in idx], labels, model["selection"]["real_weight"])
        coef = solve(a[idx], target, w, model["selection"]["reg"])
        model["subtypes"][family] = {"classes": active_names, "weights": coef.tolist()}
    return model, trials


def paired_interval(items: list[dict[str, Any]], seed: int = 93122) -> dict[str, Any]:
    groups: dict[str, list[int]] = {}
    for r in items:
        groups.setdefault(r["source"], []).append(int(r["new_correct"])-int(r["old_correct"]))
    counts = np.asarray([len(v) for v in groups.values()])
    differences = np.asarray([sum(v) for v in groups.values()])
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(groups), (10000, len(groups)))
    deltas = differences[samples].sum(axis=1)/counts[samples].sum(axis=1)
    return {"groups": len(groups), "n": len(items), "delta": float(differences.sum()/counts.sum()),
            "interval_95": np.quantile(deltas, [.025, .975]).tolist(),
            "seed": seed, "draws": len(samples)}


def assess(rows: list[dict[str, Any]], artifact: dict[str, Any],
           model: dict[str, Any], output: Path, numeric: bool = False) -> None:
    items = []
    for row in rows:
        if not all(k in row["truth"] for k in PRESENCE):
            continue
        old = prior_predict(row, artifact, numeric=numeric)
        if old:
            new, gate, route = adapted_families(row["features"], row["extra"], old, model)
        else:
            new, gate, route = old, None, False
        truth = row["truth"]
        items.append({k: row.get(k) for k in ("id", "source", "domain", "path", "split",
                                               "truth", "start_s", "error", "tempo_bpm",
                                               "original_label")} |
                     {"old": old, "new": new, "gate": gate, "route": route,
                      "old_correct": all(old.get(k) == truth[k] for k in PRESENCE),
                      "new_correct": all(new.get(k) == truth[k] for k in PRESENCE)})
    summary = {}
    for domain in sorted({r["domain"] for r in items}):
        rs = [r for r in items if r["domain"] == domain]
        record: dict[str, Any] = {"n": len(rs), "routed": sum(r["route"] for r in rs)}
        for name in ("old", "new"):
            record[name] = {
                "exact_four_families": sum(r[f"{name}_correct"] for r in rs)/len(rs),
                "balanced": {k: balanced(np.asarray([r["truth"][k] for r in rs]),
                                         np.asarray([r[name].get(k, "missing") for r in rs]))
                             for k in PRESENCE},
            }
            if numeric:
                record[name]["numeric"] = {k: v for k, v in metrics(rs, name).items()
                                            if k in TARGETS or k == "delay_note"}
        record["paired"] = paired_interval(rs)
        summary[domain] = record
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    output.with_name(output.name+"-items.json").write_text(json.dumps(items, indent=2))


def main(root: Path, prior: Path, stage: str, minimum_margin: float = .001,
         fresh_au: bool = False) -> None:
    if stage == "prepare":
        collect_manifest(root, prior)
        return
    verify_split(root)
    artifact = json.loads((prior/"mod-rate/selected-model.json").read_text())
    if stage == "fit":
        controlled_train, controlled_tune = (controlled(prior, s) for s in ("train", "tune"))
        aug = impulse_augmentation(root, prior)
        for fold in FOLDS:
            out = root/fold
            out.mkdir(exist_ok=True)
            train = controlled_train+real_features(root, fold, "train")
            tune = controlled_tune+real_features(root, fold, "tune")
            model, trials = fit(train, tune, aug, artifact, minimum_margin)
            (out/"family-model.json").write_text(json.dumps(model))
            (out/"tuning-trials.json").write_text(json.dumps(trials, indent=2))
            (out/"selected-model.json").write_text(
                json.dumps(dict(artifact, real_family_detail=model)))
            assess(tune, artifact, model, out/"tune")
            print(fold, model["selection"], flush=True)
        receipt = {fold: hashlib.sha256((root/fold/"selected-model.json").read_bytes()).hexdigest()
                   for fold in FOLDS}
        (root/"frozen-models.json").write_text(json.dumps(receipt, indent=2))
    elif stage == "test":
        receipt = json.loads((root/"frozen-models.json").read_text())
        ct = [measure(row) for row in controlled(prior, "test")]
        if fresh_au:
            fresh = prior/"mod-rate/fresh/renders"
            fresh_rows = [dict(row, domain="au_rate_grid") for file in sorted(fresh.glob("*.json"))
                          for row in json.loads(file.read_text())["rows"]]
            if not fresh_rows:
                raise ValueError("No fresh AU rate grid receipts")
            ct += [measure(row) for row in fresh_rows]
        tempo = {r["id"]: r["tempo_bpm"] for r in json.loads(
            (prior.parent/"guitar-fx/data/guitarset/manifest.json").read_text())}
        for row in ct:
            row["tempo_bpm"] = tempo[row["source"]]
        for fold in FOLDS:
            out = root/fold
            digest = hashlib.sha256((out/"selected-model.json").read_bytes()).hexdigest()
            if digest != receipt[fold]:
                raise ValueError("Frozen model changed")
            selected = json.loads((out/"selected-model.json").read_text())
            model = selected.pop("real_family_detail")
            if selected != artifact or model != json.loads((out/"family-model.json").read_text()):
                raise ValueError("Frozen family model or baseline mismatch")
            assess(real_features(root, fold, "test"), artifact, model, out/"real-test")
            assess(ct, artifact, model, out/"controlled-test", numeric=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("stage", choices=("prepare", "fit", "test"))
    parser.add_argument("--minimum-margin", type=float, default=.001)
    parser.add_argument("--fresh-au", action="store_true")
    args = parser.parse_args()
    main(args.root, args.prior, args.stage, args.minimum_margin, args.fresh_au)
