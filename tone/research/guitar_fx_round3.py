"""Compare frozen v2 against targeted numerical and classification estimators.

Training/tuning use the original player-disjoint splits and new isolated-note
augmentation of only those same training/tuning performances. All real hardware
recordings are held out by dataset/instrument/player.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard.io import AudioFile

from guitar_fx import SR, delay_note, features, predict, read_audio
from guitar_fx_detail import (
    DELAY_FEATURES,
    detail_features,
    evaluate_detail,
    parameter_candidates,
    rank_parameter,
)
from research.guitar_fx_evaluate import TOLERANCE, render
from research.guitar_fx_round2_data import add_presence, read_au, validate_au_grid
from research.guitar_fx_round2_fit import (
    balanced,
    domain_weights,
    solve,
    synthetic,
    validate_players,
)

FAMILIES = ("drive", "compression", "modulation", "delay", "reverb")
TARGETS = ("delay_ms", "delay_feedback", "delay_mix", "mod_rate_hz", "amp_gain_fraction")
TOLS = {k: TOLERANCE[k] if k in TOLERANCE else .1 for k in TARGETS}
DIRECT = {
    "delay_ms": "detail_echo_ms", "delay_feedback": "detail_echo_feedback",
    "delay_mix": "detail_echo_mix", "mod_rate_hz": "detail_mod_rate_hz",
}
NOTE_CASES = ("clean", "clean", "edge", "crunch", "high", "chorus", "phaser", "flanger",
              "tremolo", "vibrato", "delay", "delay", "hall", "room", "compressor")


def old_rows(root: Path) -> list[dict[str, Any]]:
    au = read_au(root)
    validate_au_grid(au, json.loads((root/"data/guitarset/manifest.json").read_text()))
    rows = synthetic(root)+au+json.loads((root/"round2/separated_features.json").read_text())
    validate_players(rows)
    return sorted(rows, key=lambda r: r["id"])


def validate_training_players(rows: list[dict[str, Any]]) -> None:
    players: dict[str, str] = {}
    for row in rows:
        player = row["source"].split("_")[0]
        if row["split"] not in {"train", "tune"}:
            raise ValueError("Held-out player in training or tuning data")
        if players.setdefault(player, row["split"]) != row["split"]:
            raise ValueError("Player appears in multiple splits")


def note_rows(root: Path, prior: Path) -> list[dict[str, Any]]:
    """Create extra isolated attacks without using any held-out source player."""
    output = root/"notes"
    output.mkdir(exist_ok=True)
    rows = []
    manifest = json.loads((prior/"data/guitarset/manifest.json").read_text())
    for i, item in enumerate(manifest):
        if item["split"] == "test" or "solo" not in item["id"]:
            continue
        dry = read_audio(Path(item["path"]), 0, 8)[0]
        # Find two high-energy attacks in distinct halves; retain 0.4–1.0 s
        # of the performed phrase, with a tapered end before the effect tail.
        for j in range(2):
            rng = np.random.default_rng(87213+i*2+j)
            length = round(SR*rng.uniform(.4, 1.0))
            section = dry[j*len(dry)//2:(j+1)*len(dry)//2]
            frames = np.lib.stride_tricks.sliding_window_view(section, length)[::SR//20]
            index = int(np.argmax(np.mean(frames**2, axis=1)))*SR//20
            phrase = section[index:index+length].copy()
            phrase[-SR//10:] *= np.linspace(1, 0, SR//10)
            phrase[:SR//100] *= np.linspace(0, 1, SR//100)
            signal = np.pad(phrase[None, :], ((0, 0), (0, 4*SR-length)))
            for k, case in enumerate(NOTE_CASES):
                identity = f"note-{item['id']}-{j}-{k:02d}"
                path = output/f"{identity}.wav"
                audio, truth = render(signal, case, np.random.default_rng(52213+i*100+j*30+k))
                with AudioFile(str(path), "w", SR, audio.shape[0]) as stream:
                    stream.write(audio)
                rows.append(add_presence(dict(id=identity, path=str(path), truth=truth,
                                              domain="note", source=item["id"],
                                              split=item["split"])))
    validate_training_players(rows)
    return rows


def measure(row: dict[str, Any]) -> dict[str, Any]:
    if "error" not in row:
        try:
            audio = read_audio(Path(row["path"]), row.get("start_s", 0), 4)
            vector, measurements = features(audio)
            extra, detail = detail_features(audio)
        except ValueError as exc:
            row = dict(row, error=str(exc))
        else:
            row = dict(row, features=vector, extra=extra, measurements=measurements | detail)
    return row


def collect(root: Path, prior: Path, split: str) -> list[dict[str, Any]]:
    cache = root/f"features-{split}.json"
    if cache.exists():
        return json.loads(cache.read_text())  # type: ignore[no-any-return]
    rows = [r for r in old_rows(prior) if r["split"] == split]
    if split != "test":
        notes = root/"notes-manifest.json"
        if not notes.exists():
            notes.write_text(json.dumps(note_rows(root, prior)))
        rows.extend(r for r in json.loads(notes.read_text()) if r["split"] == split)
    measured = []
    for i, row in enumerate(rows):
        measured.append(measure(row))
        if i%100 == 0:
            print(split, i, "/", len(rows), flush=True)
    cache.write_text(json.dumps(measured))
    return measured


def baseline(row: dict[str, Any], v2: dict[str, Any]) -> dict[str, Any]:
    if "error" in row:
        return {}
    pred, _ = predict(row["features"], v2, row["measurements"])
    return pred


def with_gain_probe(v2: dict[str, Any]) -> dict[str, Any]:
    return dict(v2, numeric=v2["numeric"] | {
        "amp_gain_fraction": v2["control_probes"]["amp_gain_fraction"],
    })


def score_numeric(rows: list[dict[str, Any]], name: str, predictions: np.ndarray) -> float:
    errors = abs(predictions-np.asarray([r["truth"][name] for r in rows]))
    domain = np.asarray([r["domain"] for r in rows])
    # Combine MAE and tolerance on the original numerical domains. Short-note
    # augmentation is used for classification tuning, but not numeric selection.
    return float(np.mean([np.mean(errors[domain == d])/TOLS[name]
                          + .5*np.mean(errors[domain == d] > TOLS[name])
                          for d in np.unique(domain) if d != "note"]))


def score_classes(rows: list[dict[str, Any]], name: str, predictions: np.ndarray) -> float:
    labels = np.asarray([r["truth"][name] for r in rows])
    domain = np.asarray([r["domain"] for r in rows])
    return float(np.mean([balanced(labels[domain == d], predictions[domain == d])
                          for d in np.unique(domain)]))


def fit(train: list[dict[str, Any]], tune: list[dict[str, Any]],
        v2: dict[str, Any]) -> dict[str, Any]:
    if any(r["split"] != "train" for r in train) or any(r["split"] != "tune" for r in tune):
        raise ValueError("Unexpected fit split")
    validate_training_players(train+tune)
    tr = [r for r in train if "error" not in r]
    va = [r for r in tune if "error" not in r]
    raw = np.asarray([r["features"]+r["extra"] for r in tr])
    raw_tune = np.asarray([r["features"]+r["extra"] for r in va])
    weights = domain_weights(tr)
    mean = np.average(raw, axis=0, weights=weights)
    scale = np.maximum(np.sqrt(np.average((raw-mean)**2, axis=0, weights=weights)), .001)
    x, y = (np.clip((v-mean)/scale, -8, 8) for v in (raw, raw_tune))
    # Centers from train only, fixed seed. 384 centers keep artifact and CPU costs bounded.
    indices = np.random.default_rng(9201).choice(len(x), min(len(x), 384), replace=False)
    centers = x[indices]
    def dist(a: np.ndarray, c: np.ndarray) -> np.ndarray:
        return np.asarray(np.maximum((a**2).mean(axis=1)[:, None]
                                    +(c**2).mean(axis=1)[None, :]
                                    -2*a@c.T/a.shape[1], 0))

    base_len = len(tr[0]["features"])
    split_at = base_len+DELAY_FEATURES
    blocks = {
        "all": np.arange(x.shape[1]), "base": np.arange(base_len),
        "delay": np.arange(split_at), "echo": np.arange(base_len, split_at),
        "spectral": np.r_[np.arange(base_len), np.arange(split_at, x.shape[1])],
        "harmonics": np.arange(split_at, x.shape[1]),
    }
    representations: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for block, ix in blocks.items():
        a, b, c = x[:, ix], y[:, ix], centers[:, ix]
        representations["ridge", block] = (a, b)
        for gamma in (.25, 1., 4.):
            representations[f"kernel:{gamma}", block] = (
                np.exp(-gamma*dist(a, c)), np.exp(-gamma*dist(b, c)))
    model: dict[str, Any] = {
        "version": 1, "mean": mean.tolist(), "scale": scale.tolist(), "centers": centers.tolist(),
        "heads": {}, "tuning": {},
    }
    original = [baseline(r, v2) for r in va]

    def select(name: str, numeric: bool = False, active: bool = False) -> None:
        ti = [i for i, r in enumerate(tr) if name in r["truth"]
              and (not active or r["truth"][name] != "none")]
        vi = [i for i, r in enumerate(va) if name in r["truth"]
              and (not active or r["truth"][name] != "none")]
        train_rows, tune_rows = [tr[i] for i in ti], [va[i] for i in vi]
        actual = np.asarray([r["truth"][name] for r in train_rows])
        candidates: list[tuple[float, dict[str, Any]]] = []
        key = f"active_{name}" if active else name
        if not numeric:
            classes = sorted(set(str(v) for v in actual))
            target = np.eye(len(classes))[[classes.index(v) for v in actual]]
            w = domain_weights(train_rows, name)
        else:
            target = actual.astype(float)
            w = domain_weights(train_rows)

        def add(head: dict[str, Any], pred: np.ndarray) -> None:
            if numeric:
                pred = np.clip(pred, actual.min(), actual.max())
                rating = score_numeric(tune_rows, name, pred)
                head.update(min=float(actual.min()), max=float(actual.max()))
            else:
                rating = -score_classes(tune_rows, name, pred)
                head["classes"] = classes
            candidates.append((rating, head))

        if not active:
            add({"method": "v2"}, np.asarray([original[i][name] for i in vi]))
        if numeric:
            value = float(np.median(actual))
            add({"method": "constant", "value": value}, np.repeat(value, len(vi)))
            if name in DIRECT:
                add({"method": "direct", "key": DIRECT[name]},
                    np.asarray([r["measurements"][DIRECT[name]] for r in tune_rows]))
        if name == "delay_ms":
            for threshold in (.002, .004, .008, .016, .032, .064):
                head = {"method": "gated_direct", "key": DIRECT[name],
                        "confidence": "detail_echo_peak", "threshold": threshold}
                guesses = [r["measurements"][DIRECT[name]] if
                           r["measurements"]["detail_echo_peak"] >= threshold else
                           original[i][name] for i, r in zip(vi, tune_rows, strict=True)]
                add(head, np.asarray(guesses))
        allowed = {"all", "base"}
        if numeric:
            allowed |= ({"delay", "echo"} if name.startswith("delay") else
                        {"spectral", "harmonics"})
        for (method, block), (f, g) in representations.items():
            if block not in allowed:
                continue
            for reg in ((3., 30., 300.) if method == "ridge" else (.1, 1., 10.)):
                a, b = np.c_[np.ones(len(ti)), f[ti]], np.c_[np.ones(len(vi)), g[vi]]
                coef = solve(a, target, w, reg)
                fitted = b@coef
                head = {"method": method.split(":")[0], "weights": coef.tolist(), "reg": reg}
                if block != "all":
                    head["indices"] = blocks[block].tolist()
                if method.startswith("kernel:"):
                    head["gamma"] = float(method.partition(":")[2])
                if numeric:
                    guess = fitted
                else:
                    guess = np.asarray(classes)[fitted.argmax(axis=1)]
                add(head, guess)
        if name in {"delay_ms", "mod_rate_hz"}:
            # Train candidate reliability on physical local peaks, independent of the
            # test recordings. Thresholds are selected on the same tuning splits.
            examples = []
            values = []
            for r in train_rows:
                old = baseline(r, v2)[name]
                lags, local = parameter_candidates(name, r["extra"], old)
                examples.append(local)
                values.extend(np.exp(-abs(lags-r["truth"][name])/TOLS[name]))
            matrix = np.concatenate(examples)
            target_local = np.asarray(values)
            mw = np.repeat(w, len(examples[0]))
            mu = np.average(matrix, axis=0, weights=mw)
            sigma = np.maximum(np.sqrt(np.average((matrix-mu)**2, axis=0, weights=mw)), .001)
            design = np.c_[np.ones(len(matrix)), np.clip((matrix-mu)/sigma, -8, 8)]
            for reg in (1., 10., 100.):
                coef = solve(design, target_local, mw, reg)
                for threshold in (.0, .15, .3, .45, .6, .75):
                    head = {"method": "rank", "mean": mu.tolist(), "scale": sigma.tolist(),
                            "weights": coef.tolist(), "threshold": threshold, "reg": reg}
                    pred = np.asarray([rank_parameter(name, r["extra"], original[i][name], head)
                                       for i, r in zip(vi, tune_rows, strict=True)])
                    add(head, pred)
        score, winner = min(candidates, key=lambda entry: entry[0])
        model["tuning"][key] = [{"score": s, **{k: v for k, v in h.items() if k != "weights"}}
                                for s, h in candidates]
        if winner["method"] != "v2":
            model["heads"][key] = winner
        print(key, winner["method"], score, flush=True)

    for name in TARGETS:
        select(name, numeric=True)
    for name in FAMILIES:
        select(f"presence_{name}")
        if f"presence_{name}" in model["heads"]:
            select(name, active=True)
    return model


def compare(row: dict[str, Any], v2: dict[str, Any],
            detail: dict[str, Any]) -> dict[str, Any]:
    old = baseline(row, v2)
    new = (evaluate_detail(row["features"], row["extra"], row["measurements"], old, detail)
           if old else {})
    return {k: row.get(k) for k in ("id", "source", "domain", "path", "split", "truth",
                                   "source_domain", "plugin", "error", "tempo_bpm",
                                   "original_label", "start_s", "case")} | {
        "v2": old, "detail": new,
    }


def metrics(items: list[dict[str, Any]], method: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in TARGETS:
        relevant = [r for r in items if name in r["truth"]]
        if not relevant:
            continue
        valid = [r for r in relevant if name in r[method]]
        errors = [abs(r[method][name]-r["truth"][name]) for r in valid]
        family = ("modulation" if name == "mod_rate_hz" else
                  "delay" if name.startswith("delay") else "")
        hits = [e <= TOLS[name] and (not family or r[method].get(f"presence_{family}") == "on")
                for r, e in zip(valid, errors, strict=True)]
        result[name] = {
            "n": len(relevant), "n_predicted": len(valid), "tolerance": TOLS[name],
            "mae": float(np.mean(errors)) if errors else None,
            "std_abs_error": float(np.std(errors)) if errors else None,
            "tolerance_rate": sum(e <= TOLS[name] for e in errors)/len(relevant),
            "joint_tolerance_rate": sum(hits)/len(relevant),
        }
    for family in FAMILIES:
        name = f"presence_{family}"
        rs = [r for r in items if name in r["truth"]]
        if not rs:
            continue
        truth = np.asarray([r["truth"][name] for r in rs])
        pred = np.asarray([r[method].get(name, "missing") for r in rs])
        result[name] = {"balanced": balanced(truth, pred),
                        "accuracy": float(np.mean(truth == pred)),
                        "per_class": {c: {"n": int(sum(truth == c)),
                                          "recall": float(np.mean(pred[truth == c] == c))}
                                      for c in sorted(set(truth))}}
    # Exact single-effect family vector for labelled real recordings.
    real_heads = [f"presence_{k}" for k in ("drive", "modulation", "delay", "reverb")]
    real = [r for r in items if all(k in r["truth"] for k in real_heads)]
    if real:
        result["exact_four_families"] = sum(all(r[method].get(k) == r["truth"][k]
                                               for k in real_heads) for r in real)/len(real)
    if real:
        categories = {}
        for category in sorted({r["original_label"] for r in real if r["original_label"]}):
            subset = [r for r in real if r["original_label"] == category]
            categories[category] = {
                "n": len(subset),
                "exact_family": sum(all(r[method].get(k) == r["truth"][k]
                                        for k in real_heads) for r in subset)/len(subset),
            }
        if categories:
            result["per_real_effect"] = categories
            result["real_effect_macro_exact"] = float(np.mean(
                [r["exact_family"] for r in categories.values()]))
        sources = {}
        for source in sorted({r["source"] for r in real}):
            subset = [r for r in real if r["source"] == source]
            sources[source] = sum(all(r[method].get(k) == r["truth"][k]
                                      for k in real_heads) for r in subset)/len(subset)
        result["source_exact_family"] = {
            "mean": float(np.mean(list(sources.values()))),
            "std": float(np.std(list(sources.values()))), "per_source": sources,
        }
    for family in ("drive", "modulation", "delay", "reverb"):
        applicable = [r for r in items if family in r["truth"] and r["truth"][family] != "none"]
        if applicable:
            result[f"{family}_active_subtype_accuracy"] = sum(
                r[method].get(family) == r["truth"][family] for r in applicable)/len(applicable)
    for name, dial in (("delay_feedback", "nominal_feedback_dial"), ("delay_mix",
                                                                  "nominal_mix_dial")):
        rs = [r for r in items if dial in r["truth"]]
        if rs:
            errors = [abs(r[method][name]-r["truth"][dial]) for r in rs if name in r[method]]
            result[dial] = {"n": len(rs), "n_predicted": len(errors),
                            "mae": float(np.mean(errors)) if errors else None,
                            "tolerance_rate": sum(e <= TOLS[name] for e in errors)/len(rs)}
    note = [r for r in items if "delay_ms" in r["truth"] and r["tempo_bpm"]]
    if note:
        known = [r for r in note if delay_note(r["truth"]["delay_ms"], r["tempo_bpm"])]
        result["delay_note"] = {
            "n": len(known), "all_active_n": len(note),
            "correct": sum(r[method].get("presence_delay") == "on"
                           and delay_note(r[method]["delay_ms"], r["tempo_bpm"]) ==
                           delay_note(r["truth"]["delay_ms"], r["tempo_bpm"])
                           for r in known)/max(len(known), 1),
        }
    result["n"] = len(items)
    return result


def assess(root: Path, rows: list[dict[str, Any]], v2: dict[str, Any],
           detail: dict[str, Any], label: str) -> None:
    items = [compare(row, v2, detail) for row in rows]
    domains = {d: [r for r in items if r["domain"] == d] for d in {r["domain"] for r in items}}
    output = {d: {method: metrics(rs, method) for method in ("v2", "detail")}
              for d, rs in domains.items()}
    (root/f"{label}-items.json").write_text(json.dumps(items, indent=2))
    (root/f"{label}-metrics.json").write_text(json.dumps(output, indent=2))


def main(root: Path, prior: Path, stage: str) -> None:
    v2 = with_gain_probe(json.loads((prior/"round2/models/selected-model.json").read_text()))
    if stage == "fit":
        train, tune = (collect(root, prior, split) for split in ("train", "tune"))
        model = fit(train, tune, v2)
        (root/"detail-model.json").write_text(json.dumps(model))
        (root/"selected-model.json").write_text(json.dumps(dict(v2, detail=model)))
        assess(root, tune, v2, model, "tune")
    elif stage == "test":
        model = json.loads((root/"detail-model.json").read_text())
        rows = collect(root, prior, "test")
        tempos = {r["id"]: r["tempo_bpm"] for r in json.loads(
            (prior/"data/guitarset/manifest.json").read_text())}
        for row in rows:
            row["tempo_bpm"] = tempos[row["source"]]
        assess(root, rows, v2, model, "test")
    else:
        collect(root, prior, stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("stage", choices=("train", "tune", "fit", "test"))
    args = parser.parse_args()
    main(args.root, args.prior, args.stage)
