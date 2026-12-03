"""Final modulation-rate ablation: stereo phase and moving comb-filter cues."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from guitar_fx import read_audio
from guitar_fx_detail import evaluate_detail, modulation_features, predict_modulation_rate
from research.guitar_fx_au_grid3 import read_grid, render_grid
from research.guitar_fx_round2_fit import domain_weights, solve
from research.guitar_fx_round3 import (
    baseline,
    score_numeric,
    validate_training_players,
    with_gain_probe,
)


def collect(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for i, row in enumerate(rows):
        if "mod_rate_hz" not in row["truth"] or "error" in row:
            continue
        audio = read_audio(Path(row["path"]), row.get("start_s", 0), 4)
        x, direct = modulation_features(audio)
        result.append(dict(row, mod_features=x.tolist(), mod_direct=direct))
        if len(result)%100 == 0:
            print("modulation measurements", len(result), "/", i+1, flush=True)
    return result


def select(train: list[dict[str, Any]], tune: list[dict[str, Any]],
           v2: dict[str, Any], prior: dict[str, Any]
           ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    name = "mod_rate_hz"
    w = domain_weights(train)
    y = np.asarray([r["truth"][name] for r in train])
    old = [baseline(r, v2) for r in tune]
    v2_guess = np.asarray([p[name] for p in old])
    grid_guess = np.asarray([evaluate_detail(r["features"], r["extra"], r["measurements"],
                                             p, prior)[name]
                             for r, p in zip(tune, old, strict=True)])
    candidates: list[dict[str, Any]] = [
        {"method": "v2", "score": score_numeric(tune, name, v2_guess)},
        {"method": "grid", "score": score_numeric(tune, name, grid_guess)},
    ]
    records: list[tuple[float, dict[str, Any]]] = [
        (float(r["score"]), r) for r in candidates]
    for i in range(5):
        estimates = np.asarray([r["mod_direct"][i] for r in tune])
        head = {"method": "direct", "index": i}
        records.append((score_numeric(tune, name, estimates), head))
    for block in ("new", "combined"):
        def matrix(rows: list[dict[str, Any]], selected: str = block) -> np.ndarray:
            return np.asarray([r["mod_features"] if selected == "new" else
                               r["features"]+r["extra"]+r["mod_features"] for r in rows])

        a, b = matrix(train), matrix(tune)
        mu = np.average(a, axis=0, weights=w)
        sigma = np.maximum(np.sqrt(np.average((a-mu)**2, axis=0, weights=w)), .001)
        a, b = (np.clip((v-mu)/sigma, -8, 8) for v in (a, b))
        centers = a[np.random.default_rng(1932).choice(len(a), min(256, len(a)), replace=False)]
        for method, gamma in (("ridge", 0.), ("kernel", .25), ("kernel", 1.), ("kernel", 4.)):
            if method == "kernel":
                def kernel(v: np.ndarray, g: float = gamma,
                           c: np.ndarray = centers) -> np.ndarray:
                    return np.asarray(np.exp(-g*np.maximum(
                        (v**2).mean(axis=1)[:, None]+(c**2).mean(axis=1)[None, :]
                        -2*v@c.T/v.shape[1], 0)))
                za, zb = kernel(a), kernel(b)
            else:
                za, zb = a, b
            for reg in ((3., 30., 300.) if method == "ridge" else (.1, 1., 10.)):
                f, g = np.c_[np.ones(len(za)), za], np.c_[np.ones(len(zb)), zb]
                coef = solve(f, y, w, reg)
                guess = np.clip(g@coef, y.min(), y.max())
                head = {"method": method, "block": block, "mean": mu.tolist(),
                        "scale": sigma.tolist(), "weights": coef.tolist(),
                        "min": float(y.min()), "max": float(y.max()), "reg": reg}
                if method == "kernel":
                    head.update(gamma=gamma, centers=centers.tolist())
                records.append((score_numeric(tune, name, guess), head))
    best = min(records, key=lambda r: r[0])
    return best[1], [{"score": score, **{k: v for k, v in head.items() if k not in
                                       ("mean", "scale", "weights", "centers")}}
                     for score, head in records]


def main(root: Path, prior: Path) -> None:
    out = root/"mod-rate"
    out.mkdir(exist_ok=True)
    data = {}
    for split in ("train", "tune"):
        cache = out/f"{split}.json"
        if not cache.exists():
            rows = json.loads((root/f"features-{split}.json").read_text())
            rows.extend(read_grid(root/"au-grid", split))
            cache.write_text(json.dumps(collect(rows)))
        data[split] = json.loads(cache.read_text())
    validate_training_players(data["train"]+data["tune"])
    v2 = with_gain_probe(json.loads((prior/"round2/models/selected-model.json").read_text()))
    grid = json.loads((root/"au-grid/detail-model.json").read_text())
    model, trials = select(data["train"], data["tune"], v2, grid)
    (out/"model.json").write_text(json.dumps(model))
    (out/"tuning-trials.json").write_text(json.dumps(trials, indent=2))
    if model["method"] not in {"v2", "grid"}:
        grid_artifact = json.loads((root/"au-grid/selected-model.json").read_text())
        (out/"selected-model.json").write_text(
            json.dumps(dict(grid_artifact, modulation_detail=model)))
    print("selected", {k: v for k, v in model.items() if k not in
                       ("mean", "scale", "weights", "centers")}, flush=True)


def rate_prediction(row: dict[str, Any], model: dict[str, Any], fallback: float) -> float:
    return predict_modulation_rate(row["features"], row["extra"], row["mod_features"],
                                   row["mod_direct"], model, fallback)


def score_rate(rows: list[dict[str, Any]], v2: dict[str, Any], grid: dict[str, Any],
               rate: dict[str, Any], output: Path) -> None:
    labeled = [r for r in rows if "mod_rate_hz" in r["truth"]]
    measured = collect(labeled)
    items = []
    for row in measured:
        old = baseline(row, v2)
        updated = evaluate_detail(row["features"], row["extra"], row["measurements"], old, grid)
        value = rate_prediction(row, rate, updated["mod_rate_hz"])
        items.append({"id": row["id"], "domain": row["domain"], "source": row["source"],
                      "path": row["path"], "start_s": row.get("start_s", 0),
                      "truth": row["truth"]["mod_rate_hz"],
                      "v2": old["mod_rate_hz"], "grid": updated["mod_rate_hz"], "rate": value,
                      "v2_active": old["presence_modulation"] == "on",
                      "grid_active": updated["presence_modulation"] == "on"})
    result: dict[str, Any] = {}
    for domain in sorted({r["domain"] for r in labeled}):
        domain_items = [r for r in items if r["domain"] == domain]
        total = sum(r["domain"] == domain for r in labeled)
        result[domain] = {}
        for name in ("v2", "grid", "rate"):
            errors = np.asarray([abs(r[name]-r["truth"]) for r in domain_items])
            active = np.asarray([r["v2_active" if name == "v2" else "grid_active"]
                                 for r in domain_items])
            result[domain][name] = {"n": total, "n_predicted": len(errors),
                                    "mae": float(errors.mean()), "sd": float(errors.std()),
                                    "within_0_5_hz": float(np.sum(errors <= .5))/total,
                                    "joint": float(np.sum((errors <= .5) & active))/total}
    output.with_suffix(".json").write_text(json.dumps(result, indent=2))
    output.with_name(output.name+"-items.json").write_text(json.dumps(items, indent=2))


def real_manifests(root: Path, egfx: Path | None = None, idmt: Path | None = None
                   ) -> dict[str, Path]:
    return {"egfx": egfx or root/"data/egfx/official/manifest.json",
            "idmt": idmt or root/"data/idmt/sample/manifest.json"}


def test(root: Path, prior: Path, egfx: Path | None = None, idmt: Path | None = None) -> None:
    from research.guitar_fx_real_evaluate import real_row
    from research.guitar_fx_round3 import measure

    out = root/"mod-rate"
    selected = json.loads((out/"model.json").read_text())
    if selected["method"] in {"v2", "grid"}:
        raise ValueError("No new rate head selected")
    v2 = with_gain_probe(json.loads((prior/"round2/models/selected-model.json").read_text()))
    grid = json.loads((root/"au-grid/detail-model.json").read_text())
    fresh = out/"fresh"
    render_grid(fresh, prior, "test", "Cory Wong", seed_offset=410000)
    rows = [row for file in sorted((fresh/"renders").glob("*.json"))
            for row in json.loads(file.read_text())["rows"]]
    score_rate(rows, v2, grid, selected, out/"fresh-rate-test")
    repeat = json.loads((root/"features-test.json").read_text())
    repeat.extend(read_grid(root/"au-grid", "test"))
    for domain, manifest in real_manifests(root, egfx, idmt).items():
        for item in json.loads(manifest.read_text()):
            row = real_row(item, domain)
            if "mod_rate_hz" in row["truth"]:
                repeat.append(measure(row))
    score_rate(repeat, v2, grid, selected, out/"repeat-rate-test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--egfx-manifest", type=Path)
    parser.add_argument("--idmt-manifest", type=Path)
    args = parser.parse_args()
    if args.test:
        test(args.root, args.prior, args.egfx_manifest, args.idmt_manifest)
    else:
        main(args.root, args.prior)
