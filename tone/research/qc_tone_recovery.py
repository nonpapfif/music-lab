"""Frozen real-QC inverse matching benchmark. No hardware or original-data writes."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from guitar_fx import Audio
from guitar_tone_features import GROUPS, RATE, Profile, distance, profile
from guitar_tone_match import normalize, sha
from quad_cortex.reamp_dataset import ReampDataset, Render
from research.guitar_tone_evaluate import paired

HELD_AMPS = frozenset((
    "Brit 2203", "CA Duo Ch3 Modern", "US DLX 65 Reissue", "Bogna Uber Lead",
    "UK C30 TopBoost", "Nolly Crunch", "Cory Wong The Clean Machine", "Crunch Amp Ch2",
))
POINTS = ("low", "mid", "high", "dark", "bright")
DIALS = ("gain", "bass", "mid", "treble")
NEUTRAL = "212 Zila Fatboy V30 '02"
WEIGHTS = (1.,)*len(GROUPS)
START = RATE//4
FRAMES = RATE*4
SEED = 20261205


def save(path: Path, value: Any) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def point(row: Render) -> str:
    return row.id.removesuffix("-"+row.input_id).rsplit("-", 1)[-1]


def metadata(row: Render) -> dict[str, Any]:
    p = dict(row.blocks[0].parameters)
    dials = {}
    for name in DIALS:
        value = p.get(name, p.get("middle") if name == "mid" else None)
        if value is not None and value != "Off":
            dials[name] = float(value)
        elif name == "mid" and p.get("middle") is not None:
            dials[name] = float(p["middle"])
    cab = row.blocks[1].name if len(row.blocks) > 1 else None
    return {"id": row.id, "amp": row.blocks[0].name, "cab": cab,
            "di": row.input_id, "point": point(row), "dials": dials,
            "parameters": p, "sha256": row.audio.sha256,
            "domain": "pcom" if cab is None else "neutral" if cab == NEUTRAL else "paired"}


def freeze(manifest: Path, out: Path, expected_rows: int = 490,
           exclude_sha256: tuple[str, ...] = ()) -> None:
    ds = ReampDataset(manifest)
    for r in ds.renders.values():
        if r.kind == "verified_reamp" and r.capture.get("source_input_sha256") != (
                ds.inputs[r.input_id].sha256):
            raise ValueError(f"Input identity mismatch: {r.id}")
    rows = [metadata(r) for r in ds.renders.values() if r.kind == "verified_reamp"
            and r.input_id.startswith(("P1-", "P3-")) and point(r) in POINTS
            and r.audio.sha256 not in exclude_sha256]
    if len(rows) != expected_rows:
        raise ValueError(f"Expected {expected_rows} primary guitar rows; found {len(rows)}")
    keys = {(r["amp"], r["cab"], r["point"], r["di"]) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate amp/cab/point/DI primary row")
    amps = sorted({r["amp"] for r in rows})
    if not HELD_AMPS.issubset(amps):
        raise ValueError("Frozen amp split missing an amp")
    # Actual full AU search on one point per held amp chosen by sorted amp ordinal,
    # both DI and both available cabs. No choice based on target sound.
    selected = {amp: POINTS[i % len(POINTS)] for i, amp in enumerate(sorted(HELD_AMPS))}
    save(out/"frozen.json", {"manifest": str(manifest), "manifest_sha256": sha(manifest),
        "held_amps": sorted(HELD_AMPS), "train_amps": sorted(set(amps)-HELD_AMPS),
        "expected_rows": expected_rows, "exclude_sha256": exclude_sha256,
        "knob_folds": POINTS, "rows": rows, "window": [START, FRAMES],
        "au_search_ids": [r["id"] for r in rows if selected.get(r["amp"]) == r["point"]],
        "timing_calibration": ds.timing_calibration, "bootstrap_seed": 20261203})


def load_frozen(out: Path) -> tuple[dict[str, Any], ReampDataset]:
    design = json.loads((out/"frozen.json").read_text())
    manifest = Path(design["manifest"])
    if sha(manifest) != design["manifest_sha256"]:
        raise ValueError("Manifest changed")
    return design, ReampDataset(manifest)


def wave(ds: ReampDataset, row: dict[str, Any], shift: int = 0) -> Audio:
    lag = ds.renders[row["id"]].capture["latency_frames"]
    x = ds.read(row["id"])
    start = lag+START+shift
    return x[:, start:start+FRAMES]


def vector(p: Profile) -> np.ndarray:
    return np.concatenate([p[g]/np.sqrt(len(p[g])) for g in GROUPS])


def group_distance(a: Profile, b: Profile) -> np.ndarray:
    return np.asarray([np.mean(np.abs(a[g]-b[g])) for g in GROUPS])


def learned_weights(rows: list[dict[str, Any]], features: dict[str, Profile]
                    ) -> tuple[float, ...]:
    """Favor groups stable across DI/cab, relative to between-amp variation."""
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_key[(r["amp"], r["point"])].append(r)
    within = []
    means = []
    for group in by_key.values():
        for i, a in enumerate(group):
            for b in group[i+1:]:
                within.append(group_distance(features[a["id"]], features[b["id"]]))
        means.append((group[0]["amp"], {
            g: np.mean([features[r["id"]][g] for r in group], axis=0) for g in GROUPS}))
    between = [group_distance(a, b) for i, (amp, a) in enumerate(means)
               for other, b in means[i+1:] if amp != other]
    ratio = (np.mean(between, axis=0)+.01)/(np.mean(within, axis=0)+.01)
    return tuple(float(w) for w in ratio/ratio.mean())


def rank(query: Profile, rows: list[dict[str, Any]], features: dict[str, Profile],
         weights: tuple[float, ...]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: (distance(query, features[r["id"]], weights), r["id"]))


def unique_amps(ranked: list[dict[str, Any]]) -> list[str]:
    return list(dict.fromkeys(r["amp"] for r in ranked))


def ridge(train: list[dict[str, Any]], features: dict[str, Profile],
          query: Profile, dial: str) -> float:
    complete = [r for r in train if dial in r["dials"]]
    x = np.asarray([vector(features[r["id"]]) for r in complete])
    y = np.asarray([r["dials"][dial] for r in complete])
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .02)
    z = (x-mean)/scale
    coef = np.linalg.solve(z.T@z+10*np.eye(z.shape[1]), z.T@(y-y.mean()))
    return float(np.clip(y.mean()+((vector(query)-mean)/scale)@coef, 0, 10))


def prediction(query: Profile, test: dict[str, Any], train: list[dict[str, Any]],
               features: dict[str, Profile], weights: tuple[float, ...]) -> dict[str, Any]:
    ranked = rank(query, train, features, weights)
    known = next((r for r in ranked if r["amp"] == test["amp"]), None)
    amps = unique_amps(ranked)
    return {"top": amps[:3], "cab": ranked[0]["cab"], "nearest": ranked[0]["id"],
            "known_amp_dials": known["dials"] if known else None}


def metric_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    ans: dict[str, Any] = {"n": len(items)}
    clusters = [r["amp"] for r in items]
    for name in ("lookup", "weighted"):
        ans[name] = {f"top{k}": float(np.mean([r["amp"] in r[name]["top"][:k]
                                               for r in items])) for k in (1, 3)}
        ans[name]["cab_exact"] = float(np.mean([r["cab"] == r[name]["cab"] for r in items]))
    ans["paired_top1"] = paired([float(r["amp"] == r["weighted"]["top"][0])-
                                float(r["amp"] == r["lookup"]["top"][0]) for r in items],
                               clusters)
    ans["dials"] = {}
    for dial in DIALS:
        rows = [r for r in items if dial in r["dials"]]
        if not rows:
            continue
        a = [abs(r["dials"][dial]-5) for r in rows]
        b = [abs(r["dials"][dial]-r["ridge"][dial]) for r in rows]
        d: dict[str, Any] = {"midpoint_mae": float(np.mean(a)), "ridge_mae": float(np.mean(b)),
            "gain_vs_midpoint": paired([x-y for x, y in zip(a, b, strict=True)],
                                       [r["amp"] for r in rows])}
        common = [r for r in rows if r["lookup"]["known_amp_dials"] is not None
                  and dial in r["lookup"]["known_amp_dials"]]
        if common:
            for name in ("lookup", "weighted"):
                d[name+"_mae"] = float(np.mean([
                    abs(r["dials"][dial]-r[name]["known_amp_dials"][dial]) for r in common]))
            d["known_amp_n"] = len(common)
        ans["dials"][dial] = d
    return ans


def run(out: Path) -> None:
    design, ds = load_frozen(out)
    rows = design["rows"]
    features = {r["id"]: profile(normalize(wave(ds, r), .1)) for r in rows}
    save(out/"features.json", {k: {g: v.tolist() for g, v in p.items()}
                              for k, p in features.items()})
    results = []
    # Entire amp holdout plus independent leave-one-point-out folds.
    for fold in ("amp", *POINTS):
        train = [r for r in rows if (r["amp"] not in HELD_AMPS if fold == "amp"
                                    else r["point"] != fold)]
        test = [r for r in rows if r not in train]
        weights = learned_weights(train, features)
        for row in test:
            query = features[row["id"]]
            ridge_dials = {d: ridge(train, features, query, d) for d in row["dials"]}
            for mode in ("same", "cross", "neutral-only", "level-offset"):
                candidates = [r for r in train if (r["di"] != row["di"] if mode == "cross"
                              else r["di"] == row["di"])
                              and (mode != "neutral-only" or r["domain"] != "paired")]
                q = profile(wave(ds, row, 2)*.25) if mode == "level-offset" else query
                results.append(row | {"fold": fold, "mode": mode, "weights": weights,
                    "ridge": ridge_dials if mode != "level-offset" else {
                        d: ridge(train, features, q, d) for d in row["dials"]},
                    "lookup": prediction(q, row, candidates, features, WEIGHTS),
                    "weighted": prediction(q, row, candidates, features, weights)})
        print(f"Finished {fold}: {len(test)} targets", flush=True)
    save(out/"items.json", results)
    summary = {}
    for fold in ("amp", "point"):
        for mode in ("same", "cross", "neutral-only", "level-offset"):
            subset = [r for r in results if (r["fold"] == "amp") == (fold == "amp")
                      and r["mode"] == mode]
            for domain in ("all", "neutral", "paired", "pcom"):
                for di in ("all", "P1", "P3"):
                    group = [r for r in subset if (domain == "all" or r["domain"] == domain)
                             and (di == "all" or r["di"].startswith(di))]
                    if group:
                        summary[f"{fold}/{mode}/{domain}/{di}"] = metric_summary(group)
    save(out/"summary.json", summary)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("action", choices=("freeze", "run"))
    p.add_argument("--manifest", type=Path)
    p.add_argument("--expected-rows", type=int, default=490)
    p.add_argument("--exclude-sha256", action="append", default=[])
    a = p.parse_args()
    if a.action == "freeze":
        if a.manifest is None:
            p.error("--manifest required")
        freeze(a.manifest, a.out, a.expected_rows, tuple(a.exclude_sha256))
    else:
        run(a.out)


if __name__ == "__main__":
    main()
