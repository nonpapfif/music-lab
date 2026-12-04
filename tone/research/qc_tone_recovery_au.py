"""Score shipped AU searches and fixed measured amp-only AU bank against QC."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from guitar_tone_features import GROUPS, RATE, Profile, distance, profile
from guitar_tone_match import (
    AMPS,
    Renderer,
    estimate,
    from_estimates,
    normalize,
    output_channels,
    prepare_di,
    search,
    sha,
)
from guitar_tone_match2 import AMP_NAMES, RigRenderer, from_v1, search2
from guitar_tone_rigs import CabLibrary
from quad_cortex.qc_catalog import CHAINS
from research.qc_tone_recovery import (
    DIALS,
    FRAMES,
    HELD_AMPS,
    POINTS,
    START,
    WEIGHTS,
    load_frozen,
    rank,
    save,
    unique_amps,
    wave,
)


def search_result(trace: list[dict[str, Any]], method: str, truth: str,
                  best: dict[str, Any]) -> dict[str, Any]:
    def names(s: dict[str, Any]) -> tuple[str, ...]:
        if method == "v1":
            return (CHAINS[AMPS.index(s["amp"])][0], "Nolly "+s["amp"])
        return (AMP_NAMES[s["family"]],)

    candidates = sorted([r for r in trace if "loss" in r and "settings" in r],
                        key=lambda r: r["loss"])
    # Top-1 uses actual selected final setting; top-3 uses distinct amp families
    # among search candidates rather than counting different knob variants.
    ranked = list(dict.fromkeys([names(best)[0]]+[names(r["settings"])[0]
                                                 for r in candidates]))
    ported = list(dict.fromkeys([names(best)[-1]]+[names(r["settings"])[-1]
                                                 for r in candidates]))
    known = next((r["settings"] for r in candidates if truth in names(r["settings"])), None)
    return {"top": ranked[:3], "ported_top": ported[:3],
            "known_amp_nominal_dials": {d: known[d]/10 for d in DIALS if d in known}
            if known else None, "matched": best, "trace": trace}


def run_search(out: Path, modelpath: Path, cabpath: Path, shard: int, shards: int) -> None:
    design, ds = load_frozen(out)
    model = json.loads(modelpath.read_text())
    library = CabLibrary.load(cabpath)
    renderer = Renderer()
    rows = [r for r in design["rows"] if r["id"] in design["au_search_ids"]]
    dest = out/"au-search"
    dest.mkdir(exist_ok=True)
    for i, row in enumerate(rows):
        if i % shards != shard:
            continue
        path = dest/(row["id"]+".json")
        if path.exists():
            continue
        ref = wave(ds, row)
        # Opposite pickup played for the same stimulus; recorded level retained.
        other = next(k for k in ds.inputs if k.startswith("P") and k != row["di"])
        di = prepare_di(ds.inputs[other].read()[:, START:START+FRAMES], level=None)
        capture = ds.renders[row["id"]]
        initial = from_estimates(estimate(capture.audio.path,
                                          (START+capture.capture["latency_frames"])/RATE,
                                          FRAMES/RATE, model))
        result: dict[str, Any] = {"row": row, "probe": other,
                                  "model_sha256": sha(modelpath), "cabs_sha256": sha(cabpath)}
        try:
            def render(audio: Any, settings: Any, reference: Any = ref) -> Any:
                return normalize(output_channels(renderer.render(audio, settings), reference), .1)
            best, _, trace = search(ref, di, initial, render)
            # Render selected candidate again: explicit readback for final setting.
            renderer.render(di, best)
            result["v1"] = search_result(trace, "v1", row["amp"],
                                         asdict(renderer.actual_settings(best)))
            result["v1"]["best_loss"] = float(min(r["loss"] for r in trace))
        except (ValueError, RuntimeError) as exc:
            result["v1"] = {"error": str(exc)}
        try:
            best2, _, trace2 = search2(ref, di, from_v1(initial), RigRenderer(library, ref),
                                       16., 3, 200)
            result["v2"] = search_result(trace2, "v2", row["amp"], asdict(best2))
            result["v2"]["best_loss"] = trace2[-1]["loss"]
        except (ValueError, RuntimeError) as exc:
            result["v2"] = {"error": str(exc)}
        save(path, result)
        print(row["id"], {k: result[k].get("top", result[k].get("error"))
                          for k in ("v1", "v2")}, flush=True)


def bank(out: Path, sweep: Path) -> None:
    design, ds = load_frozen(out)
    rows = [r for r in design["rows"] if r["domain"] == "pcom"]
    au: dict[str, Profile] = {}
    qc: dict[str, Profile] = {}
    hashes = {}
    for row in rows:
        folder = row["id"].removesuffix("-"+row["di"])
        receipt_path = ((sweep.parent/"nolly-crunch-low-retry" if folder == "nolly-crunch-low"
                         else sweep/folder)/(row["di"]+"-au.json"))
        receipt = json.loads(receipt_path.read_text())
        path = Path(receipt["audio_path"])
        if sha(path) != receipt["audio_sha256"]:
            raise ValueError(f"AU audio hash mismatch: {path}")
        if receipt["request"]["input_sha256"] != ds.inputs[row["di"]].sha256:
            raise ValueError(f"AU DI mismatch: {path}")
        # QC calibrated window; AU renders already use input sample clock.
        from guitar_tone_match import read
        au[row["id"]] = profile(read(path, START/RATE, FRAMES/RATE))
        qc[row["id"]] = profile(wave(ds, row))
        hashes[row["id"]] = {"audio": str(path), "sha256": sha(path),
                             "receipt_sha256": sha(receipt_path)}
    results = []
    for fold in ("amp", *POINTS):
        train = [r for r in rows if (r["amp"] not in HELD_AMPS if fold == "amp"
                                    else r["point"] != fold)]
        test = [r for r in rows if r not in train]
        # Mean additive group-wise residual, estimated exclusively on QC train amps/points.
        # All AU hypotheses are allowed: unlike measured lookup, unseen QC amps can be ranked.
        correction = {g: np.mean([qc[r["id"]][g]-au[r["id"]][g] for r in train], axis=0)
                      for g in GROUPS}
        calibrated = {k: {g: v[g]+correction[g] for g in GROUPS} for k, v in au.items()}
        for row in test:
            for mode in ("same", "cross"):
                candidates = [r for r in rows if (r["di"] != row["di"] if mode == "cross"
                                                  else r["di"] == row["di"])]
                entry = row | {"fold": fold, "mode": mode}
                for name, profiles in (("au", au), ("calibrated", calibrated)):
                    ranked = rank(qc[row["id"]], candidates, profiles, WEIGHTS)
                    known = next(r for r in ranked if r["amp"] == row["amp"])
                    entry[name] = {"top": unique_amps(ranked)[:3],
                                   "known_amp_dials": known["dials"],
                                   "known_amp_point": known["point"],
                                   "loss": distance(qc[row["id"]], profiles[ranked[0]["id"]],
                                                    WEIGHTS)}
                results.append(entry)
    save(out/"au-bank-items.json", results)
    save(out/"au-bank-provenance.json", hashes)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("action", choices=("bank", "search"))
    p.add_argument("--sweep", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--cabs", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    if a.action == "bank":
        bank(a.out, a.sweep)
    else:
        run_search(a.out, a.model, a.cabs, a.shard, a.shards)


if __name__ == "__main__":
    main()
