"""Summarize frozen AU comparisons with paired amp-cluster intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from guitar_tone_match import AMPS
from quad_cortex.qc_catalog import CHAINS
from research.guitar_tone_evaluate import paired
from research.qc_tone_recovery import DIALS, save


def describe(values: list[float]) -> dict[str, Any]:
    return {"n": len(values), "mean": float(np.mean(values)), "std": float(np.std(values))}


def bank_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for fold in ("amp", "point"):
        for mode in ("same", "cross"):
            rows = [r for r in items if (r["fold"] == "amp") == (fold == "amp")
                    and r["mode"] == mode]
            for di in ("all", "P1", "P3"):
                group = [r for r in rows if di == "all" or r["di"].startswith(di)]
                entry: dict[str, Any] = {"n": len(group)}
                for k in (1, 3):
                    values = {name: [float(r["amp"] in r[name]["top"][:k]) for r in group]
                              for name in ("au", "calibrated")}
                    entry[f"top{k}"] = {name: describe(v) for name, v in values.items()} | {
                        "gain": paired([b-a for a, b in zip(values["au"], values["calibrated"],
                                                          strict=True)],
                                       [r["amp"] for r in group])}
                entry["dials"] = {}
                for dial in DIALS:
                    common = [r for r in group if dial in r["dials"]]
                    if not common:
                        continue
                    values = {name: [abs(r["dials"][dial]-r[name]["known_amp_dials"][dial])
                                     for r in common] for name in ("au", "calibrated")}
                    entry["dials"][dial] = {name: describe(v) for name, v in values.items()} | {
                        "gain": paired([a-b for a, b in zip(values["au"], values["calibrated"],
                                                          strict=True)],
                                       [r["amp"] for r in common])}
                result[f"{fold}/{mode}/{di}"] = entry
    return result


def search_summary(out: Path) -> dict[str, Any]:
    design = json.loads((out/"frozen.json").read_text())
    lookup = json.loads((out/"items.json").read_text())
    matched = {r["id"]: r for r in lookup if r["fold"] == "amp" and r["mode"] == "cross"}
    results = [json.loads(p.read_text()) for p in sorted((out/"au-search").glob("*.json"))]
    result: dict[str, Any] = {"expected": len(design["au_search_ids"]), "observed": len(results)}
    for domain in ("all", "neutral", "paired", "pcom"):
        for di in ("all", "P1", "P3"):
            group = [r for r in results if (domain == "all" or r["row"]["domain"] == domain)
                     and (di == "all" or r["row"]["di"].startswith(di))]
            if not group:
                continue
            entry: dict[str, Any] = {"n": len(group)}
            for name in ("v1", "v2"):
                valid = [r for r in group if "error" not in r[name]]
                entry[name] = {"valid": len(valid),
                               "errors": len(group)-len(valid)}
                for k in (1, 3):
                    top = [float(r["row"]["amp"] in r[name]["top"][:k]
                                 or r["row"]["amp"] in r[name]["ported_top"][:k])
                           for r in valid]
                    # The v1 native and PCOM lists are one alternative per family.
                    entry[name][f"top{k}"] = describe(top) if top else None
                if name == "v2":
                    # PR68 additionally reported Nolly-family stock proxy names. This
                    # is a projection, not a claim those names were emitted by v2.
                    proxy = []
                    for r in valid:
                        method = r[name]
                        ranked = [method["matched"]]+[
                            x["settings"] for x in sorted(
                                (x for x in method["trace"] if "loss" in x and "settings" in x),
                                key=lambda x: x["loss"])]
                        families = list(dict.fromkeys(s["family"] for s in ranked))
                        projected = [CHAINS[AMPS.index(f.removeprefix("nolly:"))][0]
                                     if f.startswith("nolly:") else "" for f in families]
                        proxy.append(projected)
                    for k in (1, 3):
                        hits = [float(r["row"]["amp"] in names[:k])
                                for r, names in zip(valid, proxy, strict=True)]
                        entry[name][f"legacy_stock_proxy_top{k}"] = (
                            describe(hits) if hits else None)
                entry[name]["dials"] = {}
                for dial in DIALS:
                    common = [r for r in valid if dial in r["row"]["dials"]
                              and r[name]["known_amp_nominal_dials"] is not None
                              and dial in r[name]["known_amp_nominal_dials"]]
                    if not common:
                        continue
                    baseline = [abs(r["row"]["dials"][dial]-
                                    r[name]["known_amp_nominal_dials"][dial]) for r in common]
                    ridge = [abs(r["row"]["dials"][dial]-
                                 matched[r["row"]["id"]]["ridge"][dial]) for r in common]
                    entry[name]["dials"][dial] = {"nominal_au": describe(baseline),
                        "ridge": describe(ridge), "gain": paired(
                            [a-b for a, b in zip(baseline, ridge, strict=True)],
                            [r["row"]["amp"] for r in common])}
            result[f"{domain}/{di}"] = entry
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("action", choices=("bank", "search"))
    a = p.parse_args()
    if a.action == "bank":
        items = json.loads((a.out/"au-bank-items.json").read_text())
        save(a.out/"au-bank-summary.json", bank_summary(items))
    else:
        save(a.out/"au-search-summary.json", search_summary(a.out))


if __name__ == "__main__":
    main()
