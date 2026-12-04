"""Report paired real/controlled tone metrics and keep failed items visible."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from research.guitar_tone_evaluate import paired
from research.tone_real_targets import checked, load, save


def aggregate(rows: list[dict[str, Any]], baseline: str, candidate: str) -> list[dict[str, Any]]:
    """Only paired available items; report exact denominator and cluster count."""
    eligible = [r for r in rows if baseline in r["scores"] and candidate in r["scores"]]
    if not eligible:
        return []
    common = set.intersection(*(set(r["scores"][method]) for r in eligible
                                for method in (baseline, candidate)))
    out = []
    for metric in sorted(common):
        if metric in ("source_preset",):
            continue
        a = [float(r["scores"][baseline][metric]) for r in eligible]
        b = [float(r["scores"][candidate][metric]) for r in eligible]
        # Only peak agreement is larger-is-better; all other reported scores are distances.
        direction = 1 if metric == "peak_agreement" else -1
        diff = [y - x for x, y in zip(a, b, strict=True)]
        out.append({
            "baseline": baseline, "candidate": candidate, "metric": metric,
            "a_mean": float(np.mean(a)), "a_sd": float(np.std(a)),
            "b_mean": float(np.mean(b)), "b_sd": float(np.std(b)),
            "delta": paired(diff, [r["cluster"] for r in eligible]),
            "wins": sum(direction * x > 1e-8 for x in diff),
            "ties": sum(abs(x) <= 1e-8 for x in diff),
        })
    return out


def collect(root: Path) -> dict[str, list[dict[str, Any]]]:
    historical = load(root / "historical-scores.json")
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in historical:
        if r["kind"] == "guitar":
            cohort = r["cohort"] + ("-separated" if r["domain"] == "separated" else "-clean")
            for basis in ("clean", "oracle"):
                groups.setdefault(cohort + "-" + basis, []).append({
                    "id": r["id"], "cluster": r["cluster"],
                    "scores": {k: r["scores"][k][basis] for k in ("v1", "v2")},
                })
        else:
            groups.setdefault("pr69-edited-plugin", []).append(r)
    prior = load(root / "prior-qc-scores.json")
    for label, keep in (("all", prior), ("old12", [r for r in prior if r["prior_12"]]),
                        ("new16", [r for r in prior if not r["prior_12"]])):
        groups["qc-prior-8-12-" + label] = keep
    manifests = [load(root / "frozen.json")]
    if (root / "frozen-wasure.json").exists():
        manifests.append(load(root / "frozen-wasure.json"))
    for cfg in manifests:
        for row in cfg["rows"]:
            kind, ident = row["kind"], row["id"]
            dest = root / kind / ident
            scope = {"qc": "qc-fresh-2-6", "song": "song-p3",
                     "synth": row.get("domain", "")}[kind]
            rec = {"id": ident, "cluster": row["cluster"], "scores": {}}
            if (dest / "scores.json").is_file():
                rec["scores"] = load(dest / "scores.json")
            groups.setdefault(scope, []).append(rec)
            if kind == "qc":
                subset = "old12" if row["prior_12"] else "new16"
                groups.setdefault(scope + "-" + subset, []).append(rec)
                tr = {"id": ident, "cluster": row["cluster"], "scores": {}}
                if (dest / "transfer.json").is_file():
                    raw = load(dest / "transfer.json")
                    tr["scores"] = {"default": raw["default"]}
                    tr["scores"].update({
                        f"{k}-{v}": raw[k][v] for k in ("v1", "v2")
                        for v in ("earlier", "fresh", "selected")
                    })
                elif (dest / "earlier-transfer.json").is_file():
                    raw = load(dest / "earlier-transfer.json")
                    tr["scores"] = {"default": raw["default"]}
                    tr["scores"].update({
                        f"{k}-earlier": raw[k]["score"] for k in ("v1", "v2")
                    })
                groups.setdefault("qc-transfer-14-18", []).append(tr)
                groups.setdefault("qc-transfer-14-18-" + subset, []).append(tr)
            elif kind == "song":
                same = {"id": ident, "cluster": row["cluster"], "scores": {}}
                if (dest / "same-di-scores.json").is_file():
                    same["scores"] = load(dest / "same-di-scores.json")
                groups.setdefault("song-same-di-blind", []).append(same)
    if (root / "synth-repeat-scores.json").is_file():
        for row in load(root / "synth-repeat-scores.json"):
            groups.setdefault(row["domain"] + "-repeats", []).append(row)
    return groups


def comparisons(group: str) -> tuple[tuple[str, str], ...]:
    if group.startswith("qc-transfer"):
        return (("default", "v1-earlier"), ("default", "v2-earlier"),
                ("v1-earlier", "v2-earlier"), ("v1-fresh", "v2-fresh"),
                ("v2-earlier", "v2-selected"), ("v2-fresh", "v2-selected"))
    if group in ("pr69-edited-plugin", "estimated_song_stem", "archived_custom_plugin_render"):
        return (("retrieval", "legacy"), ("retrieval", "adaptive"), ("legacy", "adaptive"))
    if group.endswith("-repeats"):
        return (("retrieval", "legacy"), ("retrieval-adaptive", "adaptive"),
                ("legacy", "adaptive"), ("retrieval", "retrieval-adaptive"))
    if group == "song-same-di-blind":
        return (("default", "v2"), ("qc_prior", "v2"))
    if group.startswith(("qc", "song")):
        return (("v1", "v2"), ("default", "v2"))
    return (("v1", "v2"),)


def summarize(root: Path) -> None:
    groups = collect(root)
    summary = {}
    lines = ["# Independent metric tables", "",
             "Each comparison is paired. SD is population spread. "
             "Delta is candidate minus baseline.",
             "Peak agreement is larger-is-better. Other metrics are smaller-is-better.", ""]
    for name, rows in groups.items():
        summary[name] = {"items": rows, "pairs": []}
        available = sum(bool(r["scores"]) for r in rows)
        lines += [f"## {name}", "",
                  f"Expected {len(rows)}; any available score {available}.",
                  "", "| Baseline | Candidate | Metric | n (clusters) | Baseline mean ± SD | "
                  "Candidate mean ± SD | Delta [95% interval] | Wins/ties |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        for baseline, candidate in comparisons(name):
            for r in aggregate(rows, baseline, candidate):
                summary[name]["pairs"].append(r)
                d = r["delta"]
                lines.append(
                    f"| {baseline} | {candidate} | {r['metric']} | {d['n']} ({d['clusters']}) | "
                    f"{r['a_mean']:.4f} ± {r['a_sd']:.4f} | "
                    f"{r['b_mean']:.4f} ± {r['b_sd']:.4f} | "
                    f"{d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | "
                    f"{r['wins']}/{r['ties']} |"
                )
        lines += ["", "| Item | Available scores |", "|---|---|"]
        for r in rows:
            values = []
            for method, scores in r["scores"].items():
                metrics = ", ".join(f"{key} {value:.4f}" for key, value in scores.items()
                                    if isinstance(value, (int, float)))
                values.append(f"{method}: {metrics}")
            lines.append(f"| {r['id']} | {'; '.join(values) if values else 'missing/failed'} |")
        lines.append("")
    save(root / "metrics.json", summary)
    (root / "TABLES.md").write_text("\n".join(lines) + "\n")


def switch_design(root: Path, truth_path: Path, digest: str) -> None:
    """Compare five documented effect block switches, not calibrated physical dials."""
    truth = load(checked(str(truth_path), digest))
    fields = {"comp": "comp", "drive": "drive", "mod": "chorus_mix",
              "delay": "delay_mix", "reverb": "reverb_mix"}
    rows = []
    for item in truth["rows"]:
        if item["truth"] is None:
            continue
        ident = item["scene"]
        values = {}
        for version in ("v1", "v2"):
            receipt = root / "qc" / ident / version / "match.json"
            if receipt.is_file():
                settings = load(receipt)["matched"]
                values[version] = {
                    name: int(bool(settings[key]) == item["truth"]["switches"][name])
                    for name, key in fields.items()
                }
        rows.append({"id": ident, "cluster": ident[:2], "truth": item["truth"]["switches"],
                     "scores": values})
    save(root / "switch-design.json", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--truth-sha256")
    args = parser.parse_args()
    summarize(args.root)
    if args.truth:
        if not args.truth_sha256:
            parser.error("--truth-sha256 is required with --truth")
        switch_design(args.root, args.truth, args.truth_sha256)


if __name__ == "__main__":
    main()
