"""Summarize paired real-DI/QC receipts; never substitute incomplete pairs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

from research.real_guitar_gt import pairs

Record = dict[str, Any]
METRICS = {
    "Raw onset/pitch F1, supported subset": ("raw_supported_subset", "onset_pitch_f1"),
    "Raw onset/pitch F1": ("raw_corrected", "onset_pitch_f1"),
    "Raw onset+offset F1": ("raw_corrected", "onset_offset_f1"),
    "Raw onset-only F1": ("raw_corrected", "onset_only_f1"),
    "Pitch given onset match": ("raw_corrected", "pitch_given_onset"),
    "Intended (unadjusted pitch) raw onset F1": ("raw_intended", "onset_pitch_f1"),
    "Written TAB exact F1, supported subset": ("written_tab_subset", "tab_f1"),
    "Written TAB exact given matched attacks": ("written_tab_subset", "tab_given_pitch_onset"),
    "Written TAB exact F1, nominal grid": ("written_grid_subset", "tab_f1"),
    "Printed palm-mute F1": ("written_pm", "onset_pitch_f1"),
}
CLEAN = {"7A-A", "7A-E", "7A-H", "7B-A", "7B-E", "7D-A", "7D-E", "7E-A", "7F-E", "7F-F", "7F-G"}
HIGH = {
    "7A-C",
    "7A-D",
    "7A-G",
    "7B-G",
    "7B-H",
    "7C-E",
    "7C-F",
    "7C-G",
    "7C-H",
    "7E-G",
    "7E-H",
    "7G-F",
    "7G-G",
    "7G-H",
}


def paired_stats(pairs: list[tuple[str, float, float]]) -> Record:
    a = np.array([p[1] for p in pairs])
    b = np.array([p[2] for p in pairs])
    delta = b - a
    groups: dict[str, list[float]] = defaultdict(list)
    for (group, _, _), d in zip(pairs, delta, strict=True):
        groups[group].append(float(d))
    g = list(groups.values())
    rng = np.random.default_rng(20261204)
    draws = [
        float(np.mean([v for i in sample for v in g[i]]))
        for sample in rng.integers(0, len(g), size=(2000, len(g)))
    ]
    return {
        "n": len(a),
        "base_mean": float(a.mean()),
        "master_mean": float(b.mean()),
        "base_sd": float(a.std()),
        "master_sd": float(b.std()),
        "delta": float(delta.mean()),
        "low": float(np.percentile(draws, 2.5)),
        "high": float(np.percentile(draws, 97.5)),
        "wins": int(np.count_nonzero(delta > 0)),
        "losses": int(np.count_nonzero(delta < 0)),
    }


def sdr(item: Record, root: Path) -> Record:
    stem = root / "separated" / item["scene"] / "stems/guitar.flac"
    a, sr = sf.read(item["guitar"], always_2d=True)
    prep = json.loads((root / "prepared" / item["scene"] / "manifest.json").read_text())
    a *= 10 ** (prep["source"]["gain_db"] / 20)
    b, tr = sf.read(stem, always_2d=True)
    if sr != tr:
        from math import gcd

        common = gcd(sr, tr)
        a = signal.resample_poly(a, tr // common, sr // common, axis=0)
    if abs(len(a) - len(b)) > 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Unaligned mixture target")
    n = min(len(a), len(b))
    a, b = a[:n].ravel(), b[:n].ravel()
    proj = np.dot(a, b) / np.dot(a, a) * a
    return {
        "sdr_db": float(10 * np.log10(np.dot(a, a) / np.dot(a - b, a - b))),
        "si_sdr_db": float(10 * np.log10(np.dot(proj, proj) / np.dot(b - proj, b - proj))),
    }


def cut_counts(item: Record, result: Record, verification: dict[str, Record]) -> Record:
    take = verification[item["id"] if item["condition"] == "DI" else "P1"]
    delay = item["latency"]
    known = [
        dict(n, start=n["start"] + delay, end=n["end"] + delay)
        for r in take["notes"]
        if (n := r.get("measured_reference")) is not None
    ]
    raw = result["raw"]
    return {
        "n": len(known),
        "matched": len(pairs(known, raw)),
        "correct": len(pairs(known, raw, offset=True)),
    }


def report(root: Path) -> None:
    frozen = json.loads((root / "di-tab-v1.json").read_text())
    verification = {
        r["id"]: r for r in json.loads((root / "di-waveform-verification.json").read_text())
    }
    all_rows = []
    rows = []
    for item in frozen["items"]:
        p = root / "base-written" / (item["id"] + ".json")
        q = root / "master-written" / (item["id"] + ".json")
        row = {
            "id": item["id"],
            "condition": item["condition"],
            "scene": item.get("scene", ""),
            "base": p.exists(),
            "master": q.exists(),
        }
        all_rows.append(row)
        if not (p.exists() and q.exists()):
            continue
        a, b = json.loads(p.read_text()), json.loads(q.read_text())
        item_row = dict(
            row, base_result=a, master_result=b, group=item.get("scene", item["id"])[:2]
        )
        for version, result in (("base", a), ("master", b)):
            item_row[version + "_cut"] = cut_counts(item, result, verification)
        if item["condition"] == "mix":
            item_row.update(sdr(item, root))
        rows.append(item_row)
    fields = ["id", "condition", "scene", "base", "master"]
    for metric in METRICS:
        for version in ("base", "master"):
            fields.append(version + " " + metric)
    fields.extend(
        [
            "base raw count",
            "master raw count",
            "base PM TP",
            "master PM TP",
            "base PM written",
            "master PM written",
            "base bend reachable",
            "master bend reachable",
            "base vibrato reachable",
            "master vibrato reachable",
            "master mixed policy",
            "sdr_db",
            "si_sdr_db",
        ]
    )
    by_id = {r["id"]: r for r in rows}
    with (root / "note-items.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for inv in all_rows:
            out = dict(inv)
            if (r := by_id.get(inv["id"])) is not None:
                for metric, (section, key) in METRICS.items():
                    for version in ("base", "master"):
                        out[version + " " + metric] = r[version + "_result"][section][key]
                for version in ("base", "master"):
                    v = r[version + "_result"]
                    out.update(
                        {
                            version + " raw count": v["raw_corrected"]["m"],
                            version + " PM TP": v["written_pm"]["onset_pitch_tp"],
                            version + " PM written": v["written_pm"]["m"],
                            version + " bend reachable": v["bend_reachable"],
                            version + " vibrato reachable": v["vibrato_reachable"],
                        }
                    )
                out["master mixed policy"] = r["master_result"]["mixed_policy"]
                for key in ("sdr_db", "si_sdr_db"):
                    if key in r:
                        out[key] = r[key]
            w.writerow(out)
    lines = [
        "## Paired transcription and actual TAB results",
        "",
        f"Completed paired items: {len(rows)} / {len(all_rows)}. See note-items.csv for every item.",
        "",
        "Values are item macro means ± population SD; delta interval is a descriptive slot/take-cluster bootstrap, 2,000 draws.",
        "The five takes and six song-board slots are not independent performers.",
        "",
        "| Condition | Metric | Paired n | Base | Master | Delta [95% interval] | Wins/losses |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    cohorts = {
        "DI all": [r for r in rows if r["condition"] == "DI"],
        "DI P1-P4": [r for r in rows if r["condition"] == "DI" and r["id"] != "P5"],
        "DI P5 report-only": [r for r in rows if r["id"] == "P5"],
    }
    for condition in ("out3-reamp", "out3-no-utility", "out3-balance", "mix"):
        pool = [r for r in rows if r["condition"] == condition]
        cohorts[condition + " 7B-G"] = [r for r in pool if not r["scene"].startswith("7A")]
        cohorts[condition + " 7A reference"] = [r for r in pool if r["scene"].startswith("7A")]
    final = [r for r in rows if r["condition"] == "out3-balance"]
    cohorts["Balance 7B-E"] = [r for r in final if r["scene"][1] in "BCDE"]
    cohorts["Balance 7F-G report-only"] = [r for r in final if r["scene"][1] in "FG"]
    cohorts["Balance clean/low gain (7B-G)"] = [
        r for r in final if r["scene"] in CLEAN and not r["scene"].startswith("7A")
    ]
    cohorts["Balance high gain (7B-G)"] = [
        r for r in final if r["scene"] in HIGH and not r["scene"].startswith("7A")
    ]
    for name, pool in cohorts.items():
        for metric, (section, key) in METRICS.items():
            pairs = [
                (r["group"], r["base_result"][section][key], r["master_result"][section][key])
                for r in pool
                if r["base_result"][section][key] is not None
                and r["master_result"][section][key] is not None
            ]
            if not pairs:
                continue
            s = paired_stats(pairs)
            lines.append(
                f"| {name} | {metric} | {s['n']} | {s['base_mean']:.3f} ± {s['base_sd']:.3f} | "
                f"{s['master_mean']:.3f} ± {s['master_sd']:.3f} | {s['delta']:+.3f} "
                f"[{s['low']:+.3f}, {s['high']:+.3f}] | {s['wins']}/{s['losses']} |"
            )
    lines.extend(
        [
            "",
            "### Technique counts",
            "",
            "| Condition | n | PM label count | Base written/TP | Master written/TP | Bend reachable base/master | Vibrato reachable base/master |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, pool in cohorts.items():
        if not pool:
            continue
        a = [r["base_result"] for r in pool]
        b = [r["master_result"] for r in pool]

        def counts(result: list[Record]) -> str:
            return (
                str(sum(r["written_pm"]["m"] for r in result))
                + "/"
                + str(sum(r["written_pm"]["onset_pitch_tp"] for r in result))
            )

        lines.append(
            f"| {name} | {len(pool)} | {4 * len(pool)} | {counts(a)} | {counts(b)} | "
            f"{sum(r['bend_reachable'] for r in a)}/{sum(r['bend_reachable'] for r in b)} | "
            f"{sum(r['vibrato_reachable'] for r in a)}/{sum(r['vibrato_reachable'] for r in b)} |"
        )
    lines.extend(
        [
            "",
            "### Technique anchor reachability (not actual marks)",
            "",
            "Counts of matching pitch+onset, at 50 and 100 ms, raw and actual TAB.",
            "| Condition | Kind | n | Base raw 50/100 | Master raw 50/100 | Base TAB 50/100 | Master TAB 50/100 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, pool in cohorts.items():
        if not pool:
            continue
        for kind in ("bend", "vibrato", "palm_mute"):
            reach_counts: list[str] = []
            for clock in ("raw", "written"):
                for version in ("base", "master"):
                    reach_counts.append(
                        "/".join(
                            str(
                                sum(
                                    r[version + "_result"]["reachability"][kind][clock][tol]
                                    for r in pool
                                )
                            )
                            for tol in ("0.05", "0.1")
                        )
                    )
            lines.append(
                f"| {name} | {kind} | {len(pool) * (4 if kind == 'palm_mute' else 1)} | "
                + " | ".join(reach_counts)
                + " |"
            )
    lines.extend(
        [
            "",
            "### Audio-supported abrupt mute/cut offset sensitivity",
            "",
            "Subset labels require a >=12 dB drop between adjacent 20-ms RMS windows near the authored gate; the release label is a measured envelope transition, not every physical offset.",
            "Counts are correct onset+pitch+offset / correct onset+pitch / available cut labels. Offset tolerance uses measured duration.",
            "| Condition | Base | Master |",
            "|---|---:|---:|",
        ]
    )
    for name, pool in cohorts.items():
        if not pool:
            continue

        def cut_total(version: str, cohort: list[Record]) -> str:
            return "/".join(
                str(sum(r[version + "_cut"][k] for r in cohort))
                for k in ("correct", "matched", "n")
            )

        lines.append(f"| {name} | {cut_total('base', pool)} | {cut_total('master', pool)} |")
    mix = [r for r in rows if r["condition"] == "mix" and not r["scene"].startswith("7A")]
    if mix:
        lines.extend(["", "### Matched reamp → separated condition (7B–7G only)", ""])
        final_by = {r["scene"]: r for r in final}
        aligned = [r for r in mix if r["scene"] in final_by]
        for version in ("base", "master"):
            vals = [
                (
                    r["group"],
                    final_by[r["scene"]][version + "_result"]["raw_corrected"]["onset_pitch_f1"],
                    r[version + "_result"]["raw_corrected"]["onset_pitch_f1"],
                )
                for r in aligned
            ]
            if vals:
                s = paired_stats(vals)
                lines.append(
                    f"- {version}: {s['base_mean']:.3f} to {s['master_mean']:.3f}, delta {s['delta']:+.3f}, n={s['n']}."
                )
        for key in ("sdr_db", "si_sdr_db"):
            v = [r[key] for r in mix]
            lines.append(f"- {key}: {np.mean(v):.2f} ± {np.std(v):.2f} dB (n={len(v)}).")
        lines.append(
            f"- Master verified SW decoder routed on {sum(r['master_result']['mixed_policy'] for r in mix)}/{len(mix)} paired rows."
        )
    (root / "NOTE-RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
