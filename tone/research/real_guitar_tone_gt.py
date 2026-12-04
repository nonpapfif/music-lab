"""Offline paired tone matcher evaluation on documented Bank 7 Out 3 captures."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from guitar_tone_features import distance, profile
from guitar_tone_match import AMPS, read
from quad_cortex.qc_catalog import CHAINS
from research.guitar_tone_evaluate import EVAL_WEIGHTS
from research.guitar_tone_evaluate import paired as cluster_paired
from research.guitar_tone_metrics import logmel

Record = dict[str, Any]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def truths() -> dict[str, Record]:
    """Hand-transcribed scene switches from the final board table; no hardware readback."""
    rows: dict[str, Record] = {}

    def add(
        scene: str,
        amp: str | list[str],
        cab: str | list[str],
        switches: str,
        mic: str | list[str] | None = None,
        delay: tuple[float, float, float] | None = None,
        bass_treble: tuple[float, float] | None = None,
        gain: float | None = None,
    ) -> None:
        rows[scene] = dict(
            amps=[amp] if isinstance(amp, str) else amp,
            cabs=[cab] if isinstance(cab, str) else cab,
            switches={k: k[0] in switches for k in ("comp", "drive", "mod", "reverb")},
            mic=mic,
            delay=delay,
            bass_treble=bass_treble,
            gain=gain,
        )
        rows[scene]["switches"]["delay"] = delay is not None
        rows[scene]["switches"]["drive"] = "x" in switches

    for scene in "EFGHA":
        add(
            "7B-" + scene,
            "US TWN Normal",
            "212 US TWN C12Q 00s",
            "cxr",
            ["Dynamic 57", "Ribbon 160"],
            (484, 45.1, 28.4) if scene in "HA" else None,
            (5.0, 5.0),
        )
    for scene in "EFGH":
        add(
            "7C-" + scene,
            "CA Duo Ch3 Vintage" if scene == "G" else "Brit 2203",
            "212 Zila Fatboy V30 '02",
            ("x" if scene in "EH" else "") + ("r" if scene == "H" else ""),
            "Dynamic 57",
            bass_treble=(4.4, 5.2 if scene == "G" else 4.8),
            gain=4.0 if scene == "G" else 4.6,
        )
    for scene in "EFGAD":
        add(
            "7D-" + scene,
            ["Headroom Hero", "UK C15 TopBoost"] if scene == "G" else "Headroom Hero",
            ["Headroom Hero Cab", "110 US PRN Gold G10"] if scene == "G" else "Headroom Hero Cab",
            "cr" + ("x" if scene in "FGD" else ""),
            bass_treble=(4.6, 5.4) if scene != "G" else None,
        )
    for scene in "EFGHA":
        add(
            "7E-" + scene,
            "Bogna Vishnu 20th Clean" if scene == "A" else "Brit 900 Lead",
            "412 Brit 60A G75 80s",
            "r" + ("x" if scene in "FGH" else ""),
            ["Dynamic 57", "Ribbon 160"],
            (402, 22, 16) if scene in "HA" else None,
            (5.4, 4.8) if scene == "A" else (5.8, 5.0),
            3.2 if scene == "A" else 4.4,
        )
    for scene in "EFGH":
        add(
            "7F-" + scene,
            "Rols Jazz CH120",
            "212 Rols Jazz ’87",
            "cr" + ("m" if scene in "EF" else "") + ("x" if scene == "H" else ""),
            "Condenser 414",
            (268, 22, 16) if scene in "FH" else None,
            (4.6, 5.6),
        )
    for scene in "EFGHA":
        add(
            "7G-" + scene,
            "UK C30 TopBoost",
            "212 UK C30 GB ’69",
            "xr" + ("m" if scene == "A" else ""),
            "Ribbon 160",
            (240, 24, 16) if scene in "GHA" else None,
            (5.6, 4.4),
            2.6,
        )
    return rows


def score_settings(s: Record, version: int, truth: Record) -> Record:
    amp = s["amp"] if version == 1 else s["family"].removeprefix("nolly:")
    cab = s["cab"] if version == 1 else s["cab"].removeprefix("nolly:")
    proxy_amp = CHAINS[AMPS.index(amp)][0] if amp in AMPS else None
    proxy_cab = CHAINS[AMPS.index(cab)][1] if cab in AMPS else None
    switches = {
        k: bool(s[f])
        for k, f in (
            ("comp", "comp"),
            ("drive", "drive"),
            ("mod", "chorus_mix"),
            ("delay", "delay_mix"),
            ("reverb", "reverb_mix"),
        )
    }
    # For a dual active path, a single-model proxy cannot recover the entire chain.
    result = dict(
        switches=switches,
        switch_correct={k: v == truth["switches"][k] for k, v in switches.items()},
        amp_proxy=proxy_amp,
        cab_proxy=proxy_cab,
        amp_exact=truth["amps"] == [proxy_amp],
        cab_exact=truth["cabs"] == [proxy_cab],
    )
    if truth["mic"] is not None:
        result["mic_exact"] = truth["mic"] == s["mic"]
    if result["amp_exact"] and truth["bass_treble"] is not None:
        result["bass_treble_nominal_mae"] = (
            sum(
                abs(s[k] / 10 - v)
                for k, v in zip(("bass", "treble"), truth["bass_treble"], strict=True)
            )
            / 2
        )
    if result["amp_exact"] and truth["gain"] is not None:
        result["gain_nominal_error"] = abs(s["gain"] / 10 - truth["gain"])
    if truth["delay"] and switches["delay"]:
        result["delay_nominal_errors"] = {
            k: abs(s[k] - v)
            for k, v in zip(
                ("delay_ms", "delay_feedback", "delay_mix"), truth["delay"], strict=True
            )
        }
    return result


def measure(folder: Path, version: int, truth: Record | None) -> Record:
    run = json.loads((folder / "match.json").read_text())
    a = read(folder / "reference.wav", 0, 4)
    b = read(folder / "matched.wav", 0, 4)
    result = dict(
        profile_distance=distance(profile(a), profile(b), EVAL_WEIGHTS),
        logmel_db=float(np.mean(np.abs(logmel(a) - logmel(b)))),
        settings=run["matched"],
        source_sha256=run["source_sha256"],
        di_sha256=run["di_sha256"],
    )
    if truth is not None:
        result["parameter_score"] = score_settings(run["matched"], version, truth)
    return result


def supplemental_dials(scene: str) -> Record:
    """Additional documented dials only when the target has a single comparable block."""
    slot, mark = scene.split("-")
    room: tuple[float | None, float] | None = None
    if slot == "7B" and mark != "A":
        room = (None, 26.4)
    elif slot == "7C" and mark == "H":
        room = (0.8, 8.0)
    elif slot == "7D":
        room = (0.75, 8.0)
    elif slot == "7E" and mark not in "HA":
        room = (0.7, 9.0)
    elif slot == "7F":
        room = (1.8, 15.0)
    elif slot == "7G":
        room = (None, 18.0)
    position = 3.0 if slot == "7G" else 4.0 if slot in ("7C", "7F") else None
    return dict(
        reverb=room, cab_position=position, cab_distance=0.0 if position is not None else None
    )


def score_dials(scene: str, settings: Record, p: Record) -> Record:
    truth = supplemental_dials(scene)
    out: Record = {}
    if truth["reverb"] is not None and settings["reverb_mix"]:
        decay, mix = truth["reverb"]
        out["reverb_mix_abs_pp"] = abs(settings["reverb_mix"] - mix)
        if decay is not None:
            out["reverb_decay_abs_s"] = abs(settings["reverb_decay"] - decay)
    if p["cab_exact"] and truth["cab_position"] is not None:
        out["cab_position_nominal"] = abs(settings["position"] * 10 - truth["cab_position"])
        out["cab_distance_nominal"] = abs(settings["distance"] * 10 - truth["cab_distance"])
    for k in ("bass_treble_nominal_mae", "gain_nominal_error"):
        if k in p:
            out[k] = p[k]
    out.update(p.get("delay_nominal_errors", {}))
    return out


def summary(root: Path) -> None:
    import csv

    frozen = json.loads((root / "tone-truth.json").read_text())
    prior = frozen["rows"]
    rows = []
    for r in prior:
        scene = r["scene"]
        values: Record = {"scene": scene, "labelled": r["truth"] is not None}
        for v in (1, 2):
            folder = root / f"tone-v{v}" / scene
            if not (folder / "result.json").exists():
                continue
            saved = json.loads((folder / "result.json").read_text())
            receipt = json.loads((folder / "match.json").read_text())
            if (
                receipt["source_sha256"] != r["reference_sha256"]
                or receipt["di_sha256"] != frozen["probe_sha256"]
                or receipt["start_s"] != frozen["start"]
            ):
                raise ValueError("Result does not match the frozen tone inputs")
            a = read(folder / "reference.wav", 0, 4)
            initial = read(folder / "initial.wav", 0, 4)
            default = read(folder / "default.wav", 0, 4)
            saved["initial_profile"] = distance(profile(a), profile(initial), EVAL_WEIGHTS)
            saved["default_profile"] = distance(profile(a), profile(default), EVAL_WEIGHTS)
            if r["truth"] is not None:
                p = saved["parameter_score"]
                saved["dials"] = score_dials(scene, saved["settings"], p)
            values[f"v{v}"] = saved
        rows.append(values)
    (root / "tone-comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
    columns = ["scene", "labelled"] + [
        f"v{v}_{k}"
        for v in (1, 2)
        for k in (
            "profile_distance",
            "logmel_db",
            "initial_profile",
            "default_profile",
            "switch_accuracy",
            "amp_exact",
            "cab_exact",
            "mic_exact",
        )
    ]
    with (root / "tone-items.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            row = {"scene": r["scene"], "labelled": r["labelled"]}
            for version in ("v1", "v2"):
                if version not in r:
                    continue
                a = r[version]
                for k in ("profile_distance", "logmel_db", "initial_profile", "default_profile"):
                    row[version + "_" + k] = a[k]
                if (p := a.get("parameter_score")) is not None:
                    row[version + "_switch_accuracy"] = np.mean(list(p["switch_correct"].values()))
                    for k in ("amp_exact", "cab_exact", "mic_exact"):
                        row[version + "_" + k] = p.get(k)
            w.writerow(row)
    paired = [r for r in rows if "v1" in r and "v2" in r]
    labelled = [r for r in paired if r["labelled"]]
    lines = [
        "## Tone matcher comparison on the new 8–12 s window",
        "",
        f"Paired captures: {len(paired)}/{len(rows)}, "
        f"including {len(labelled)}/28 documented non-7A designs.",
        f"v1 completed: {sum('v1' in r for r in rows)}; "
        f"v2 completed: {sum('v2' in r for r in rows)}.",
        "The two matchers are opt-ins introduced after cb6621b; neither exists at the base commit.",
        "The comparison here is PR 55 vs PR 68, not a fabricated base score.",
        "",
        "Slot-cluster paired intervals: 5,000 bootstrap draws; descriptive only.",
        "| Scope | Metric | n | v1 mean ± SD | v2 mean ± SD | v2-v1 [95% interval] | v2 wins |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, pool in (
        ("All paired", paired),
        ("Documented 7B-G", labelled),
        ("7A reference only", [r for r in paired if not r["labelled"]]),
    ):
        for metric in ("profile_distance", "logmel_db", "initial_profile", "default_profile"):
            if not pool:
                continue
            a = np.array([r["v1"][metric] for r in pool])
            b = np.array([r["v2"][metric] for r in pool])
            lo, hi = cluster_paired((b - a).tolist(), [r["scene"][:2] for r in pool])["ci95"]
            lines.append(
                f"| {name} | {metric} | {len(a)} | {a.mean():.3f} ± {a.std():.3f} | "
                f"{b.mean():.3f} ± {b.std():.3f} | {(b - a).mean():+.3f} "
                f"[{lo:+.3f}, {hi:+.3f}] | {sum(b < a)} |"
            )
    lines.extend(
        [
            "",
            "### Design recovery (not verified hardware dial parity)",
            "",
            "| Metric | Common n | v1 correct | v2 correct |",
            "|---|---:|---:|---:|",
        ]
    )
    if labelled:
        for key in ("comp", "drive", "mod", "delay", "reverb"):
            n = len(labelled)
            a = sum(r["v1"]["parameter_score"]["switch_correct"][key] for r in labelled)
            b = sum(r["v2"]["parameter_score"]["switch_correct"][key] for r in labelled)
            lines.append(f"| {key} present/absent | {n} | {a} | {b} |")
        for key in ("amp_exact", "cab_exact", "mic_exact"):
            pool = [
                r
                for r in labelled
                if key in r["v1"]["parameter_score"] and key in r["v2"]["parameter_score"]
            ]
            if key == "mic_exact":
                single = {
                    r["scene"] for r in prior if r["truth"] and isinstance(r["truth"]["mic"], str)
                }
                pool = [r for r in pool if r["scene"] in single]
            label = "single mic proxy exact" if key == "mic_exact" else key + " (native proxy)"
            lines.append(
                f"| {label} | {len(pool)} | "
                f"{sum(r['v1']['parameter_score'][key] for r in pool)} | "
                f"{sum(r['v2']['parameter_score'][key] for r in pool)} |"
            )
        lines.extend(
            [
                "",
                "Conditional nominal dial errors, both predictions eligible "
                "(never treat missing as zero):",
                "",
                "| Dial | Common n | v1 MAE | v2 MAE |",
                "|---|---:|---:|---:|",
            ]
        )
        keys = sorted({k for r in labelled for v in ("v1", "v2") for k in r[v]["dials"]})
        for key in keys:
            pool = [r for r in labelled if all(key in r[v]["dials"] for v in ("v1", "v2"))]
            if pool:
                lines.append(
                    f"| {key} | {len(pool)} | "
                    f"{np.mean([r['v1']['dials'][key] for r in pool]):.3f} | "
                    f"{np.mean([r['v2']['dials'][key] for r in pool]):.3f} |"
                )
            else:
                lines.append(f"| {key} | 0 | n/a | n/a |")
    (root / "TONE-RESULTS.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--version", type=int, choices=(1, 2))
    p.add_argument("--item")
    a = p.parse_args()
    if a.summary:
        summary(a.root)
        return
    exp = a.root.parent
    labels = a.root / "tone-truth.json"
    data = json.loads((a.root / "di-tab-v1.json").read_text())
    if a.freeze:
        if labels.exists():
            raise FileExistsError("Choose a new frozen label path")
        probe = next(r for r in data["items"] if r["id"] == "P3")
        p1 = next(r for r in data["items"] if r["id"] == "P1")
        truth = truths()
        rows = [
            dict(
                scene=r["scene"],
                reference=r["source"],
                reference_sha256=r["source_sha256"],
                truth=truth.get(r["scene"]),
            )
            for r in data["items"]
            if r["condition"] == "out3-balance"
        ]
        labels.write_text(
            json.dumps(
                dict(
                    rows=rows,
                    probe=probe["source"],
                    probe_sha256=probe["source_sha256"],
                    p1_sha256=p1["source_sha256"],
                    start=8.0,
                    duration=4.0,
                    doc_sha256=data["preset_sha256"],
                ),
                indent=2,
            )
            + "\n"
        )
        return
    if not a.version:
        p.error("--version is required for evaluation")
    frozen = json.loads(labels.read_text())
    if digest(Path(frozen["probe"])) != frozen["probe_sha256"]:
        raise ValueError("Probe changed")
    model = exp / "guitar-fx/round2/models/selected-model.json"
    cab = exp / "guitar-tone-match-2/cabs-refined-3.npz"
    priority = {
        n: i for i, n in enumerate(("7B-E", "7C-G", "7D-G", "7E-G", "7F-E", "7G-G", "7A-E"))
    }
    for row in sorted(frozen["rows"], key=lambda r: (priority.get(r["scene"], 100), r["scene"])):
        scene = row["scene"]
        if a.item and scene != a.item:
            continue
        dest = a.root / f"tone-v{a.version}" / scene
        if (dest / "result.json").exists():
            continue
        if digest(Path(row["reference"])) != row["reference_sha256"]:
            raise ValueError("Reference changed")
        if not (dest / "match.json").exists():
            cmd = [
                sys.executable,
                "-m",
                "guitar_tone_match" + ("2" if a.version == 2 else ""),
                row["reference"],
                str(dest),
                "--di",
                frozen["probe"],
                "--reference-di-sha256",
                frozen["p1_sha256"],
                "--model",
                str(model),
                "--start",
                str(frozen["start"]),
                "--di-start",
                str(frozen["start"]),
                "--duration",
                str(frozen["duration"]),
            ]
            if a.version == 2:
                cmd += [
                    "--cab-irs",
                    str(cab),
                    "--qc-sheet",
                    str(exp / "qc-device-sheet"),
                    "--ridge",
                    "strong",
                    "--starts",
                    "3",
                    "--budget",
                    "200",
                ]
            else:
                cmd += ["--budget", "36"]
            with (a.root / "logs" / f"tone-v{a.version}-{scene}.log").open("w") as f:
                f.write(json.dumps(cmd) + "\n")
                f.flush()
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
        result = measure(dest, a.version, row["truth"])
        (dest / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(scene, result, flush=True)


if __name__ == "__main__":
    main()
