"""Frozen-split vocal harmony evaluation with one-to-one note and grouped metrics."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import subprocess
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from acoustic.file_identity import file_sha256
from acoustic.media import decode
from acoustic.note_model import MODEL, BasicPitch
from research.vocal_harmony_decode import (
    Evidence,
    Note,
    degree,
    frame_f1,
    interval,
    mantra_candidate,
    primary_lead,
    section_spans,
    stream_notes,
)

SETTINGS: dict[str, dict[str, Any]] = {
    "B0": {"kind": "B0"},
    "A1-default": {"kind": "A1"},
    "A1-low": {"kind": "A1", "frame": 0.18, "onset": 0.52, "minimum": 6},
    "A1-high": {"kind": "A1", "frame": 0.43, "onset": 0.52, "minimum": 7},
    "A1-fast": {"kind": "A1", "frame": 0.24, "onset": 0.58, "minimum": 4},
    "A2-low": {"kind": "A2", "dsp_threshold": 0.20, "minimum": 8},
    "A2-high": {"kind": "A2", "dsp_threshold": 0.36, "minimum": 8},
    "A2-long": {"kind": "A2", "dsp_threshold": 0.26, "minimum": 12},
    "A3-low": {"kind": "A3", "frame": 0.18, "minimum": 6, "dsp_threshold": 0.20, "verify": 0.35},
    "A3-high": {"kind": "A3", "frame": 0.24, "minimum": 6, "dsp_threshold": 0.36, "verify": 0.35},
}
GATES = {
    "G1": "CSD stems onset float-pitch F1 paired lower 95% > 0",
    "G2": "CSD and Mantra stems interval accuracy paired lower 95% > 0",
    "G3": "Mantra exact preset paired lower 95% > 0; single-voice change >= -0.03",
    "G4": "separated primary metrics paired upper 95% >= 0",
    "G5": "existing reports, preset fields and default stem decisions unchanged",
}


def notes(data: list[list[float]]) -> list[Note]:
    return [Note(*n[:3]) for n in data]


def f1(m: int, ref: int, est: int) -> float:
    return 2 * m / (ref + est) if ref + est else 1.0


def match(
    truth: list[Note],
    prediction: list[Note],
    offset: bool = False,
    integer: bool = False,
) -> list[tuple[int, int]]:
    if not truth or not prediction:
        return []
    mir = importlib.import_module("mir_eval.transcription")

    def arrays(ns: list[Note]) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.array([(n.start, n.end) for n in ns]),
            440 * 2 ** ((np.array([round(n.pitch) if integer else n.pitch for n in ns]) - 69) / 12),
        )

    a, b = arrays(truth)
    c, d = arrays(prediction)
    return list(
        mir.match_notes(
            a,
            b,
            c,
            d,
            onset_tolerance=0.05,
            pitch_tolerance=50.0,
            offset_ratio=0.2 if offset else None,
        )
    )


def f0_frame_f1(path: Path, prediction: list[Note], latency: float = 0.0) -> float:
    """Compare actual annotated F0s against active estimated pitches at 10 ms."""
    with np.load(path) as z:
        times, hz = z["time"], z["hz"][1:]
    active: list[list[float]] = [[] for _ in times]
    for n in prediction:
        lo, hi = np.searchsorted(times, [n.start - latency, n.end - latency])
        for p in active[lo:hi]:
            p.append(n.pitch)
    count = ref = est = 0
    for column, pitches in zip(hz.T, active, strict=True):
        desired = 69 + 12 * np.log2(column[column > 0] / 440)
        ref += len(desired)
        est += len(pitches)
        if len(desired) and pitches:
            dist = abs(desired[:, None] - np.array(pitches)[None, :])
            i, j = linear_sum_assignment(dist + 1000 * (dist > 0.5))
            count += int((dist[i, j] <= 0.5).sum())
    return f1(count, ref, est)


def score(
    record: dict[str, Any],
    lead: list[Note],
    backing: list[Note],
    latency: float = 0.0,
) -> dict[str, Any]:
    true_lead = notes(record["lead_notes"])
    voices = [notes(v) for v in record["voices"]]
    target = [n for v in voices for n in v]
    length = float(record["length"])
    prediction = [
        Note(max(0.0, n.start - latency), max(0.001, n.end - latency), n.pitch, n.score)
        for n in backing
        if n.end - latency > max(0.0, n.start - latency)
    ]
    pairs = match(target, prediction)
    matched = dict(pairs)
    eligible = [i for i, n in enumerate(target) if interval(n, true_lead) is not None]
    fallback = {
        sum(len(v) for v in voices[: int(j)]) + int(i)
        for j, i in record.get("fallback_indices", [])
    }
    hit = folded = scale = confirmed = 0
    for i in eligible:
        if i not in matched:
            continue
        n = prediction[matched[i]]
        r, p = interval(target[i], true_lead), interval(n, lead)
        hit += int(r == p)
        confirmed += int(r == p and i not in fallback)
        folded += int(r is not None and p is not None and (r - p) % 12 == 0)
        scale += int(degree(target[i].pitch, record["key"]) == degree(n.pitch, record["key"]))
    streams = stream_notes(prediction, lead)
    matrix = np.array([[len(match(v, s)) for s in streams] for v in voices])
    labelled = 0
    if matrix.size:
        i, j = linear_sum_assignment(-matrix)
        labelled = int(matrix[i, j].sum())
    recall = []
    index = 0
    for v in voices:
        recall.append(sum(i in matched for i in range(index, index + len(v))) / max(1, len(v)))
        index += len(v)
    a, b = section_spans(target), section_spans(prediction)

    def activity(ns: list[Note]) -> np.ndarray:
        x = np.zeros(round(length / 0.01) + 1, bool)
        for n in ns:
            x[round(n.start / 0.01) : round(n.end / 0.01)] = True
        return x

    ax, bx = activity(target), activity(prediction)
    errors = []
    for side in (0, 1):
        if a and b:
            distance = abs(np.array(a)[:, side, None] - np.array(b)[None, :, side])
            # Maximize matches before minimizing distance.
            i, j = linear_sum_assignment(distance + 1000 * (distance > 0.5))
            errors.extend(distance[i, j][distance[i, j] <= 0.5].tolist())
    matching_eligible = sum(i in matched for i in eligible)
    return {
        "ref": len(target),
        "est": len(prediction),
        "matches": len(pairs),
        "note_f1": f1(len(pairs), len(target), len(prediction)),
        "integer_f1": f1(
            len(match(target, prediction, integer=True)), len(target), len(prediction)
        ),
        "offset_f1": f1(len(match(target, prediction, offset=True)), len(target), len(prediction)),
        "voice_f1": f1(labelled, len(target), len(prediction)),
        "voice_recall": recall,
        "voice_recall_mean": float(np.mean(recall)) if recall else 0.0,
        "interval": hit / max(1, len(eligible)),
        "interval_confirmed": confirmed / max(1, sum(i not in fallback for i in eligible)),
        "interval_matched": hit / max(1, matching_eligible),
        "interval_folded": folded / max(1, len(eligible)),
        "degree": scale / max(1, len(eligible)),
        "degree_matched": scale / max(1, matching_eligible),
        "activity_f1": f1(int((ax & bx).sum()), int(ax.sum()), int(bx.sum())),
        "boundary_f1": f1(len(errors), 2 * len(a), 2 * len(b)),
        "boundary_error": float(np.median(errors)) if errors else None,
        "frame_f1": frame_f1(target, prediction, length),
    }


def read_records(paths: list[Path]) -> list[dict[str, Any]]:
    records = []
    for path in paths:
        for p in json.loads(path.read_text()):
            truth = Path(p)
            records.append({**json.loads(truth.read_text()), "truth_path": str(truth)})
    ids = [r["id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate item IDs")
    return records


def identity(record: dict[str, Any]) -> dict[str, Any]:
    path = Path(record["truth_path"])
    files = {str(path): file_sha256(path)}
    for p in record["paths"].values():
        files[p] = file_sha256(Path(p))
    for p in record.get("extra_files", []):
        files[p] = file_sha256(Path(p))
    f0 = path.parent / "f0.npz"
    if f0.exists():
        files[str(f0)] = file_sha256(f0)
    return {"id": record["id"], "split": record["split"], "files": files, "group": record["group"]}


def freeze(
    path: Path,
    records: list[dict[str, Any]],
    selected: dict[str, Any],
    latency: float,
    conditions: list[str],
    fit: float = 0.45,
    artifacts: list[Path] | None = None,
) -> None:
    holdout = {r["split"] for r in records} == {"holdout2"}
    if not holdout and (
        not any(r["split"] == "test" for r in records)
        or not any(r["split"] == "tune" for r in records)
    ):
        raise ValueError("Freeze requires both splits")
    payload = {
        "items": [identity(r) for r in records],
        "selected": selected,
        "latency": latency,
        "mantra_fit": fit,
        "artifacts": {str(p): file_sha256(p) for p in (artifacts or [])},
        "conditions": conditions,
        "gates": GATES,
        "grid": SETTINGS,
        "model_sha256": file_sha256(MODEL),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "timestamp": datetime.now(UTC).isoformat(),
    }
    with path.open("x") as f:
        json.dump(payload, f, indent=2)


def guard(
    records: list[dict[str, Any]],
    split: str,
    frozen: Path,
    condition: str,
) -> dict[str, Any]:
    declared = "tune" if split == "replay-tune" else split
    if any(r["split"] != declared for r in records):
        raise ValueError("Item outside requested split")
    for r in records:
        dataset = r.get("dataset")
        if dataset in ("csd", "dcs", "esmuc") and declared != (
            "test" if dataset == "csd" else "tune"
        ):
            raise ValueError("Choir dataset outside declared split")
        if dataset == "mantra":
            from research.vocal_harmony_mantra_truth import HOLDOUT2, TEST, TUNE

            track = int(r["group"].split("-")[-1])
            if track not in {"test": TEST, "holdout2": HOLDOUT2}.get(declared, TUNE):
                raise ValueError("Mantra singer outside declared split")
    if split == "tune":
        if frozen.exists():
            raise ValueError("Tuning is closed after freeze")
        return {}
    if not frozen.is_file():
        raise ValueError("Test requires frozen.json")
    fixed = json.loads(frozen.read_text())
    if fixed["gates"] != GATES:
        raise ValueError("Acceptance gates changed after freeze")
    if condition not in fixed["conditions"]:
        raise ValueError("Condition not frozen")
    if fixed["model_sha256"] != file_sha256(MODEL):
        raise ValueError("Model changed")
    for p, digest in fixed.get("artifacts", {}).items():
        if file_sha256(Path(p)) != digest:
            raise ValueError(f"Frozen experiment artifact changed: {p}")
    allowed = {r["id"]: r for r in fixed["items"] if r["split"] == declared}
    for r in records:
        if r["id"] not in allowed or allowed[r["id"]] != identity(r):
            raise ValueError(f"Test identity mismatch: {r['id']}")
    return fixed


def evaluate(
    records: list[dict[str, Any]],
    split: str,
    frozen: Path,
    path: Path,
    condition: str = "stems",
    limit: int | None = None,
    latency: float = 0.0,
) -> None:
    fixed = guard(records, split, frozen, condition)
    selected = fixed.get("selected", SETTINGS)
    if split != "tune":
        latency = fixed["latency"]
    if limit is not None:
        if split != "tune":
            raise ValueError("Test subset must be frozen")
        records = records[:limit]
    model = BasicPitch()
    freeze_hash = file_sha256(frozen) if split != "tune" else None
    with path.open("x") as out:
        for r in records:
            p = r["paths"]
            if condition == "vocals":
                x = y = decode(Path(p["mix"]))
            elif condition == "separated":
                if "sep_lead" not in p:
                    continue
                x, y = decode(Path(p["sep_lead"])), decode(Path(p["sep_backing"]))
            else:
                x, y = decode(Path(p["lead"])), decode(Path(p["backing"]))
            evidence = Evidence(model, x, y, mixed=condition == "vocals")
            for label, settings in selected.items():
                lead, back = evidence.decode(**settings)
                metrics = score(r, lead, back, latency if r["dataset"] == "mantra" else 0.0)
                f0_path = Path(r["truth_path"]).parent / "f0.npz"
                if not f0_path.is_file():
                    f0_path = next(
                        (Path(p) for p in r.get("extra_files", []) if Path(p).name == "f0.npz"),
                        f0_path,
                    )
                if f0_path.is_file():
                    metrics["f0_frame_f1"] = f0_frame_f1(
                        f0_path, back, latency if r["dataset"] == "mantra" else 0.0
                    )
                row = {
                    "id": r["id"],
                    "split": r["split"],
                    "frozen_sha256": freeze_hash,
                    "group": r["group"],
                    "dataset": r["dataset"],
                    "condition": condition,
                    "method": label,
                    "voice_count": len(r["voices"]),
                    "metrics": metrics,
                    "lead": [asdict(n) for n in lead],
                    "backing": [asdict(n) for n in back],
                }
                if r["dataset"] == "mantra":
                    aligned = [
                        Note(max(0.0, n.start - latency), n.end - latency, n.pitch, n.score)
                        for n in back
                        if n.end > latency
                    ]
                    row["candidate"] = {
                        str(f): mantra_candidate(lead, aligned, r["key"], f)
                        for f in (
                            (0.25, 0.35, 0.45, 0.55, 0.65)
                            if split == "tune"
                            else (fixed["mantra_fit"],)
                        )
                    }
                    row["scale"] = r["scale"]
                    row["unison_double"] = r["unison_double"]
                    row["shifts"] = r["shifts"]
                print(json.dumps(row), file=out, flush=True)
            print(r["id"], flush=True)


def paired(base: list[float], candidate: list[float], groups: list[str]) -> dict[str, Any]:
    a, b = np.array(base), np.array(candidate)
    unique = sorted(set(groups))
    members = [np.flatnonzero(np.array(groups) == g) for g in unique]
    rng = np.random.default_rng(20261204)
    dif = b - a
    counts = np.array([len(i) for i in members])
    sums = np.array([dif[i].sum() for i in members])
    multiplicity = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=2000)
    boot = (multiplicity @ sums) / (multiplicity @ counts)
    return {
        "n": len(a),
        "groups": len(unique),
        "base": float(a.mean()),
        "base_sd": float(a.std()),
        "candidate": float(b.mean()),
        "candidate_sd": float(b.std()),
        "delta": float(dif.mean()),
        "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
    }


def refresh_tune(
    source: Path,
    output: Path,
    records: list[dict[str, Any]],
    latency: float,
    frozen: Path,
) -> None:
    """Rescore tune-only saved predictions after adjusting the candidate projection."""
    guard(records, "tune", frozen, "stems")
    by_id = {r["id"]: r for r in records}
    saved = [json.loads(line) for line in source.read_text().splitlines()]
    base = {r["id"]: [Note(**v) for v in r["lead"]] for r in saved if r["method"] == "B0"}
    with output.open("x") as f:
        for row in saved:
            r = by_id[row["id"]]
            lead = [Note(**v) for v in row["lead"]]
            back = [Note(**v) for v in row["backing"]]
            f0_path = Path(r["truth_path"]).parent / "f0.npz"
            lag = latency if r["dataset"] == "mantra" else 0.0
            row["metrics"]["f0_frame_f1"] = f0_frame_f1(f0_path, back, lag)
            if row["method"] in ("A1-default", "A1-fast", "A3-low", "A3-high"):
                variants = [
                    (row["method"] + "-" + rule, primary_lead(base[r["id"]], lead, rule))
                    for rule in ("bp", "hybrid")
                ]
            else:
                variants = []
            for method, lead_notes in [(row["method"], lead), *variants]:
                entry = {**row, "method": method, "lead": [asdict(n) for n in lead_notes]}
                entry["split"] = "tune"
                entry["metrics"] = score(r, lead_notes, back, lag)
                entry["metrics"]["f0_frame_f1"] = row["metrics"]["f0_frame_f1"]
                if r["dataset"] == "mantra":
                    aligned = [
                        Note(max(0.0, n.start - lag), n.end - lag, n.pitch, n.score)
                        for n in back
                        if n.end > lag
                    ]
                    entry["candidate"] = {
                        str(t): mantra_candidate(lead_notes, aligned, r["key"], t)
                        for t in (0.25, 0.35, 0.45, 0.55, 0.65)
                    }
                print(json.dumps(entry), file=f)


def refresh_frames(
    source: Path,
    output: Path,
    records: list[dict[str, Any]],
    latency: float,
    frozen: Path,
) -> None:
    """Re-evaluate saved tune predictions using the corrected annotation clock."""
    guard(records, "tune", frozen, "stems")
    by_id = {r["id"]: r for r in records}
    cached: dict[tuple[str, tuple[Note, ...]], float] = {}
    with output.open("x") as f:
        for line in source.read_text().splitlines():
            row = json.loads(line)
            r = by_id[row["id"]]
            frame = Path(r["truth_path"]).parent / "f0.npz"
            back = [Note(**v) for v in row["backing"]]
            key = (r["id"], tuple(back))
            if key not in cached:
                cached[key] = f0_frame_f1(frame, back, latency if r["dataset"] == "mantra" else 0.0)
            # Recompute the note metrics as well so the final tune report uses
            # the frozen duration-weighted concurrent lead rule.
            row["metrics"] = score(
                r,
                [Note(**v) for v in row["lead"]],
                back,
                latency if r["dataset"] == "mantra" else 0.0,
            )
            row["metrics"]["f0_frame_f1"] = cached[key]
            print(json.dumps(row), file=f)


def summary(paths: list[Path], output: Path) -> None:
    rows = [json.loads(line) for p in paths for line in p.read_text().splitlines()]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[r["dataset"], r["condition"]].append(r)
        grouped[f"{r['dataset']}:voices-{r['voice_count']}", r["condition"]].append(r)
        if r["dataset"] == "csd" and "-LI-" not in r["id"]:
            grouped["csd-no-LI", r["condition"]].append(r)
        if r["dataset"] == "mantra":
            grouped[f"mantra:scale-{r['scale']}", r["condition"]].append(r)
            grouped[f"mantra:double-{r['unison_double']}", r["condition"]].append(r)
            octave = any(abs(s) >= (7 if r["scale"] else 12) for s in r["shifts"])
            grouped[f"mantra:octave-{octave}", r["condition"]].append(r)
    report = {}
    for (dataset, condition), values in grouped.items():
        base = {r["id"]: r for r in values if r["method"] == "B0"}
        methods = sorted({r["method"] for r in values if r["method"] != "B0"})
        for method in methods:
            other = [r for r in values if r["method"] == method]
            if {r["id"] for r in other} != set(base):
                raise ValueError("Unpaired item IDs")
            metrics = [
                "note_f1",
                "integer_f1",
                "offset_f1",
                "interval",
                "interval_confirmed",
                "interval_matched",
                "interval_folded",
                "degree",
                "degree_matched",
                "voice_f1",
                "voice_recall_mean",
                "activity_f1",
                "boundary_f1",
                "frame_f1",
                "f0_frame_f1",
            ]
            report[f"{dataset}:{condition}:{method}"] = {
                key: paired(
                    [base[r["id"]]["metrics"][key] for r in other],
                    [r["metrics"][key] for r in other],
                    [r["group"] for r in other],
                )
                for key in metrics
                if all(key in r["metrics"] for r in values)
            }
            result = report[f"{dataset}:{condition}:{method}"]
            boundary = [
                r
                for r in other
                if r["metrics"]["boundary_error"] is not None
                and base[r["id"]]["metrics"]["boundary_error"] is not None
            ]
            if boundary:
                result["boundary_error_paired"] = paired(
                    [base[r["id"]]["metrics"]["boundary_error"] for r in boundary],
                    [r["metrics"]["boundary_error"] for r in boundary],
                    [r["group"] for r in boundary],
                )
            medians = {}
            for key, subset in (("base", list(base.values())), ("candidate", other)):
                errors = [
                    r["metrics"]["boundary_error"]
                    for r in subset
                    if r["metrics"]["boundary_error"] is not None
                ]
                medians[key] = float(np.median(errors)) if errors else None
            result["boundary_error_medians"] = medians
    with output.open("x") as f:
        json.dump(report, f, indent=2)
    with output.with_suffix(".csv").open("x") as f:
        fields = [
            "id",
            "group",
            "dataset",
            "condition",
            "method",
            "voice_count",
            *sorted({k for r in rows for k in r["metrics"]}),
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({**{k: r[k] for k in fields if k in r}, **r["metrics"]})


def preset_summary(paths: list[Path], output: Path) -> None:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in paths:
        for line in p.read_text().splitlines():
            r = json.loads(line)
            suffix = r["condition"]
            groups[suffix].append(r)
            groups[f"{suffix}:voices-{r['voice_count']}"].append(r)
            groups[f"{suffix}:scale-{r['scale']}"].append(r)
            groups[f"{suffix}:double-{r['unison_double']}"].append(r)
            octave = any(abs(s) >= (7 if r["scale"] else 12) for s in r["shifts"])
            groups[f"{suffix}:octave-{octave}"].append(r)
    results = {}
    for group, rows in groups.items():
        base = {r["id"]: r for r in rows if r["method"] == "B0"}
        for method in sorted({r["method"] for r in rows if r["method"] != "B0"}):
            other = [r for r in rows if r["method"] == method]
            if set(base) != {r["id"] for r in other}:
                raise ValueError("Preset item IDs not paired")
            results[f"{group}:{method}"] = {
                key: paired(
                    [base[r["id"]]["metrics"][key] for r in other],
                    [r["metrics"][key] for r in other],
                    [r["group"] for r in other],
                )
                for key in other[0]["metrics"]
            }
    with output.open("x") as f:
        json.dump(results, f, indent=2)
    with output.with_suffix(".csv").open("x") as f:
        fields = [
            "id",
            "group",
            "condition",
            "method",
            "voice_count",
            "scale",
            "unison_double",
            "shifts",
            *next(iter(groups.values()))[0]["metrics"],
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for p in paths:
            for line in p.read_text().splitlines():
                r = json.loads(line)
                writer.writerow({**{k: r[k] for k in fields if k in r}, **r["metrics"]})


def select_tune(note_scores: Path, preset_scores: Path, output: Path) -> None:
    """Choose one decoder and fit threshold without seeing any held-out scores."""
    ns = json.loads(note_scores.read_text())
    ps = json.loads(preset_scores.read_text())
    rows = []
    for name, result in ps.items():
        if not name.startswith("stems:") or name.count(":") != 1:
            continue
        decoder, fit = name.split(":")[-1].rsplit("-", 1)
        if decoder == "B0":
            continue
        choir_note = np.mean(
            [ns[f"{d}:stems:{decoder}"]["note_f1"]["delta"] for d in ("dcs", "esmuc")]
        )
        choir_interval = np.mean(
            [ns[f"{d}:stems:{decoder}"]["interval"]["delta"] for d in ("dcs", "esmuc")]
        )
        m_interval = ns[f"mantra:stems:{decoder}"]["interval"]["delta"]
        preset = result["preset_exact"]["delta"]
        single = ps[f"stems:voices-1:{decoder}-{fit}"]["preset_exact"]["delta"]
        values = [float(choir_note), float(choir_interval), m_interval, preset, single + 0.03]
        # First satisfy all five tuning directions if possible. Otherwise
        # maximize the worst margin before considering overall gain.
        rows.append(
            {
                "decoder": decoder,
                "fit": float(fit),
                "margins": values,
                "eligible": min(values) >= 0,
                "minimum": min(values),
                "sum": sum(values[:4]),
            }
        )
    ranked = sorted(rows, key=lambda r: (r["eligible"], r["minimum"], r["sum"]), reverse=True)
    winner = ranked[0]
    label = winner["decoder"]
    if label in SETTINGS:
        config = SETTINGS[label]
    else:
        root, rule = label.rsplit("-", 1)
        config = {**SETTINGS[root], "lead_rule": rule}
    receipt = {
        "selected": {"B0": SETTINGS["B0"], label: config},
        "fit": winner["fit"],
        "ranking": ranked,
        "criterion": "maximize minimum of choir note delta, choir interval delta, "
        "Mantra interval delta, exact-preset delta, single voice delta+0.03; "
        "eligible first, sum as tiebreaker",
    }
    with output.open("x") as f:
        json.dump(receipt, f, indent=2)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=(
            "tune",
            "replay-tune",
            "test",
            "holdout2",
            "freeze",
            "summary",
            "refresh-tune",
            "preset-summary",
            "select",
            "refresh-frames",
        ),
    )
    p.add_argument("output", type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--frozen", type=Path)
    p.add_argument("--condition", choices=("stems", "vocals", "separated"), default="stems")
    p.add_argument("--selected", type=Path)
    p.add_argument("--latency", type=float, default=0.0)
    p.add_argument("--fit", type=float, default=0.45)
    p.add_argument("--artifact", type=Path, action="append")
    a = p.parse_args()
    if a.mode == "summary":
        summary(a.inputs, a.output)
    elif a.mode == "preset-summary":
        preset_summary(a.inputs, a.output)
    elif a.mode == "select":
        if len(a.inputs) != 2:
            p.error("Select requires tune note and preset summaries")
        select_tune(a.inputs[0], a.inputs[1], a.output)
    elif a.mode in ("refresh-tune", "refresh-frames"):
        if a.frozen is None or len(a.inputs) < 2:
            p.error("Refresh requires frozen path, saved predictions and tune manifests")
        fn = refresh_tune if a.mode == "refresh-tune" else refresh_frames
        fn(a.inputs[0], a.output, read_records(a.inputs[1:]), a.latency, a.frozen)
    elif a.mode == "freeze":
        if a.selected is None:
            p.error("--selected is required")
        selected = json.loads(a.selected.read_text())
        freeze(
            a.output,
            read_records(a.inputs),
            selected.get("selected", selected),
            a.latency,
            ["stems", "vocals", "separated"],
            selected.get("fit", a.fit),
            a.artifact,
        )
    else:
        if a.frozen is None:
            p.error("--frozen is required")
        evaluate(read_records(a.inputs), a.mode, a.frozen, a.output, a.condition, latency=a.latency)


if __name__ == "__main__":
    main()
