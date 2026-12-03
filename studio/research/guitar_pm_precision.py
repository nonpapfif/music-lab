"""Freeze palm-mute attack/score-clock gates on disjoint pickup guitar players."""

import argparse
import itertools
import json
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

from acoustic.features import RATE
from acoustic.file_identity import file_sha256
from acoustic.guitar_pm_clock import PALM_POLICY, STRICT_PALM_POLICY, attack_anchors, clock_pass
from acoustic.guitar_technique_features import FEATURES, candidates
from acoustic.guitar_techniques import LEGACY_METHOD, detect, project
from acoustic.note_grid import NearestNoteGrid
from acoustic.note_model import BasicPitch, NoteSpan
from acoustic.transcription_media import decode
from arrangement.allocation import arrange, parts
from arrangement.score.notation import score_xml
from arrangement.score.tablature import tab_xml
from research.guitar_motion_score import build_source
from research.guitar_technique import count, load, pairs, summarize
from research.guitar_technique_score import bootstrap, fixed_grid, tab_notes

Record = dict[str, Any]
TOLERANCE = 0.05


def augment(item: Record) -> Record:
    x = decode(Path(item["audio"]))
    notes = [NoteSpan(**n) for n in item["raw_notes"]]
    timeline = fixed_grid(item["seconds"])
    starts = [t for b in timeline for t in b["cell_starts"]]
    boundaries = [*starts, timeline[-1]["end"]]
    grid = NearestNoteGrid(starts, timeline[-1]["end"], notes)
    counts: dict[tuple[int, int], int] = {}
    for n in notes:
        pos = min(len(starts) - 1, grid._nearest(boundaries, n.start))
        key = (pos, n.pitch)
        counts[key] = counts.get(key, 0) + 1
    rows = []
    for row in item["candidates"]:
        n = NoteSpan(**row["note"])
        pos = min(len(starts) - 1, grid._nearest(boundaries, n.start))
        t = starts[pos]
        valid = (
            counts[(pos, n.pitch)] == 1
            and list(grid.cells[t].scores) == [n.pitch]
            and n.pitch in grid.cells[t].attacks
        )
        f = dict(zip(FEATURES, row["features"]))
        # Only compute the acoustic attack features for candidates in the broad
        # physical search region. A more restrictive gate cannot recover others.
        anchors = (
            attack_anchors(x, n)
            if (
                f["periodicity"] >= 0.85
                and f["continuity"] >= 0.4
                and abs(f["initial"]) <= 0.5
                and f["range"] <= 0.6
            )
            else {}
        )
        rows.append(
            {
                **row,
                "grid_start": t,
                "valid_grid": valid,
                "grid_delta": abs(t - n.start),
                **{k: abs(t - v) for k, v in anchors.items()},
            }
        )
    return {**item, "candidates": rows}


def agpt_extract(selection: Path, split: str, data: Path, output: Path) -> None:
    model = BasicPitch()
    selection_rows = json.loads(selection.read_text())
    output.mkdir(parents=True, exist_ok=True)
    for r in selection_rows:
        if r["split"] != split:
            continue
        dest = output / (r["id"] + ".json")
        if dest.exists():
            continue
        audio = data / split / Path(r["member"]).name
        if not audio.is_file():
            continue
        if file_sha256(audio) != r["audio_sha256"]:
            print("PUBLISHER_SHA_MISMATCH", r["id"], flush=True)
            continue
        x = decode(audio)
        notes = model.predict(x, family="guitar")
        from dataclasses import asdict

        item = {
            **r,
            "audio": str(audio),
            "seconds": len(x) / RATE,
            "raw_notes": [asdict(n) for n in notes],
            "candidates": [
                {"note": asdict(c.note), "features": c.features} for c in candidates(x, notes)
            ],
        }
        result = augment(item)
        dest.write_text(json.dumps(result, allow_nan=False) + "\n")
        print(r["id"], len(result["candidates"]), flush=True)


def augment_folder(folder: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for item in load(folder):
        dest = output / (item["id"] + ".json")
        if not dest.exists():
            result = augment(item)
            dest.write_text(json.dumps(result, allow_nan=False) + "\n")
            print(item["id"], len(result["candidates"]), flush=True)


def arrays(items: list[Record]) -> tuple[Record, np.ndarray, int, float]:
    feature_rows = []
    labels = []
    total = 0
    for item in items:
        ref = [r for r in item["reference"] if "palm_mute" in r["kinds"]]
        total += len(ref)
        valid = [r for r in item["candidates"] if r["valid_grid"]]
        grid_notes = [{**r["note"], "start": r["grid_start"]} for r in valid]
        match = {j for _, j in pairs(ref, grid_notes, TOLERANCE)}
        for j, r in enumerate(valid):
            f = dict(zip(FEATURES, r["features"]))
            f.update(
                {k: r.get(k, 10.0) for k in ("grid_delta", "attack10", "attack20", "attack35")}
            )
            feature_rows.append(f)
            labels.append(j in match)
    keys = tuple(feature_rows[0])
    return (
        {k: np.array([f[k] for f in feature_rows]) for k in keys},
        np.array(labels, dtype=bool),
        total,
        sum(i["seconds"] for i in items),
    )


BASE = {
    "initial": 0.35,
    "periodicity": 0.9,
    "continuity": 0.5,
    "range": 0.5,
    "crest": 8.0,
    "preceding_energy": -10.0,
    "decay_80": 4.0,
    "decay_160": 10.0,
}


def physical(f: Record, p: Record) -> np.ndarray:
    return (
        (abs(f["initial"]) <= p["initial"])
        & (f["periodicity"] >= p["periodicity"])
        & (f["continuity"] >= p["continuity"])
        & (f["range"] <= p["range"])
        & (f["crest"] >= p["crest"])
        & (f["preceding_energy"] <= p["preceding_energy"])
        & (f["decay_80"] >= p["decay_80"])
        & (f["decay_160"] >= p["decay_160"])
    )


def score_mask(f: Record, p: Record) -> np.ndarray:
    result = physical(f, p)
    if p.get("grid_delta") is not None:
        result &= f["grid_delta"] <= p["grid_delta"]
    if p.get("anchor") is not None:
        result &= f[p["anchor"]] <= p["anchor_delta"]
    return np.asarray(result, dtype=bool)


def summary(data: tuple[Record, np.ndarray, int, float], mask: np.ndarray) -> Record:
    _, y, number, seconds = data
    tp = int(np.sum(y & mask))
    fp = int(np.sum(~y & mask))
    return summarize([{"tp": tp, "fp": fp, "fn": number - tp, "seconds": seconds}])


def tune(
    root: Path, output: Path, minimum: float = 0.85, min_tp: int = 1, tight_clock: bool = False
) -> None:
    names = ("tune-idmt", "tune-p1-di", "tune-p1-amp", "tune-agpt")
    cohorts = {n: arrays(load(root / n)) for n in names}

    def assess(preds: Record) -> tuple[Record, list[float], bool]:
        stats = {n: summary(v, preds[n]) for n, v in cohorts.items()}
        rank = [min(s["f1"] for s in stats.values()), sum(s["f1"] for s in stats.values())]
        return (
            stats,
            rank,
            all(s["precision"] >= minimum and s["tp"] >= min_tp for s in stats.values()),
        )

    best: Record = {"rank": [-1, -1]}
    best_unrestricted: Record = {"rank": [-1, -1]}
    best_clock: Record = {"rank": [-1, -1]}
    baseline, _, _ = assess({n: physical(v[0], BASE) for n, v in cohorts.items()})
    clock_options: list[tuple[str | None, float | None, float]] = [(None, None, 0.065)]
    for grid in (
        (0.01, 0.02, 0.03, 0.04, 0.05, 0.065) if tight_clock else (0.02, 0.03, 0.04, 0.05, 0.065)
    ):
        clock_options.append((None, None, grid))
        for anchor_name in ("attack10", "attack20", "attack35"):
            for gap in (
                (0.008, 0.012, 0.016, 0.02, 0.03, 0.04, 0.05)
                if tight_clock
                else (0.02, 0.03, 0.04, 0.05)
            ):
                clock_options.append((anchor_name, gap, grid))
    clocks = {
        n: [(v[0]["grid_delta"] <= g) & (v[0][a] <= t if a else True) for a, t, g in clock_options]
        for n, v in cohorts.items()
    }
    for i, (anchor, delta, grid) in enumerate(clock_options):
        pred = {n: physical(v[0], BASE) & clocks[n][i] for n, v in cohorts.items()}
        stats, rank, gate = assess(pred)
        if gate and rank > best_clock["rank"]:
            best_clock = {
                "policy": {**BASE, "grid_delta": grid, "anchor": anchor, "anchor_delta": delta},
                "rank": rank,
                "metrics": stats,
            }
    keys = tuple(BASE)
    clock_matrices = {n: np.asarray(c, dtype=bool) for n, c in clocks.items()}
    for vals in itertools.product(
        (0.25, 0.35, 0.5),
        (0.85, 0.9, 0.95, 0.98),
        (0.4, 0.5, 0.7),
        (0.3, 0.5, 0.6),
        (6.0, 8.0, 10.0),
        (-5.0, -10.0, -15.0),
        (3.0, 4.0, 6.0, 8.0),
        (7.0, 10.0, 13.0, 16.0),
    ):
        p = dict(zip(keys, vals))
        masks = {n: physical(v[0], p) for n, v in cohorts.items()}
        if any(not np.any(m & cohorts[n][1]) for n, m in masks.items()):
            continue
        counts = {}
        for n, m in masks.items():
            _, y, total, seconds = cohorts[n]
            tp = np.count_nonzero(clock_matrices[n][:, m & y], axis=1)
            fp = np.count_nonzero(clock_matrices[n][:, m & ~y], axis=1)
            counts[n] = (tp, fp, total, seconds)
        fs = np.array([2 * a / np.maximum(1, a + b + total) for a, b, total, _ in counts.values()])
        ps = np.array([a / np.maximum(1, a + b) for a, b, _, _ in counts.values()])
        ranks = np.stack((fs.min(axis=0), fs.sum(axis=0)), axis=1)
        for label, eligible in (
            ("unrestricted", np.ones(len(clock_options), dtype=bool)),
            (
                "selected",
                np.all(ps >= minimum, axis=0)
                & np.all(np.array([a for a, _, _, _ in counts.values()]) >= min_tp, axis=0),
            ),
        ):
            inds = np.flatnonzero(eligible)
            if not len(inds):
                continue
            idx = int(inds[np.lexsort((ranks[inds, 1], ranks[inds, 0]))[-1]])
            rank = ranks[idx].tolist()
            old = best if label == "selected" else best_unrestricted
            if rank <= old["rank"]:
                continue
            anchor, delta, grid = clock_options[idx]
            values = {
                n: summarize(
                    [
                        {
                            "tp": int(a[idx]),
                            "fp": int(b[idx]),
                            "fn": total - int(a[idx]),
                            "seconds": seconds,
                        }
                    ]
                )
                for n, (a, b, total, seconds) in counts.items()
            }
            entry = {
                "policy": {**p, "grid_delta": grid, "anchor": anchor, "anchor_delta": delta},
                "rank": rank,
                "metrics": values,
            }
            if label == "selected":
                best = entry
            else:
                best_unrestricted = entry
    output.write_text(
        json.dumps(
            {
                "baseline": baseline,
                "clock_only": best_clock,
                "selected": best,
                "unconstrained": best_unrestricted,
            },
            indent=2,
        )
        + "\n"
    )


def predict(item: Record, policy: Record) -> list[Record]:
    result = []
    for r in item["candidates"]:
        if not r["valid_grid"]:
            continue
        f = dict(zip(FEATURES, r["features"]))
        f.update({k: r.get(k, 10.0) for k in ("grid_delta", "attack10", "attack20", "attack35")})
        if bool(score_mask(f, policy)):
            result.append({**r["note"], "start": r["grid_start"], "kinds": ["palm_mute"]})
    return result


def raw_predictions(item: Record, policy: Record) -> list[Record]:
    result = []
    for r in item["candidates"]:
        if not r["valid_grid"]:
            continue
        f = dict(zip(FEATURES, r["features"]))
        f.update({k: r.get(k, 10.0) for k in ("grid_delta", "attack10", "attack20", "attack35")})
        if bool(score_mask(f, policy)):
            result.append({**r["note"], "kind": "palm_mute", "score": 1.0, "method": LEGACY_METHOD})
    return result


def strip_palm(xml: bytes) -> bytes:
    root = ET.fromstring(xml)
    for note in root.findall(".//note"):
        for marks in note.findall("notations"):
            for tech in marks.findall("technical"):
                for label in tech.findall("other-technical"):
                    if label.text == "P.M.":
                        tech.remove(label)
                if not len(tech):
                    marks.remove(tech)
            if not len(marks):
                note.remove(marks)
    ET.indent(root)
    return ET.tostring(root)


def score_tab(
    item: Record,
    policies: dict[str, Record],
    profile: Record,
    output: Path,
    saved: Path | None,
    tabcnn: bool,
) -> dict[str, list[Record]]:
    marks = {k: raw_predictions(item, p) for k, p in policies.items()}
    if not any(marks.values()):
        return {k: [] for k in policies}
    base, _ = build_source({**item, "motion": []}, saved, tabcnn)
    base["guitar_palm_mute"] = True
    for p in base["phrases"]:
        p.pop("guitar_technique_evidence", None)
    rows = arrange(base, profile)
    tracks = list(parts(base, profile, rows))
    notes = [NoteSpan(**n) for n in item["raw_notes"]]
    output.mkdir(parents=True, exist_ok=True)
    estimates = {}
    for name, raw in marks.items():
        source = deepcopy(base)
        project(source["phrases"], source["timeline"], notes, raw)
        assert arrange(source, profile) == rows
        (output / f"{name}.source.json").write_text(json.dumps(source, indent=2))
        written: list[Record] = []
        for j, track in enumerate(tracks):
            if track[0]["instrument"] != "guitar":
                continue
            # A controlled historical projection for comparing arbitrary frozen
            # policies; product writers reject legacy evidence outside this harness.
            with patch("arrangement.score.guitar_marks.METHOD", LEGACY_METHOD):
                xml = tab_xml(score_xml(item["id"], 120, [track], rows, source, True), "guitar")
                control = tab_xml(score_xml(item["id"], 120, [track], rows, base, True), "guitar")
            assert strip_palm(xml) == strip_palm(control)
            (output / f"{name}.P{j}.tab.musicxml").write_bytes(xml)
            (output / f"control.P{j}.tab.musicxml").write_bytes(control)
            written.extend(n for n in tab_notes(xml) if "palm_mute" in n["kinds"])
        estimates[name] = written
    return estimates


def paired_delta(rows: list[Record]) -> Record:
    if not rows:
        return {}
    array = np.array(
        [[[r[k][n] for n in ("tp", "fp", "fn")] for k in ("baseline", "candidate")] for r in rows]
    )
    rng = np.random.default_rng(20261203)
    chosen = rng.integers(0, len(rows), size=(2000, len(rows)))
    counts = array[chosen].sum(axis=1)
    tp, fp, fn = counts.transpose(2, 0, 1)
    p = tp / np.maximum(1, tp + fp)
    f = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
    return {
        "precision": np.quantile(p[:, 1] - p[:, 0], [0.025, 0.975]).tolist(),
        "f1": np.quantile(f[:, 1] - f[:, 0], [0.025, 0.975]).tolist(),
    }


def evaluate(
    folder: Path,
    output: Path,
    policy: Record,
    profile: Record | None = None,
    saved: Path | None = None,
    tabcnn: bool = False,
) -> None:
    per_item = []
    policies = {"baseline": {**BASE, "grid_delta": None, "anchor": None}, "candidate": policy}
    for item in load(folder):
        grid = {k: predict(item, p) for k, p in policies.items()}
        endpoints = {"grid": grid}
        if profile:
            endpoints["tab"] = score_tab(
                item,
                policies,
                profile,
                output / "scores" / item["id"],
                saved / item["id"] / "source.json" if saved else None,
                tabcnn,
            )
        row = {
            "id": item["id"],
            "player": item.get("player"),
            "seconds": item["seconds"],
            "endpoints": {},
        }
        for endpoint, est in endpoints.items():
            row["endpoints"][endpoint] = {
                k: count(item, v, "palm_mute", TOLERANCE) for k, v in est.items()
            }
            row["endpoints"][endpoint]["marks"] = est
        per_item.append(row)
        print(
            item["id"],
            {ep: {k: len(v) for k, v in es.items()} for ep, es in endpoints.items()},
            flush=True,
        )
    output.mkdir(parents=True, exist_ok=True)
    result: Record = {}
    for endpoint in per_item[0]["endpoints"] if per_item else []:
        rr = [i["endpoints"][endpoint] for i in per_item]
        result[endpoint] = {}
        for k in policies:
            counts = [i[k] for i in rr]
            values = [summarize([r])["f1"] for r in counts]
            result[endpoint][k] = {
                **summarize(counts),
                "paired95": bootstrap(counts),
                "macro_f1": float(np.mean(values)),
                "sd_f1": float(np.std(values)),
            }
        result[endpoint]["paired_delta"] = paired_delta(rr)
        if any(i["player"] is not None for i in per_item):
            groups = {
                p: [i["endpoints"][endpoint] for i in per_item if i["player"] == p]
                for p in {i["player"] for i in per_item}
            }
            grouped = [
                {
                    k: {n: sum(i[k][n] for i in v) for n in ("tp", "fp", "fn", "seconds")}
                    for k in policies
                }
                for v in groups.values()
            ]
            result[endpoint]["by_player"] = {
                p: {k: summarize([r[k] for r in v]) for k in policies} for p, v in groups.items()
            }
            result[endpoint]["paired_player_delta"] = paired_delta(grouped)
    (output / "per-item.json").write_text(json.dumps(per_item, indent=2))
    (output / "summary.json").write_text(json.dumps(result, indent=2))


def verify_product(
    folder: Path, frozen: Path, profile: Record, output: Path, strict: bool = False
) -> None:
    """Replay actual production detector and projection against frozen candidate XML."""
    prior = {r["id"]: r for r in json.loads((frozen / "per-item.json").read_text())}
    receipt = []
    for item in load(folder):
        notes = [NoteSpan(**n) for n in item["raw_notes"]]
        raw = detect(decode(Path(item["audio"])), notes, strict=strict)
        known = {
            (r["note"]["pitch"], r["note"]["start"], r["note"]["end"]): r
            for r in item["candidates"]
        }
        expected = {
            (r["pitch"], r["start"], r["end"])
            for r in raw_predictions(item, STRICT_PALM_POLICY if strict else PALM_POLICY)
        }
        actual = set()
        for r in raw:
            key = (r["pitch"], r["start"], r["end"])
            c = known[key]
            if c["valid_grid"] and clock_pass(
                r["start"], c["grid_start"], r["attack_anchor"], strict
            ):
                actual.add(key)
        assert actual == expected, (item["id"], actual, expected)
        dest = frozen / "scores" / item["id"] / "candidate.source.json"
        written: list[Record] = []
        if dest.is_file():
            source = json.loads(dest.read_text())
            if strict:
                source.pop("guitar_palm_mute", None)
            for phrase in source["phrases"]:
                phrase.pop("guitar_technique_evidence", None)
            base = deepcopy(source)
            project(source["phrases"], source["timeline"], notes, raw)
            rows = arrange(source, profile)
            assert rows == arrange(base, profile)
            for j, track in enumerate(parts(source, profile, rows)):
                if track[0]["instrument"] != "guitar":
                    continue
                xml = tab_xml(score_xml(item["id"], 120, [track], rows, source, True), "guitar")
                control = tab_xml(score_xml(item["id"], 120, [track], rows, base, True), "guitar")
                assert strip_palm(xml) == strip_palm(control)
                written.extend(n for n in tab_notes(xml) if "palm_mute" in n["kinds"])
        else:
            assert not expected
        frozen_marks = prior[item["id"]]["endpoints"]["tab"]["marks"]["candidate"]
        assert written == frozen_marks, (item["id"], written, frozen_marks)
        receipt.append(
            {"id": item["id"], "projected_candidates": len(expected), "written_marks": len(written)}
        )
        print(item["id"], len(written), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--split", choices=("tune", "test"))
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--minimum", type=float, default=0.85)
    parser.add_argument("--min-tp", type=int, default=1)
    parser.add_argument("--tight-clock", action="store_true")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--saved", type=Path)
    parser.add_argument("--tabcnn", action="store_true")
    parser.add_argument("--verify-product", type=Path)
    parser.add_argument("--strict-product", action="store_true")
    a = parser.parse_args()
    if a.verify_product:
        if not a.profile:
            parser.error("--verify-product requires --profile")
        verify_product(
            a.input, a.verify_product, json.loads(a.profile.read_text()), a.output, a.strict_product
        )
    elif a.selection and a.split:
        agpt_extract(a.selection, a.split, a.input, a.output)
    elif a.tune:
        tune(a.input, a.output, a.minimum, a.min_tp, a.tight_clock)
    elif a.policy:
        policy = json.loads(a.policy.read_text())["selected"]["policy"]
        evaluate(
            a.input,
            a.output,
            policy,
            json.loads(a.profile.read_text()) if a.profile else None,
            a.saved,
            a.tabcnn,
        )
    else:
        augment_folder(a.input, a.output)
