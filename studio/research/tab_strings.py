"""Human string/fret assignment benchmark on the frozen GuitarSet player split.

Run from Studio with --round-root, --output, --split, and --tune-source.
The held-out source path reuses the score-loss grid4 analysis receipts.
"""

import argparse
import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import logsumexp

from acoustic.difficulty import assess_difficulty
from acoustic.guitar_string_evidence import MODEL_SHA256, project_scores, string_scores
from acoustic.note_grid import NearestNoteGrid
from acoustic.note_model import NoteSpan
from acoustic.structure import rank_phrases
from arrangement import guitar_fingering as fingering
from arrangement.allocation import arrange
from arrangement.domain import Record
from arrangement.guitar_fingering import TUNING, Cell, Shape, Weights, optimize, shapes
from arrangement.percussion_parts import performed_bars
from arrangement.playability import fret_assignment, fretting_fingers
from arrangement.score.clock import ScoreClock

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 0.05


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def groups(notes: list[Record]) -> list[list[Record]]:
    grouped: list[list[Record]] = []
    for note in sorted(notes, key=lambda n: n["start"]):
        if grouped and note["start"] - grouped[-1][0]["start"] <= TOLERANCE:
            grouped[-1].append(note)
        else:
            grouped.append([note])
    return grouped


def match(
    reference: list[Record], estimated: list[Record], offset: bool = False
) -> list[tuple[int, int]]:
    """Maximum-cardinality, then minimum-onset-error pitch matching (not string-aware)."""
    matches: list[tuple[int, int]] = []
    for pitch in sorted({n["pitch"] for n in reference} & {n["pitch"] for n in estimated}):
        r = [(i, n) for i, n in enumerate(reference) if n["pitch"] == pitch]
        e = [(i, n) for i, n in enumerate(estimated) if n["pitch"] == pitch]
        distances = np.abs(
            np.array([n["start"] for _, n in r])[:, None] - [n["start"] for _, n in e]
        )
        valid = distances <= TOLERANCE
        if offset:
            ends = np.abs(np.array([n["end"] for _, n in r])[:, None] - [n["end"] for _, n in e])
            valid &= (
                ends <= np.maximum(0.05, [0.2 * (n["end"] - n["start"]) for _, n in r])[:, None]
            )
        a, b = linear_sum_assignment(np.where(valid, distances, min(len(r), len(e)) + 1))
        matches.extend((r[i][0], e[j][0]) for i, j in zip(a, b) if valid[i, j])
    return matches


def metrics(reference: list[Record], estimated: list[Record]) -> Record:
    pairs = match(reference, estimated)
    n, m, k = len(reference), len(estimated), len(pairs)
    same_string = sum(reference[i]["string"] == estimated[j]["string"] for i, j in pairs)
    exact = sum(
        reference[i]["string"] == estimated[j]["string"]
        and reference[i]["fret"] == estimated[j]["fret"]
        for i, j in pairs
    )
    frets = [abs(reference[i]["fret"] - estimated[j]["fret"]) for i, j in pairs]
    by_ref = {id(reference[i]): estimated[j] for i, j in pairs}
    positions = []
    spans = []
    for group in groups(reference):
        paired = [r for r in group if id(r) in by_ref]
        if len(paired) < 2:
            continue
        ref_frets = [r["fret"] for r in paired if r["fret"] > 0]
        found_frets = [by_ref[id(r)]["fret"] for r in paired if by_ref[id(r)]["fret"] > 0]
        positions.append(abs(min(ref_frets, default=0) - min(found_frets, default=0)))
        spans.append(
            abs(
                max(ref_frets, default=0)
                - min(ref_frets, default=0)
                - max(found_frets, default=0)
                + min(found_frets, default=0)
            )
        )
    interval_pairs = match(reference, estimated, offset=True)
    exact_intervals = sum(
        reference[i]["string"] == estimated[j]["string"]
        and reference[i]["fret"] == estimated[j]["fret"]
        for i, j in interval_pairs
    )
    return {
        "reference": n,
        "estimated": m,
        "pitch_matches": k,
        "exact": exact,
        "string_matches": same_string,
        "conditional_exact": exact / k if k else None,
        "conditional_string": same_string / k if k else None,
        "exact_recall": exact / max(1, n),
        "tab_f1": 2 * exact / max(1, n + m),
        "pitch_f1": 2 * k / max(1, n + m),
        "tab_interval_f1": 2 * exact_intervals / max(1, n + m),
        "fret_mae": float(np.mean(frets)) if frets else None,
        "position_mae": float(np.mean(positions)) if positions else None,
        "span_mae": float(np.mean(spans)) if spans else None,
        "matched_chord_groups": len(positions),
    }


def physical(shapes_: list[Shape], max_fret: int | list[int]) -> Record:
    caps = [max_fret] * len(shapes_) if type(max_fret) is int else max_fret
    assert isinstance(caps, list)
    active = [s for s in shapes_ if s]
    positions = [fingering.position(s) for s in shapes_]
    motion = [abs(a - b) for a, b in pairwise(positions) if a is not None and b is not None]
    return {
        "active_cells": len(active),
        "collisions": sum(len({s for s, _ in shape}) != len(shape) for shape in active),
        "stretch": sum(fingering.width(shape) > 5 for shape in active),
        "fingers": sum(fretting_fingers([list(p) for p in shape]) > 4 for shape in active),
        "fret_limit": sum(
            any(f > cap or f < 0 or not 1 <= s <= 6 for s, f in shape)
            for shape, cap in zip(shapes_, caps)
        ),
        "mean_hand_shift": float(np.mean(motion)) if motion else None,
        "shifts_over_five": sum(m > 5 for m in motion),
    }


def oracle_cells(
    reference: list[Record], probabilities: NDArray[np.float32], max_fret: int
) -> tuple[list[Cell], list[list[Record]]]:
    cells = []
    labels = []
    grouped = groups(reference)
    for i, group in enumerate(grouped):
        notes = tuple(sorted({n["pitch"] for n in group}))
        shape = fret_assignment(list(notes), TUNING, 5, max_fret=max_fret, max_fingers=4)
        if shape is None:
            continue
        start = group[0]["start"]
        end = min(start + 0.12, max(n["end"] for n in group))
        next_start = grouped[i + 1][0]["start"] if i + 1 < len(grouped) else start + 0.125
        cells.append(
            Cell(
                notes,
                (),
                tuple((a, b) for a, b in shape),
                string_scores(probabilities, list(notes), start, end),
                max(0.1, next_start - start),
            )
        )
        # First onset wins when a pitch is doubled; no access to string labels in the decoder.
        labels.append([next(n for n in group if n["pitch"] == pitch) for pitch in notes])
    return cells, labels


def oracle_notes(labels: list[list[Record]], path: list[Shape]) -> list[Record]:
    return [
        {**n, "string": s, "fret": f}
        for group, shape in zip(labels, path)
        for n, (s, f) in zip(group, shape)
    ]


def fit_prior(data: list[tuple[list[Cell], list[list[Record]]]]) -> tuple[list[float], int]:
    """Regularized conditional shape likelihood from feasible human tuning attack groups."""
    features = []
    for cells, labels in data:
        for cell, label in zip(cells, labels):
            candidates = shapes(cell.notes, 5, 21, True)
            target = tuple((n["string"], n["fret"]) for n in label)
            if target not in candidates or len(candidates) < 2:
                continue
            x = np.array([fingering.shape_features(cell.notes, s) for s in candidates])
            features.append((x, x[candidates.index(target)]))

    def loss(w: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        value = 0.0
        grad = np.zeros(5)
        for x, y in features:
            scores = -x @ w
            z = float(logsumexp(scores))
            value += z + y @ w
            grad += y - np.exp(scores - z) @ x
        return float(value / len(features) + 0.01 * np.sum(w * w)), (
            grad / len(features) + 0.02 * w
        )

    fit = minimize(loss, np.array([0.05, 0.0, 0.15, 0.12, 0.5]), jac=True, method="BFGS")
    if not fit.success:
        raise RuntimeError(f"Shape fit did not converge: {fit.message}")
    return fit.x.tolist(), len(features)


def performed(
    source: Record, decisions: list[Record], profile: Record
) -> tuple[list[Record], Record]:
    clock = ScoreClock.from_source(source, len(source["timeline"]))
    all_shapes: list[Shape] = []
    caps: list[int] = []
    attacks = []
    held_violations = 0
    players = {p["id"]: p for p in profile["players"]}
    for player in sorted({p for p, _ in performed_bars(decisions)}):
        open_notes: dict[int, Record] = {}
        last_bar = 0
        for (name, bar), row in sorted(performed_bars(decisions).items()):
            if name != player:
                continue
            if row["instrument"] != "guitar" or bar != last_bar + 1 or last_bar == 0:
                open_notes = {}
                if all_shapes and all_shapes[-1]:
                    all_shapes.append(())
                    caps.append(24)
            last_bar = bar
            if row["instrument"] != "guitar":
                continue
            cap = 21 if players[player].get("model") == "Fender Miyavi Telecaster" else 24
            start = source["timeline"][bar - 1]["start"]
            for step, duration in enumerate(clock.cell_lengths[bar - 1]):
                notes, held, tech = (
                    row["cells"][step],
                    row["continuations"][step],
                    row["technique"][step],
                )
                shape: Shape = tuple((s, f) for s, f in tech["string_fret"])
                all_shapes.append(shape)
                caps.append(cap)
                current = {}
                for pitch, (string, fret) in zip(notes, shape):
                    prior = open_notes.get(pitch)
                    if pitch in held and prior:
                        if (string, fret) != (prior["string"], prior["fret"]):
                            held_violations += 1
                        prior["end"] = start + duration
                        current[pitch] = prior
                    else:
                        if pitch in held:
                            held_violations += 1
                        n = {
                            "pitch": pitch,
                            "string": string,
                            "fret": fret,
                            "start": start,
                            "end": start + duration,
                        }
                        attacks.append(n)
                        current[pitch] = n
                open_notes = current
                start += duration
    return attacks, {**physical(all_shapes, caps), "held_violations": held_violations}


def assert_physical_nonregression(base: Record, result: Record) -> None:
    for field in ("collisions", "stretch", "fingers", "fret_limit", "held_violations"):
        if result.get(field, 0) > base.get(field, 0):
            raise AssertionError(f"TAB refinement increased physical violations: {field}")


def strip_positions(rows: list[Record]) -> list[Record]:
    clean = deepcopy(rows)
    for row in clean:
        if row["instrument"] == "guitar":
            row.pop("technique")
            for field in ("cover_performance", "layer_performance"):
                if row.get(field):
                    row[field].pop("technique", None)
    return clean


def studio_result(
    source: Record, reference: list[Record], profile: Record, weights: Weights | None
) -> tuple[Record, list[Record]]:
    if weights is None:
        # Exactly the master path: the only new allocator call is disabled.
        with patch("arrangement.allocation.assign_guitar_positions"):
            rows = arrange(source, profile)
    elif weights == Weights():
        rows = arrange(source, profile)
    else:
        with patch(
            "arrangement.guitar_fingering.optimize",
            side_effect=lambda cells, span, max_fret, four_fingers: optimize(
                cells, span, max_fret, four_fingers, weights
            ),
        ):
            rows = arrange(source, profile)
    notes, playability = performed(source, rows, profile)
    return {**metrics(reference, notes), "physical": playability}, rows


def load_item(
    item: Record, round_root: Path, source_root: Path
) -> tuple[Record, NDArray[np.float32], list[Record], Record]:
    root = round_root / "transcription-gt"
    for field in ("source", "label"):
        if digest(Path(item[field])) != item[f"{field}_sha256"]:
            raise ValueError(f"{field} checksum mismatch: {item['id']}")
    tab = root / "runs/guitarset/tabcnn" / item["id"] / "tab"
    receipt = json.loads((tab / "notes.json").read_text())
    if receipt["source_sha256"] != item["source_sha256"] or receipt["model_sha256"] != MODEL_SHA256:
        raise ValueError(f"Wrong TabCNN evidence: {item['id']}")
    if receipt["start_seconds"] != 0 or abs(receipt["end_seconds"] - item["duration"]) > 0.01:
        raise ValueError("TabCNN evidence coordinate mismatch")
    with np.load(tab / "frame-estimates.npz") as handle:
        probs = np.exp(handle["log_probabilities"])
    tab_notes = [
        {**n, "start": n["start_seconds"], "end": n["end_seconds"]} for n in receipt["notes"]
    ]
    source_path = source_root / item["id"] / "analysis/source.json"
    source = json.loads(source_path.read_text())
    if source["mix_sha256"] != item["source_sha256"] or source["steps_per_beat"] != 4:
        raise ValueError("Wrong Studio source receipt")
    if any(t["sha256"] != item["source_sha256"] for t in source["tracks"]):
        raise ValueError("Studio source track mismatch")
    provenance = {
        "source_sha256": item["source_sha256"],
        "label_sha256": item["label_sha256"],
        "studio_source_sha256": digest(source_path),
        "tabcnn_frame_sha256": digest(tab / "frame-estimates.npz"),
        "tabcnn_notes_sha256": digest(tab / "notes.json"),
    }
    return source, probs, tab_notes, provenance


def ground_truth_source(source: Record, reference: list[Record]) -> Record:
    """Replace only pitch evidence with annotations on the same real Studio grid."""
    oracle = deepcopy(source)
    timeline = oracle["timeline"]
    starts = [t for bar in timeline for t in bar["cell_starts"]]
    spans = [NoteSpan(n["pitch"], n["start"], n["end"], 1.0) for n in reference]
    note_grid = NearestNoteGrid(starts, timeline[-1]["end"], spans)
    previous: list[int] = []
    for phrase in oracle["phrases"]:
        bar = timeline[phrase["bar"] - 1]
        cells = []
        holds = []
        for start in bar["cell_starts"]:
            cell = note_grid.cells[start]
            pitches = sorted(cell.scores)
            cells.append(pitches)
            holds.append([n for n in pitches if n in previous and n not in cell.attacks])
            previous = pitches
        size = oracle["beats_per_bar"] * oracle["steps_per_beat"]
        states = ["pitched" if c else "rest" for c in cells]
        missing = size - len(cells)
        cells.extend([[] for _ in range(missing)])
        holds.extend([[] for _ in range(missing)])
        states.extend(["padding"] * missing)
        role = phrase.get("base_role", "pulse")
        level, difficulty = assess_difficulty(
            cells, holds, bar["cell_starts"], bar["end"], bar["beats"], role
        )
        phrase.update(
            cells=cells,
            continuations=holds,
            cell_states=states,
            role=role,
            level=level,
            difficulty_evidence=difficulty,
            confidence=1.0 if any(cells) else 0.0,
        )
        phrase.pop("unattributed_steps", None)
        phrase.pop("guitar_string_evidence", None)
    rank_phrases(oracle["phrases"], timeline)
    return oracle


def tab_playability(notes: list[Record]) -> Record:
    boundaries = sorted({n[k] for n in notes for k in ("start", "end")})
    active = [
        tuple((n["string"], n["fret"]) for n in notes if n["start"] <= t < n["end"])
        for t in boundaries[:-1]
    ]
    return physical(active, 21)


def paired_summary(rows: list[Record], baseline: str, candidate: str, field: str) -> Record:
    good = [r for r in rows if r[baseline][field] is not None and r[candidate][field] is not None]
    base = np.array([r[baseline][field] for r in good])
    final = np.array([r[candidate][field] for r in good])
    delta = final - base
    rng = np.random.default_rng(20261203)
    by_player = [
        np.array([i for i, r in enumerate(good) if r["group"] == player])
        for player in sorted({r["group"] for r in good})
    ]
    stratified = [
        float(delta[np.concatenate([rng.choice(ix, len(ix)) for ix in by_player])].mean())
        for _ in range(4000)
    ]
    clustered = [
        float(
            delta[
                np.concatenate(
                    [by_player[i] for i in rng.integers(len(by_player), size=len(by_player))]
                )
            ].mean()
        )
        for _ in range(4000)
    ]
    return {
        "n": len(good),
        "base_mean": float(base.mean()),
        "base_sd": float(base.std()),
        "candidate_mean": float(final.mean()),
        "candidate_sd": float(final.std()),
        "delta": float(delta.mean()),
        "stratified_ci95": np.percentile(stratified, [2.5, 97.5]).tolist(),
        "player_cluster_ci95": np.percentile(clustered, [2.5, 97.5]).tolist(),
        "better_equal_worse": [
            int((delta > 0).sum()),
            int((delta == 0).sum()),
            int((delta < 0).sum()),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("tune", "test"), required=True)
    parser.add_argument("--tune-source", type=Path, required=True)
    parser.add_argument(
        "--fixed-only",
        action="store_true",
        help="Use the frozen policy and its score-only ablation",
    )
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True)
    manifest = args.round_root / "transcription-gt/guitarset-manifest.json"
    items = [i for i in json.loads(manifest.read_text()) if i["split"] == args.split]
    assert {i["group"] for i in items} == (
        {"00", "01"} if args.split == "tune" else {"02", "03", "04", "05"}
    )
    source_root = (
        args.tune_source
        if args.split == "tune"
        else (args.round_root / "score-loss/review/recheck-1d71cd4/merged-eval/guitarset")
    )
    profiles = {
        name: json.loads((ROOT / "profiles" / (name + ".json")).read_text())
        for name in ("band-live", "six-piece")
    }
    data = [(i, *load_item(i, args.round_root, source_root)) for i in items]
    candidates = {
        "master": None,
        "final": Weights(),
        "score-only": replace(Weights(), motion=1.5, audio=0.0),
    }
    if args.split == "tune" and not args.fixed_only:
        prior, count = fit_prior(
            [oracle_cells(i["reference"], probs, 21) for i, _, probs, _, _ in data]
        )
        (out / "fit.json").write_text(json.dumps({"weights": prior, "groups": count}, indent=2))
        fitted = Weights(*prior)
        candidates.update(
            {
                "heuristic": Weights(
                    fret=0.02, open=0.35, span=0.15, gap=0.12, crossing=0.5, motion=0.9, audio=0
                ),
                "heuristic-audio": Weights(
                    fret=0.05, open=0, span=0.15, gap=0.12, crossing=0.5, motion=0.4, audio=2
                ),
                **{
                    f"fit-m{motion}-a{audio}": replace(fitted, motion=motion, audio=audio)
                    for motion in (0.4, 0.9, 1.5)
                    for audio in (0, 1, 2, 4, 8)
                },
            }
        )
    (out / "configuration.json").write_text(
        json.dumps(
            {
                "manifest_sha256": digest(manifest),
                "split": args.split,
                "candidates": {k: asdict(w) if w else None for k, w in candidates.items()},
            },
            indent=2,
        )
    )
    rows = []
    for item, source, probs, tab_notes, provenance in data:
        project_scores(source["phrases"], source["timeline"], probs)
        record: Record = {"id": item["id"], "group": item["group"], "provenance": provenance}
        record["tabcnn"] = {
            **metrics(item["reference"], tab_notes),
            "physical": tab_playability(tab_notes),
        }
        for max_fret in (21, 24):
            cells, labels = oracle_cells(item["reference"], probs, max_fret)
            oracle = {}
            for name, weights in candidates.items():
                path = (
                    optimize(cells, 5, max_fret, True, weights)
                    if weights
                    else [c.baseline for c in cells]
                )
                oracle[name] = {
                    **metrics(item["reference"], oracle_notes(labels, path)),
                    "physical": physical(path, max_fret),
                }
            for name in candidates:
                if name != "master":
                    assert_physical_nonregression(
                        oracle["master"]["physical"], oracle[name]["physical"]
                    )
            record[f"oracle-{max_fret}"] = oracle
        oracle_source = ground_truth_source(source, item["reference"])
        project_scores(oracle_source["phrases"], oracle_source["timeline"], probs)
        for profile_name, profile in profiles.items():
            results: dict[str, Record] = {}
            original = None
            for name, weights in candidates.items():
                result, decisions = studio_result(source, item["reference"], profile, weights)
                if name == "master":
                    original = strip_positions(decisions)
                elif original != strip_positions(decisions):
                    raise AssertionError("TAB refinement changed non-TAB decisions")
                if name != "master":
                    assert_physical_nonregression(results["master"]["physical"], result["physical"])
                results[name] = result
            record[profile_name] = results
            oracle_results: dict[str, Record] = {}
            original = None
            for name in ("master", "final", "score-only"):
                result, decisions = studio_result(
                    oracle_source, item["reference"], profile, candidates[name]
                )
                if name == "master":
                    original = strip_positions(decisions)
                elif original != strip_positions(decisions):
                    raise AssertionError("Oracle TAB refinement changed non-TAB decisions")
                if name != "master":
                    assert_physical_nonregression(
                        oracle_results["master"]["physical"], result["physical"]
                    )
                oracle_results[name] = result
            record[f"oracle-grid-{profile_name}"] = oracle_results
        rows.append(record)
        (out / f"{item['id']}.json").write_text(json.dumps(record, indent=2))
        print(item["id"], flush=True)
    (out / "per-item.json").write_text(json.dumps(rows, indent=2))
    summary: Record = {}
    for group in (
        "oracle-21",
        "oracle-24",
        "band-live",
        "six-piece",
        "oracle-grid-band-live",
        "oracle-grid-six-piece",
    ):
        values = [{"group": row["group"], **row[group]} for row in rows]
        summary[group] = {
            name: {
                field: paired_summary(values, "master", name, field)
                for field in (
                    "conditional_exact",
                    "exact_recall",
                    "tab_f1",
                    "fret_mae",
                    "position_mae",
                    "span_mae",
                )
            }
            for name in rows[0][group]
            if name != "master"
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
