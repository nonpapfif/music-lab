"""Actual TAB endpoint gate for research-only guitar event candidates.

Research activation patches the existing motion-method admission only while rendering;
all note collision, phrase, allocation, continuation and string/fret guards remain active.
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy.stats import beta

from acoustic.guitar_contour import contour
from acoustic.guitar_event_model import CLASSES, EVENT_METHOD, load_model, probabilities
from acoustic.guitar_events import FEATURES, Event, extend_sustained_bend, merge_bend
from acoustic.guitar_pm_clock import attack_anchors, clock_pass
from acoustic.guitar_string_evidence import project_scores
from acoustic.guitar_techniques import project
from acoustic.note_model import NoteSpan
from acoustic.source_evidence import SourceEvidence
from acoustic.structure import rank_phrases
from acoustic.transcription import GridTranscriber
from acoustic.transcription_media import decode
from arrangement.allocation import arrange, parts
from arrangement.score.notation import score_xml
from arrangement.score.tablature import tab_xml
from musiccopy.transcription.transcribe_tabcnn import infer_frames
from research.guitar_event_train import items
from research.guitar_legato_eval import protocol_windows
from research.guitar_motion_score import classify, strip_marks
from research.guitar_technique import count, pairs, summarize
from research.guitar_technique_score import (
    CachedBasicPitch,
    block_counts,
    bootstrap,
    fixed_grid,
    tab_notes,
)
from stem_separation.runtime import assets_root

Record = dict[str, Any]
# Prespecified broad to strict operating points; optimize only on validation.
THRESHOLDS = (0.15, 0.35, 0.6, 0.8, 0.9, 0.95, 0.98, 0.99)


def event_from_json(row: Record) -> Event:
    return Event(
        NoteSpan(**row["note"]),
        row["end"],
        tuple(row["values"]),
        tuple(NoteSpan(**n) for n in row["fragments"]),
        NoteSpan(**row["target"]) if row["target"] else None,
    )


def candidate(event: Event, kind: str, confidence: float) -> Record | None:
    f = dict(zip(FEATURES, event.values))
    mark: Record = {
        **asdict(event.note),
        "method": EVENT_METHOD,
        "kind": kind,
        "score": 1 + confidence,
        "confidence": confidence,
        "motion_end": event.end,
    }
    if kind == "bend":
        amount = round(f["target"])
        if amount not in (1, 2) or f["target_error"] > 0.3 or f["transition"] < 0.035:
            return None
        return {**mark, "amount": amount, "release": f["return_error"] <= 0.35}
    if kind == "slide":
        if (
            event.target is None
            or event.target.pitch == event.note.pitch
            or f["target_error"] > 0.3
            or f["transition"] < 0.015
        ):
            return None
        return {**mark, "target_pitch": event.target.pitch, "target_start": event.target.start}
    if kind == "vibrato":
        if (
            f["vibrato_cycles"] < 3
            or not 3 <= f["vibrato_rate"] <= 9
            or f["vibrato_extent"] < 0.12
            or f["vibrato_extent"] > 1.2
        ):
            return None
        return mark
    if (
        kind == "hammer_on"
        and event.target is not None
        and 0 < event.target.pitch - event.note.pitch <= 4
    ):
        return {
            **mark,
            **asdict(event.target),
            "source_pitch": event.note.pitch,
            "source_start": event.note.start,
            "score": 1 + confidence,
        }
    return None


def predicted(item: Record, model: Record, kind: str) -> list[tuple[Event, Record]]:
    events = [event_from_json(r) for r in item["events"]]
    if not events or "error" in model["classes"][kind]:
        return []
    p = probabilities(model["classes"][kind], np.array([e.values for e in events]))
    result = []
    for e, prob in zip(events, p):
        mark = candidate(e, kind, float(prob))
        if mark is not None:
            result.append((e, mark))
    return result


def merge_candidates(
    notes: list[NoteSpan], candidates: list[tuple[Event, Record]], kind: str
) -> tuple[list[NoteSpan], list[Record]]:
    result = []
    for event, mark in sorted(candidates, key=lambda e: e[0].note.start):
        if kind == "bend":
            merged = merge_bend(notes, event)
            if merged is None:
                continue
            notes = merged
            mark = {**mark, "end": max(event.end, event.note.end), "motion_end": event.end}
        result.append(mark)
    return notes, result


@lru_cache(maxsize=1)
def tabcnn_probabilities(audio: Path) -> np.ndarray:
    waveform, rate = sf.read(audio, dtype="float32", always_2d=True)
    checkpoint = assets_root() / "models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx"
    frames, _, _ = infer_frames(waveform, rate, checkpoint)
    return np.exp(frames)


def source_for(item: Record, notes: list[NoteSpan]) -> Record:
    x = decode(Path(item["audio"]))
    timeline = fixed_grid(item["seconds"])
    # The existing direct model route and physical grid, no oracle notes.
    # PM projection is independent of these experimental classes, so skip its
    # computation here; both sides of notation parity omit it.
    track = GridTranscriber(CachedBasicPitch(notes)).transcribe(
        "guitar", "user_supplied", x, timeline, 4, 4
    )
    evidence = SourceEvidence(x, timeline)
    evidence.add_track(track)
    project_scores(evidence.phrases, timeline, tabcnn_probabilities(Path(item["audio"])))
    rank_phrases(evidence.phrases, timeline)
    return {
        "title": item["id"],
        "tempo": 120,
        "beats_per_bar": 4,
        "steps_per_beat": 4,
        "timeline": timeline,
        "phrases": evidence.phrases,
    }


def render(
    item: Record, notes: list[NoteSpan], marks: list[Record], profile: Record, base: Record
) -> list[Record]:
    source = deepcopy(base)
    source["guitar_pull_off"] = True
    with (
        patch("acoustic.guitar_techniques.MOTION_METHOD", EVENT_METHOD),
        patch("acoustic.guitar_techniques.MOTION_KINDS", frozenset(CLASSES)),
        patch("arrangement.score.guitar_marks.MOTION_METHOD", EVENT_METHOD),
        patch("arrangement.score.guitar_marks.MOTION_KINDS", frozenset(CLASSES)),
    ):
        project(source["phrases"], source["timeline"], notes, marks)
        rows = arrange(source, profile)
        assert rows == arrange(base, profile)
        written = []
        for track in parts(source, profile, rows):
            if track[0]["instrument"] != "guitar":
                continue
            xml = tab_xml(score_xml(item["id"], 120, [track], rows, source, True), "guitar")
            control = tab_xml(score_xml(item["id"], 120, [track], rows, base, True), "guitar")
            assert strip_marks(xml) == strip_marks(control)
            for note in tab_notes(xml, lambda s: s if classify(s) else None):
                for label in note["kinds"]:
                    written.append({**note, "label": label, "kinds": [classify(label)]})
    return written


def count_marks(item: Record, predictions: list[Record], kind: str, tol: float) -> Record:
    predictions = [p for p in predictions if kind in p["kinds"]]
    if "beats" in item:
        windows = protocol_windows(item, kind)
        if kind == "bend":
            valid = [
                p for p in predictions if p["pitch"] == 59 and p["label"].startswith("Bend 1/2")
            ]
        else:
            valid = predictions
        tp = sum(any(a <= p["start"] < b for p in valid) for a, b in windows)
        return {
            "tp": tp,
            "fp": len(predictions) - tp,
            "fn": len(windows) - tp,
            "seconds": item["seconds"],
        }
    return count(item, predictions, kind, tol)


def note_count(item: Record, notes: list[NoteSpan], interval: bool) -> Record:
    refs = item.get("reference", [])
    preds = [asdict(n) for n in notes]
    tp = len(pairs(refs, preds, 0.05, interval))
    return {"tp": tp, "fp": len(preds) - tp, "fn": len(refs) - tp, "seconds": item["seconds"]}


def item_eval(
    job: tuple[Record, Record, Record, str], *, extend: bool = False, strict_vibrato: bool = False
) -> Record:
    item, model, profile, kind = job
    raw = [NoteSpan(**n) for n in item["raw_notes"]]
    candidates = predicted(item, model, kind)
    if (
        extend
        and kind == "bend"
        and any(
            m["confidence"] >= THRESHOLDS[0] and any(n.end > e.end + 0.06 for n in e.fragments)
            for e, m in candidates
        )
    ):
        c = contour(decode(Path(item["audio"])))
        candidates = [(extend_sustained_bend(e, c, raw), m) for e, m in candidates]
    if strict_vibrato and kind == "vibrato":
        # A detrended oscillation with an octave excursion or a fragment
        # onset does not justify a written vibrato on this specific attack.
        x = (
            decode(Path(item["audio"]))
            if any(m["confidence"] >= THRESHOLDS[0] for _, m in candidates)
            else None
        )
        stable = []
        for event, mark in candidates:
            if x is None or mark["confidence"] < THRESHOLDS[0]:
                continue
            f = dict(zip(FEATURES, event.values))
            if f["peak"] > 0.75 or f["trough"] < -0.75 or abs(f["target"]) > 0.5:
                continue
            if f["attack"] < 0.5:
                continue
            attack = attack_anchors(x, event.note).get("attack35")
            grid = round(event.note.start / 0.125) * 0.125
            if attack is not None and clock_pass(event.note.start, grid, attack):
                stable.append((event, mark))
        candidates = stable
    row: Record = {
        "id": item["id"],
        "cohort": item["cohort"],
        "player": item.get("player"),
        "seconds": item["seconds"],
        "thresholds": {},
    }
    cached_sources: dict[tuple[NoteSpan, ...], Record] = {}
    cached_results: dict[tuple[int, ...], tuple[list[NoteSpan], list[Record]]] = {}
    # With unchanged notes and allocation every mark is independent. Render the
    # complete candidate set once and associate each printed onset with its
    # highest-confidence raw anchor on the exact fixed score grid.
    union = []
    if kind != "bend":
        marks = [m for _, m in candidates if m["confidence"] >= THRESHOLDS[0]]
        if marks:
            union = render(item, raw, marks, profile, source_for(item, raw))
            for n in union:
                matches = [
                    m["confidence"]
                    for m in marks
                    if m["pitch"] == n["pitch"] and abs(m["start"] - n["start"]) <= 0.063
                ]
                n["confidence"] = max(matches, default=0)
    for threshold in THRESHOLDS:
        selected = tuple(j for j, (_, m) in enumerate(candidates) if m["confidence"] >= threshold)
        if selected not in cached_results:
            notes, marks = merge_candidates(raw, [candidates[j] for j in selected], kind)
            written = []
            if kind != "bend":
                written = [n for n in union if n["confidence"] >= threshold]
            elif marks:
                key = tuple(notes)
                if key not in cached_sources:
                    cached_sources[key] = source_for(item, notes)
                written = render(item, notes, marks, profile, cached_sources[key])
            cached_results[selected] = (notes, written)
        notes, written = cached_results[selected]
        row["thresholds"][str(threshold)] = {
            "written": written,
            "raw_candidates": len(selected),
            "onset100": count_marks(item, written, kind, 0.1),
            "onset50": count_marks(item, written, kind, 0.05),
            "blocks100": block_counts(item, written, kind, 0.1, False)
            if "beats" not in item
            else [],
            "blocks50": block_counts(item, written, kind, 0.05, False)
            if "beats" not in item
            else [],
            "note_onset": note_count(item, notes, False) if "reference" in item else None,
            "note_interval": note_count(item, notes, True) if "reference" in item else None,
        }
    row["baseline_note_onset"] = note_count(item, raw, False) if "reference" in item else None
    row["baseline_note_interval"] = note_count(item, raw, True) if "reference" in item else None
    return row


def metrics(rows: list[Record], threshold: str, rule: str) -> Record:
    counts = [r["thresholds"][threshold][rule] for r in rows]
    m = summarize(counts)
    tp, fp = m["tp"], m["fp"]
    f1s = [summarize([v])["f1"] for v in counts]
    m.update(
        {
            "baseline_f1": 0,
            "precision95": [
                float(beta.ppf(0.025, tp, fp + 1)) if tp else 0,
                float(beta.ppf(0.975, tp + 1, fp)) if fp else 1,
            ]
            if tp + fp
            else None,
            "mean_f1": float(np.mean(f1s)),
            "sd_f1": float(np.std(f1s)),
            "paired95": bootstrap(counts)["micro"],
        }
    )
    blocks = [b for r in rows for b in r["thresholds"][threshold][rule.replace("onset", "blocks")]]
    if blocks:
        m["paired16s95"] = bootstrap(blocks)["micro"]
    if rows[0].get("player"):
        groups: dict[str, list[Record]] = defaultdict(list)
        for r, c in zip(rows, counts):
            groups[r["player"]].append(c)
        sums = [
            {k: sum(c[k] for c in group) for k in ("tp", "fp", "fn", "seconds")}
            for group in groups.values()
        ]
        m["paired_player95"] = bootstrap(sums)["micro"]
    return m


def summarize_validation(rows: list[Record], kind: str) -> Record:
    groups: dict[str, list[Record]] = defaultdict(list)
    for row in rows:
        groups[row["cohort"]].append(row)
    result: Record = {}
    for t in map(str, THRESHOLDS):
        detail = {
            k: {rule: metrics(v, t, rule) for rule in ("onset100", "onset50")}
            for k, v in groups.items()
        }
        positives = ["test-p2-di", "test-p2-amp"] + (["test-oslo"] if kind == "bend" else [])
        negatives = ["test-idmt-negative", "P2-exercises"]
        passed = all(
            detail[c][rule]["precision"] >= 0.9
            and (
                detail[c][rule].get("paired_player95")
                or detail[c][rule].get("paired16s95")
                or detail[c][rule]["paired95"]
            )[0]
            > 0
            for c in positives
            for rule in ("onset100", "onset50")
        ) and all(detail[c]["onset50"]["fp_per_min"] <= 0.5 for c in negatives)
        # Chord exercises must abstain independently of the aggregate control rate.
        chord_marks = sum(
            len(r["thresholds"][t]["written"])
            for r in groups["P2-exercises"]
            if "chords" in r["id"]
        )
        note_guard = {}
        for name in ("test-p2-di", "test-p2-amp", "P2-exercises"):
            cohort = groups[name]
            for rule in ("note_onset", "note_interval"):
                a = summarize([r["baseline_" + rule] for r in cohort])
                b = summarize([r["thresholds"][t][rule] for r in cohort])
                note_guard[name + ":" + rule] = {
                    "baseline_f1": a["f1"],
                    "merged_f1": b["f1"],
                    "delta": b["f1"] - a["f1"],
                }
        passed = (
            passed
            and chord_marks == 0
            and (kind != "bend" or note_guard["P2-exercises:note_onset"]["delta"] >= -0.005)
        )
        result[t] = {
            "cohorts": detail,
            "chord_marks": chord_marks,
            "note_guard": note_guard,
            "validation_pass": passed,
        }
    return result


def many_item(job: tuple[Record, Record, Record, tuple[str, ...]]) -> dict[str, Record]:
    item, model, profile, kinds = job
    return {kind: item_eval((item, model, profile, kind)) for kind in kinds}


def run_all(
    input_path: Path, model_path: Path, output: Path, kinds: tuple[str, ...], workers: int
) -> None:
    model = load_model(model_path)
    data = items(input_path)
    profile = json.loads((Path(__file__).parents[1] / "profiles/band-live.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[Record]] = {kind: [] for kind in kinds}
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(many_item, (r, model, profile, kinds)) for r in data]
        for i, future in enumerate(as_completed(jobs), 1):
            for kind, row in future.result().items():
                rows[kind].append(row)
                dest = output / kind / "items" / row["cohort"] / (row["id"] + ".json")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps(row))
            if i % 10 == 0 or i == len(data):
                print(i, len(data), row["cohort"], row["id"], flush=True)
    for kind, values in rows.items():
        values.sort(key=lambda r: (r["cohort"], r["id"]))
        dest = output / kind
        (dest / "per-item.json").write_text(json.dumps(values, indent=2))
        (dest / "summary.json").write_text(json.dumps(summarize_validation(values, kind), indent=2))


def strict_vibrato_item(job: tuple[Record, Record, Record, str]) -> Record:
    return item_eval(job, strict_vibrato=True)


def run(
    input_path: Path,
    model_path: Path,
    output: Path,
    kind: str,
    workers: int,
    strict_vibrato: bool = False,
) -> None:
    model = load_model(model_path)
    data = items(input_path)
    profile = json.loads((Path(__file__).parents[1] / "profiles/band-live.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for i, row in enumerate(
            pool.map(
                strict_vibrato_item if strict_vibrato else item_eval,
                [(r, model, profile, kind) for r in data],
            ),
            1,
        ):
            rows.append(row)
            per_item = output / "items" / row["cohort"] / (row["id"] + ".json")
            per_item.parent.mkdir(parents=True, exist_ok=True)
            per_item.write_text(json.dumps(row))
            if i % 10 == 0 or i == len(data):
                print(kind, i, len(data), flush=True)
    (output / "per-item.json").write_text(json.dumps(rows, indent=2))
    (output / "summary.json").write_text(json.dumps(summarize_validation(rows, kind), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("features", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("kind", choices=(*CLASSES, "all"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--strict-vibrato", action="store_true")
    args = p.parse_args()
    if args.kind == "all":
        run_all(args.features, args.model, args.output, CLASSES, args.workers)
    else:
        run(args.features, args.model, args.output, args.kind, args.workers, args.strict_vibrato)
