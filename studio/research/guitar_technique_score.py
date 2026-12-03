"""Paired raw and actual TAB technique scoring on a fixed, label-free grid."""

import argparse
import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from acoustic.features import RATE, Audio
from acoustic.guitar_string_evidence import add_string_evidence
from acoustic.guitar_technique_features import Candidate
from acoustic.guitar_techniques import METHOD, technique_scores
from acoustic.note_model import BasicPitch, NoteSpan
from acoustic.source_evidence import SourceEvidence
from acoustic.structure import rank_phrases
from acoustic.transcription import GridTranscriber
from acoustic.transcription_media import decode
from arrangement.allocation import arrange, parts
from arrangement.score.guitar_marks import LABELS
from arrangement.score.notation import score_xml
from arrangement.score.tablature import tab_xml
from research.guitar_technique import KINDS, count, extract_item, load, pairs, summarize

Record = dict[str, Any]


class CachedBasicPitch(BasicPitch):
    """Reuse the measured current default's raw candidates, not oracle notes."""

    def __init__(self, notes: list[NoteSpan]):
        self.notes = notes

    def predict(
        self,
        x: Audio,
        *,
        family: str | None = None,
        guitar_baseline: list[NoteSpan] | None = None,
        guitar_from_mix: bool = False,
    ) -> list[NoteSpan]:
        assert family == "guitar"
        if guitar_baseline is not None:
            guitar_baseline.extend(self.notes)
        return self.notes


def raw_marks(item: Record) -> list[Record]:
    marks = []
    for row in item["candidates"]:
        note = NoteSpan(**row["note"])
        scores = technique_scores(Candidate(note, tuple(row["features"])))
        if scores:
            marks.append({**asdict(note), "kinds": sorted(scores)})
    return marks


def fixed_grid(seconds: float) -> list[Record]:
    # 120 BPM, 4/4, 16th notes. No label-derived alignment or tempo.
    timeline = []
    for index, start in enumerate(np.arange(0, seconds, 2.0), 1):
        end = min(float(start + 2), seconds)
        ticks = [float(t) for t in np.arange(start, end - 1e-8, 0.125)]
        if not ticks:
            continue
        timeline.append(
            {
                "bar": index,
                "start": float(start),
                "end": end,
                "beats": ticks[::4],
                "cell_starts": ticks,
            }
        )
    return timeline


def tab_notes(xml: bytes, classify: Callable[[str], str | None] | None = None) -> list[Record]:
    """Read printed note intervals, chord onsets and ties from actual TAB XML."""
    root = ET.fromstring(xml)
    divisions = int(root.findtext("./part/measure/attributes/divisions", "1"))
    labels = {v: k for k, v in LABELS.items()}
    cursor = 0.0
    open_notes: dict[int, Record] = {}
    notes: list[Record] = []
    previous_start = 0.0
    for measure in root.findall("./part/measure"):
        # On this fixed grid every duration is a quarter-note fraction at 120 BPM.
        for note in measure.findall("note"):
            duration = int(note.findtext("duration", "0")) / divisions * 0.5
            if note.find("chord") is None:
                previous_start = cursor
                cursor += duration
            start = previous_start
            pitch_el = note.find("pitch")
            if pitch_el is None:
                continue
            pitch = (
                12 * (int(pitch_el.findtext("octave", "0")) + 1)
                + {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[
                    pitch_el.findtext("step", "")
                ]
                + int(pitch_el.findtext("alter", "0"))
            )
            tie = {el.get("type") for el in note.findall("tie")}
            kinds = [
                kind
                for el in note.findall("notations/technical/other-technical")
                if el.text is not None
                and (kind := (classify(el.text) if classify else labels.get(el.text))) is not None
            ]
            if "stop" in tie and pitch in open_notes:
                previous = open_notes[pitch]
                previous["end"] = start + duration
                previous["kinds"].extend(k for k in kinds if k not in previous["kinds"])
            else:
                previous = {"pitch": pitch, "start": start, "end": start + duration, "kinds": kinds}
                notes.append(previous)
            if "start" in tie:
                open_notes[pitch] = previous
            else:
                open_notes.pop(pitch, None)
    return notes


def score_item(item: Record, profile: Record, output: Path, tabcnn: bool = False) -> list[Record]:
    x = decode(Path(item["audio"]))
    timeline = fixed_grid(len(x) / RATE)
    result = GridTranscriber(
        CachedBasicPitch([NoteSpan(**n) for n in item["raw_notes"]]),
        dedicated_guitar=True,
        guitar_palm_mute=True,
    ).transcribe("guitar", "user_supplied", x, timeline, 4, 4)
    evidence = SourceEvidence(x, timeline)
    evidence.add_track(result)
    phrases = evidence.phrases
    if tabcnn:
        add_string_evidence(Path(item["audio"]), phrases, timeline)
    rank_phrases(phrases, timeline)
    source = {
        "title": item["id"],
        "tempo": 120,
        "beats_per_bar": 4,
        "steps_per_beat": 4,
        "timeline": timeline,
        "phrases": phrases,
        "guitar_palm_mute": True,
    }
    return render_source(item["id"], source, profile, output)


def render_saved_item(item: Record, profile: Record, output: Path, saved: Path) -> list[Record]:
    """Render the unchanged frozen source using only the accepted detector classes."""
    source = json.loads(saved.read_text())
    if source["title"] != item["id"] or abs(source["timeline"][-1]["end"] - item["seconds"]) > 1e-6:
        raise ValueError(f"Saved evaluation source does not match {item['id']}")
    for phrase in source["phrases"]:
        marks = [
            mark for mark in phrase.get("guitar_technique_evidence", []) if mark["kind"] in LABELS
        ]
        if marks:
            if any(mark.get("method") != METHOD for mark in marks):
                raise ValueError(
                    "Reanalyze the dedicated recording; saved marks lack the source gate"
                )
            phrase["guitar_technique_evidence"] = marks
        else:
            phrase.pop("guitar_technique_evidence", None)
    # Labelled dedicated-recording evaluation explicitly opts in, including
    # pre-option v2 saved evidence. The product never opts in old sessions.
    source["guitar_palm_mute"] = True
    return render_source(item["id"], source, profile, output)


def render_source(name: str, source: Record, profile: Record, output: Path) -> list[Record]:
    base = deepcopy(source)
    for p in base["phrases"]:
        p.pop("guitar_technique_evidence", None)
    rows = arrange(source, profile)
    assert rows == arrange(base, profile), "Technique evidence changed arrangement"
    tracks = list(parts(source, profile, rows))
    output.mkdir(parents=True, exist_ok=True)
    (output / "source.json").write_text(json.dumps(source, indent=2))
    notes = []
    for index, track in enumerate(tracks):
        if track[0]["instrument"] != "guitar":
            continue
        xml = tab_xml(score_xml(name, 120, [track], rows, source, True), "guitar")
        baseline = tab_xml(score_xml(name, 120, [track], rows, base, True), "guitar")
        written = tab_notes(xml)
        control = tab_notes(baseline)
        assert not any(n["kinds"] for n in control)
        assert [{**n, "kinds": []} for n in written] == control
        (output / f"P{index + 1}.tab.musicxml").write_bytes(xml)
        (output / f"P{index + 1}.base.tab.musicxml").write_bytes(baseline)
        notes.extend(written)
    return [n for n in notes if n["kinds"]]


def bootstrap(rows: list[Record], samples: int = 2000) -> Record:
    """Recording-paired interval for absolute F1 change from no technique marks."""
    if not rows:
        return {"micro": [0.0, 0.0], "macro": [0.0, 0.0]}
    rng = np.random.default_rng(20261203)
    counts = np.array([[r["tp"], r["fp"], r["fn"]] for r in rows])
    indices = rng.integers(0, len(rows), size=(samples, len(rows)))
    tp, fp, fn = counts[indices].sum(axis=1).T
    micros = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
    chart_f1 = 2 * counts[:, 0] / np.maximum(1, 2 * counts[:, 0] + counts[:, 1] + counts[:, 2])
    macros = chart_f1[indices].mean(axis=1)
    return {
        "micro": np.quantile(micros, [0.025, 0.975]).tolist(),
        "macro": np.quantile(macros, [0.025, 0.975]).tolist(),
    }


def block_counts(
    item: Record, estimated: list[Record], kind: str, tolerance: float, interval: bool
) -> list[Record]:
    """Fixed 16-second blocks preserve globally paired events and FP attribution."""
    cuts = max(1, int(np.ceil(item["seconds"] / 16)))
    rows: list[Record] = [
        {"tp": 0, "fp": 0, "fn": 0, "seconds": min(16.0, item["seconds"] - 16 * j)}
        for j in range(cuts)
    ]
    ref = [n for n in item["reference"] if kind in n["kinds"]]
    est = [n for n in estimated if kind in n["kinds"]]
    matched = pairs(ref, est, tolerance, interval)
    ri, ei = {a for a, _ in matched}, {b for _, b in matched}
    for i, r in enumerate(ref):
        j = min(cuts - 1, max(0, int(r["start"] // 16)))
        rows[j]["tp" if i in ri else "fn"] += 1
    for i, e in enumerate(est):
        if i not in ei:
            j = min(cuts - 1, max(0, int(e["start"] // 16)))
            rows[j]["fp"] += 1
    return rows


def evaluate(
    items: list[Record],
    output: Path,
    tolerance: float,
    profile: Record | None,
    tabcnn: bool = False,
    saved_sources: Path | None = None,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    per_item = []
    blocks: dict[tuple[str, str, str], list[Record]] = {}
    for item in items:
        marks = raw_marks(item)
        endpoints = {"raw": marks}
        if profile is not None:
            destination = output / "scores" / item["id"]
            endpoints["tab"] = (
                render_saved_item(
                    item, profile, destination, saved_sources / item["id"] / "source.json"
                )
                if saved_sources is not None
                else score_item(item, profile, destination, tabcnn)
            )
        row: Record = {
            "id": item["id"],
            "seconds": item["seconds"],
            "endpoints": {},
            "marks": endpoints,
        }
        for endpoint, predictions in endpoints.items():
            row["endpoints"][endpoint] = {
                kind: {
                    "onset": count(item, predictions, kind, tolerance),
                    "interval": count(item, predictions, kind, tolerance, True),
                }
                for kind in KINDS
            }
            for rule in ("onset", "interval"):
                per_kind = [
                    block_counts(item, predictions, kind, tolerance, rule == "interval")
                    for kind in KINDS
                ]
                for kind, counts in zip(KINDS, per_kind):
                    blocks.setdefault((endpoint, kind, rule), []).extend(counts)
                joint = [
                    {k: sum(c[k] for c in cells) for k in ("tp", "fp", "fn")}
                    | {"seconds": cells[0]["seconds"]}
                    for cells in zip(*per_kind)
                ]
                blocks.setdefault((endpoint, "all", rule), []).extend(joint)
        per_item.append(row)
        print(item["id"], {e: len(p) for e, p in endpoints.items()}, flush=True)
    results: Record = {}
    for endpoint in per_item[0]["endpoints"] if per_item else []:
        results[endpoint] = {}
        for kind in (*KINDS, "all"):
            results[endpoint][kind] = {}
            for rule in ("onset", "interval"):
                if kind == "all":
                    rows = []
                    for item in per_item:
                        c = item["endpoints"][endpoint]
                        rows.append(
                            {k: sum(c[tech][rule][k] for tech in KINDS) for k in ("tp", "fp", "fn")}
                            | {"seconds": item["seconds"]}
                        )
                else:
                    rows = [i["endpoints"][endpoint][kind][rule] for i in per_item]
                f1 = [summarize([r])["f1"] for r in rows]
                positive = [f for r, f in zip(rows, f1) if r["tp"] + r["fn"] > 0]
                results[endpoint][kind][rule] = {
                    **summarize(rows),
                    "macro_f1": float(np.mean(f1)),
                    "positive_recording_macro_f1": float(np.mean(positive)) if positive else None,
                    "sd_f1": float(np.std(f1)),
                    "paired95": bootstrap(rows),
                    "paired16s95": bootstrap(blocks[endpoint, kind, rule]),
                    "baseline": summarize(
                        [{**r, "tp": 0, "fp": 0, "fn": r["tp"] + r["fn"]} for r in rows]
                    ),
                }
    (output / "per-item.json").write_text(json.dumps(per_item, indent=2))
    (output / "summary.json").write_text(json.dumps(results, indent=2))


def separation_replay(round2: Path, output: Path) -> None:
    """Replay already separated guitar stems without inventing technique labels."""
    output.mkdir(parents=True, exist_ok=True)
    model = BasicPitch()
    rows = []
    for track in sorted((round2 / "rendered/test").iterdir()):
        if not track.is_dir():
            continue
        paths = {
            "rendered_reference": track / "guitar.wav",
            "bs_roformer": round2
            / "runs/test"
            / track.name
            / "bs-roformer-sw-fixed-installed/guitar.wav",
            "mega53": round2 / "runs/test" / track.name / "mvsep-mega-53/guitar.wav",
        }
        for condition, path in paths.items():
            if not path.is_file():
                continue
            item = extract_item(model, path, [], track.name, None)
            marks = raw_marks(item)
            row = {
                "id": track.name,
                "condition": condition,
                "path": str(path),
                "sha256": item["audio_sha256"],
                "seconds": item["seconds"],
                "marks": marks,
            }
            rows.append(row)
            print(track.name, condition, len(marks), flush=True)
    (output / "per-item.json").write_text(json.dumps(rows, indent=2))
    summary = {}
    for condition in sorted({row["condition"] for row in rows}):
        group = [r for r in rows if r["condition"] == condition]
        seconds = sum(r["seconds"] for r in group)
        marks_by_kind = {
            kind: sum(kind in mark["kinds"] for r in group for mark in r["marks"])
            for kind in LABELS
        }
        summary[condition] = {
            "tracks": len(group),
            "seconds": seconds,
            "marks": marks_by_kind,
            "marks_per_minute": {k: n / max(seconds / 60, 1e-9) for k, n in marks_by_kind.items()},
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--tabcnn", action="store_true")
    parser.add_argument("--saved-sources", type=Path)
    parser.add_argument("--separation-replay", action="store_true")
    args = parser.parse_args()
    if args.separation_replay:
        separation_replay(args.features, args.output)
        return
    profile = json.loads(args.profile.read_text()) if args.profile else None
    evaluate(
        load(args.features),
        args.output,
        args.tolerance,
        profile,
        args.tabcnn,
        args.saved_sources,
    )


if __name__ == "__main__":
    main()
