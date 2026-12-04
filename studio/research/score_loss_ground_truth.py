"""Evaluate the complete Studio note-to-arranged-MIDI path on a scored manifest.

Run from studio/ with --manifest, --output, --split and --steps-per-beat.
Reuse --source-root to hold the audio analysis constant when comparing an arrangement change.
Manifest entries have id, part, split, source, source_sha256, label, label_sha256, and
reference (pitch, start, end in source-local seconds).
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pretty_midi
from scipy.optimize import linear_sum_assignment

from acoustic.analyzer import AudioAnalyzer
from acoustic.note_model import NoteSpan
from acoustic.quality_fixture import Attack, note_metrics
from arrangement.allocation import arrange, parts
from arrangement.domain import Record
from arrangement.score.playback import midi

ROOT = Path(__file__).resolve().parents[1]
ONSET_TOLERANCE = 0.05


def attack_groups(notes: list[NoteSpan]) -> list[list[NoteSpan]]:
    """Use the earliest onset and a non-chaining 50-ms chord window."""
    groups: list[list[NoteSpan]] = []
    for note in sorted(notes, key=lambda n: n.start):
        if groups and note.start - groups[-1][0].start <= ONSET_TOLERANCE:
            groups[-1].append(note)
        else:
            groups.append([note])
    return groups


def interval_metrics(reference: list[NoteSpan], prediction: list[NoteSpan]) -> Record:
    """Exact MIDI pitch, 50-ms onset; offset within max(50 ms, 20% duration)."""
    matches = 0
    for pitch in {n.pitch for n in reference} & {n.pitch for n in prediction}:
        ref = [n for n in reference if n.pitch == pitch]
        pred = [n for n in prediction if n.pitch == pitch]
        starts = np.abs(np.array([n.start for n in ref])[:, None] - [n.start for n in pred])
        stops = np.abs(np.array([n.end for n in ref])[:, None] - [n.end for n in pred])
        offset = np.maximum(0.05, [0.2 * (n.end - n.start) for n in ref])[:, None]
        valid = (starts <= ONSET_TOLERANCE) & (stops <= offset)
        rows, cols = linear_sum_assignment(np.where(valid, 0, 1))
        matches += int(valid[rows, cols].sum())
    return {
        "reference": len(reference),
        "estimated": len(prediction),
        "matches": matches,
        "precision": matches / max(1, len(prediction)),
        "recall": matches / max(1, len(reference)),
        "f1": 2 * matches / max(1, len(reference) + len(prediction)),
    }


def fidelity(reference: list[NoteSpan], prediction: list[NoteSpan]) -> Record:
    """Pair distinct same-class pitches one-to-one within matched attack groups for register MAE."""
    ref_groups = attack_groups(reference)
    pred_groups = attack_groups(prediction)
    chord_cover = []
    register: list[int] = []
    if ref_groups and pred_groups:
        delta = np.abs(
            np.array([g[0].start for g in ref_groups])[:, None] - [g[0].start for g in pred_groups]
        )
        valid = delta <= ONSET_TOLERANCE
        invalid = min(len(ref_groups), len(pred_groups)) + 1
        left, right = linear_sum_assignment(np.where(valid, delta, invalid))
        for i, j in zip(left, right):
            if not valid[i, j]:
                continue
            expected = {n.pitch for n in ref_groups[i]}
            found = {n.pitch for n in pred_groups[j]}
            pcs = {n % 12 for n in expected}
            observed = {n % 12 for n in found}
            if len(pcs) >= 2:
                chord_cover.append(len(pcs & observed) / len(pcs | observed))
            for pitch_class in pcs & observed:
                ref = sorted(n for n in expected if n % 12 == pitch_class)
                pred = sorted(n for n in found if n % 12 == pitch_class)
                distances = np.abs(np.array(ref)[:, None] - pred)
                a, b = linear_sum_assignment(distances)
                register.extend(int(distance) for distance in distances[a, b])
    return {
        "pitch_onset": note_metrics(
            [Attack(n.pitch, n.start) for n in reference],
            [Attack(n.pitch, n.start) for n in prediction],
            ONSET_TOLERANCE,
        ),
        "pitch_onset_offset": interval_metrics(reference, prediction),
        "pitch_class_onset": note_metrics(
            [Attack(n.pitch % 12, n.start) for n in reference],
            [Attack(n.pitch % 12, n.start) for n in prediction],
            ONSET_TOLERANCE,
        ),
        "attack_group_onset": note_metrics(
            [Attack(0, g[0].start) for g in ref_groups],
            [Attack(0, g[0].start) for g in pred_groups],
            ONSET_TOLERANCE,
        ),
        "matched_chord_pitch_class_jaccard": (float(np.mean(chord_cover)) if chord_cover else None),
        "matched_chord_groups": len(chord_cover),
        "matched_pitch_class_register_mae": float(np.mean(register)) if register else None,
        "matched_register_samples": len(register),
    }


def read_midi(path: Path) -> list[NoteSpan]:
    song = pretty_midi.PrettyMIDI(str(path))
    return [
        NoteSpan(n.pitch, n.start, n.end, 1.0)
        for instrument in song.instruments
        if not instrument.is_drum
        for n in instrument.notes
    ]


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(item: Record, output: Path, steps: int, source_root: Path | None) -> Record:
    path = Path(item["source"])
    label = Path(item["label"])
    if file_hash(path) != item["source_sha256"] or file_hash(label) != item["label_sha256"]:
        raise ValueError(f"Input checksum mismatch: {item['id']}")
    output.mkdir(parents=True, exist_ok=True)
    source_path = source_root / item["id"] / "analysis/source.json" if source_root else None
    if source_path:
        source = json.loads(source_path.read_text())
        if source["steps_per_beat"] != steps or source["mix_sha256"] != item["source_sha256"]:
            raise ValueError("Source reuse requires the same resolved grid and audio identity")
    else:
        part = item["part"]
        if part == "keyboard":
            part = "synth" if 80 <= item["program"] <= 95 else "keys"
        source = AudioAnalyzer().analyze(
            path,
            output / "analysis",
            steps_per_beat=steps,
            stems={part: path},
            tsumugi_synth=False,
        )
    reference = [NoteSpan(n["pitch"], n["start"], n["end"], 1.0) for n in item["reference"]]
    if not reference:
        raise ValueError(f"No annotated notes: {item['id']}")
    raw = [NoteSpan(**n) for n in source["tracks"][0]["model_notes"]]
    if not raw and source["note_model_status"] != "ready":
        raise ValueError("Basic Pitch is not available for the requested instrument")
    results = {}
    for profile_name in ("band-live", "six-piece"):
        profile = json.loads((ROOT / "profiles" / f"{profile_name}.json").read_text())
        decisions = arrange(source, profile)
        tracks = list(parts(source, profile, decisions))
        guide = output / f"{profile_name}.mid"
        guide.write_bytes(midi(source["tempo"], tracks, decisions, source))
        (output / f"{profile_name}-decisions.json").write_text(json.dumps(decisions, indent=2))
        results[profile_name] = fidelity(reference, read_midi(guide))
    return {
        "id": item["id"],
        "dataset": item["dataset"],
        "part": item["part"],
        "group": item["group"],
        "split": item["split"],
        "steps": steps,
        "tempo": source["tempo"],
        "source_sha256": item["source_sha256"],
        "label_sha256": item["label_sha256"],
        "raw": fidelity(reference, raw),
        "profiles": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("tune", "test"))
    parser.add_argument("--steps-per-beat", required=True, type=int, choices=(1, 2, 4))
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args()
    items = [i for i in json.loads(args.manifest.read_text()) if i["split"] == args.split]
    for i, item in enumerate(items, 1):
        dest = args.output / item["id"]
        result = evaluate(item, dest, args.steps_per_beat, args.source_root)
        (dest / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"{i}/{len(items)} {item['id']}", flush=True)


if __name__ == "__main__":
    main()
