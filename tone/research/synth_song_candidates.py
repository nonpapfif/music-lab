"""Rerank existing song candidate renders and export new audition-only copies."""

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from minifreak_lab._file_hash import sha
from minifreak_lab.match_features import distance, measure, read_wav
from minifreak_lab.match_midi import read_midi
from minifreak_lab.match_search_features import classify_sound, measure_search, search_components
from minifreak_lab.matcher import _align
from research.synth_rank_eval import METHODS, score


def export(root: Path, output: Path, method: str) -> None:
    output.mkdir(parents=True, exist_ok=False)
    groups = json.loads((root / "groups.json").read_text())
    for group in groups:
        midi = Path(group["midi"])
        reference = midi.parent / "match/inputs/reference.wav"
        phrase = read_midi(midi)
        audio, rate = read_wav(reference, 48000)
        features = measure(audio, rate, phrase.note_spans)
        profile = measure_search(features)
        rows: dict[str, Any] = {}
        components = {}
        for row in group["factory"]:
            raw = Path(row["entry"]["entry"]).parent / "raw.wav"
            try:
                candidate = measure(
                    _align(read_wav(raw, rate)[0], audio.shape[1]), rate, phrase.note_spans
                )
            except ValueError:
                continue
            rows[row["key"]] = row
            components[row["key"]] = search_components(
                features, candidate, profile, measure_search(candidate)
            )
        if not rows:
            continue
        class_scores = classify_sound(components, {key: r["label"] for key, r in rows.items()})
        for key, row in rows.items():
            components[key]["class"] = class_scores[row["label"]]
        ranked = sorted(rows, key=lambda key: score(components[key], METHODS[method]))
        destination = output / group["name"]
        destination.mkdir()
        record: dict[str, Any] = {
            "reference": str(reference),
            "reference_sha256": sha(reference),
            "midi": str(midi),
            "midi_sha256": sha(midi),
            "score_method": method,
            "class_distances": class_scores,
            "fresh_plugin_validation": False,
            "human_listening": "pending",
            "factory": [],
        }
        for index, key in enumerate(ranked[:3], 1):
            row = rows[key]
            entry = Path(row["entry"]["entry"]).parent
            preset = destination / f"{index:02}-factory.vstpreset"
            wav = destination / f"{index:02}-factory.wav"
            shutil.copyfile(entry / "rendered.vstpreset", preset)
            shutil.copyfile(entry / "raw.wav", wav)
            record["factory"].append(
                {
                    "rank": index,
                    "name": row["name"],
                    "source": row["source"],
                    "preset": str(preset),
                    "preset_sha256": sha(preset),
                    "wav": str(wav),
                    "ranking_score": score(components[key], METHODS[method]),
                    "baseline_score": components[key]["baseline"],
                }
            )
        # Replay available edits only for the selected source, retaining the baseline
        # fine score. This is a cached candidate, not a fresh optimization run.
        best_score = components[ranked[0]]["baseline"]
        chosen = None
        for row in group["edits"]:
            if row["target"] != ranked[0]:
                continue
            raw = Path(row["entry"]["entry"]).parent / "raw.wav"
            try:
                candidate = measure(
                    _align(read_wav(raw, rate)[0], audio.shape[1]), rate, phrase.note_spans
                )
            except ValueError:
                continue
            value = float(distance(features, candidate)["score"])
            if value < best_score:
                chosen, best_score = row, value
        if chosen is not None:
            entry = Path(chosen["entry"]["entry"]).parent
            preset = destination / "refined-cached.vstpreset"
            wav = destination / "refined-cached.wav"
            shutil.copyfile(entry / "rendered.vstpreset", preset)
            shutil.copyfile(entry / "raw.wav", wav)
            record["refined"] = {
                "preset": str(preset),
                "preset_sha256": sha(preset),
                "wav": str(wav),
                "edits": chosen["entry"]["inputs"]["edits"],
                "baseline_score": best_score,
            }
        (destination / "candidates.json").write_text(json.dumps(record, indent=2))
        print(group["name"], rows[ranked[0]]["name"], best_score, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", required=True, choices=METHODS)
    args = parser.parse_args()
    export(args.root, args.output, args.method)
