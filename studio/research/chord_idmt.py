"""Held-out IDMT isolated keyboard/synth chord probe on the authored 2 s clock."""

import argparse
import copy
import hashlib
import json
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.chord_estimation import (
    ChordSettings,
    HarmonyAudio,
    apply_chord_path,
    chord_boundaries,
    decode_chords,
    model_logits,
    note_features,
    rotated_features,
)
from acoustic.chord_model import WEIGHTS
from acoustic.chord_refinement import apply_refined_path, decode_with_notes, learned_scores
from acoustic.features import RATE
from acoustic.media import decode
from research.chord_accuracy import Record, adjusted_reference, digest, markings, metrics, write
from research.chord_idmt_activation import bounded_predict
from research.chord_round2 import load_selection, report_rows, verify_frozen

MD5 = "af2239fcc468ce653c9d9350ceaa3eb5"
SOURCE = "https://zenodo.org/records/7544213"


def run(experiment: Path) -> None:
    archive = experiment / "datasets/idmt/verified-download.zip"
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != MD5:
            raise ValueError("IDMT archive checksum mismatch")
    config, weights, note_weights = load_selection(experiment / "round2-selection/product")
    output = experiment / "round2-test/idmt"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(archive) as z:
        lab = z.read("IDMT-SMT-CHORDS/non_guitar/non_guitar_annotation.lab").decode("utf-8")
        reference: list[list[Any]] = [
            [float(a), float(b), label]
            for a, b, label in (line.split() for line in lab.splitlines() if line.strip())
        ]
        end = float(reference[-1][1])
        for name in sorted(z.namelist()):
            if "/non_guitar/" not in name or not name.endswith(".wav"):
                continue
            item = Path(name).stem
            rowfile = output / f"{item}.json"
            if rowfile.exists():
                rows.append(json.loads(rowfile.read_text()))
                continue
            audio_file = output / Path(name).name
            if not audio_file.exists():
                with z.open(name) as src, audio_file.open("wb") as dest:
                    while block := src.read(1 << 20):
                        dest.write(block)
            audio = decode(audio_file)[: round(end * RATE)]
            duration = len(audio) / RATE
            # No estimated musical beat is meaningful for isolated chord labels.
            # The authored sequence changes every 2 s; use a common fixed 4-step grid.
            timeline = [
                {
                    "bar": i + 1,
                    "start": float(a),
                    "end": min(float(a + 2), duration),
                    "cell_starts": np.arange(a, min(a + 2, duration), 0.125).tolist(),
                }
                for i, a in enumerate(np.arange(0, duration, 2.0))
            ]
            source = {
                "tempo": 120.0,
                "beats_per_bar": 4,
                "steps_per_beat": 4,
                "timeline": timeline,
                "key_candidate": None,
            }
            evidence = HarmonyAudio(audio)
            clock = chord_boundaries(source)
            chroma, bass, strength = evidence.features(clock)
            family = "synth" if "pad" in item.lower() or "organ" in item.lower() else "keys"
            spans = [
                asdict(n) for n in bounded_predict(audio, family, output / "activations" / item)
            ]
            notes, low = note_features([{"name": family, "model_notes": spans}], clock)
            features = {
                "chroma": chroma,
                "bass": bass,
                "strength": strength,
                "note_chroma": notes,
                "note_bass": low,
            }
            baseline = copy.deepcopy(source)
            base = ChordSettings(
                bass_weight=0.0, key_weight=0.12, seventh_bias=-0.02, switch_cost=0.16
            )
            path = decode_chords(
                chroma,
                bass,
                strength,
                None,
                base,
                0.01 * model_logits(rotated_features(chroma, bass), np.asarray(WEIGHTS)),
            )
            apply_chord_path(baseline, path, chroma)
            candidate = copy.deepcopy(source)
            if notes.any():
                path = decode_with_notes(
                    candidate, features, config, *learned_scores(features, weights, note_weights)
                )
                apply_refined_path(candidate, path, features, config)
            else:
                candidate = copy.deepcopy(baseline)
            ref = adjusted_reference(reference, duration)
            row: Record = {
                "id": item,
                "group": item,
                "role": family,
                "audio_sha256": digest(audio_file),
                "source_url": SOURCE,
                "duration": duration,
                "master": metrics(ref, markings(baseline)),
                "candidate": metrics(ref, markings(candidate)),
                "estimate": markings(candidate),
                "reference": ref,
            }
            write(rowfile, row)
            rows.append(row)
            print(item, row["master"]["sevenths"], row["candidate"]["sevenths"], flush=True)
    report_rows(output, rows, ("master",))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    verify_frozen(args.experiment)
    run(args.experiment)


if __name__ == "__main__":
    main()
