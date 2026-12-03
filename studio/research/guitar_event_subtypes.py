"""Independent pYIN plateau measurements inside IDMT human-labelled intervals."""

import argparse
import json
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from acoustic.features import RATE, Audio
from acoustic.transcription_media import decode
from research.guitar_technique import pairs

Record = dict[str, Any]


def measured_label(x: Audio, ref: Record, kind: str) -> tuple[str | None, Record]:
    clip = x[round(ref["start"] * RATE) : round(ref["end"] * RATE)]
    if len(clip) < 1024:
        return None, {}
    anchor = 440 * 2 ** ((ref["pitch"] - 69) / 12)
    f0, _, _ = librosa.pyin(
        clip,
        sr=RATE,
        fmin=max(45, anchor / 1.6),
        fmax=min(2000, anchor * 1.6),
        frame_length=1024,
        hop_length=110,
    )
    rel = 69 + 12 * np.log2(f0 / 440) - ref["pitch"]
    stable = []
    for i in range(8, len(rel) - 16, 4):
        segment = rel[i : i + 16]
        if np.isfinite(segment).sum() < 14:
            continue
        p = segment[np.isfinite(segment)]
        if np.ptp(p) <= 0.3:
            stable.append(float(np.median(p)))
    targets = [p for p in stable if abs(p) >= 0.5]
    if not targets:
        return None, {"stable_windows": len(stable)}
    target = max(targets) if kind == "bend" else targets[-1]
    final = stable[-1]
    details = {"target_semitones": target, "final_semitones": final, "stable_windows": len(stable)}
    if kind == "slide":
        return ("Slide up" if target > 0 else "Slide down"), details
    if round(target) not in (1, 2) or abs(target - round(target)) > 0.35:
        return None, details
    return ("Bend 1/2" if round(target) == 1 else "Bend full") + (
        " + release" if abs(final) < 0.35 else ""
    ), details


def evaluate(experiment: Path, threshold: str) -> list[Record]:
    data = json.loads((experiment / "train-score/per-item.json").read_text())
    output = []
    for row in data:
        kind = row["kind"]
        if "idmt" not in row["cohort"] or kind not in ("bend", "slide"):
            continue
        refs = [n for n in row["reference"] if kind in n["kinds"]]
        preds = row["thresholds"][threshold]["written"]
        matched = pairs(refs, preds, 0.05)
        if not matched:
            continue
        item = json.loads(
            (experiment / "features-v1/train" / row["cohort"] / (row["id"] + ".json")).read_text()
        )
        x = decode(Path(item["audio"]))
        for a, b in matched:
            label, details = measured_label(x, refs[a], kind)
            written = preds[b]["label"]
            output.append(
                {
                    "id": row["id"],
                    "cohort": row["cohort"],
                    "kind": kind,
                    "ref": refs[a],
                    "written": written,
                    "measured": label,
                    "correct": written.startswith(label)
                    if kind == "slide" and label
                    else written == label
                    if label
                    else None,
                    **details,
                }
            )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", default="0.6")
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.experiment, args.threshold), indent=2))
