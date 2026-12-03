"""Freeze a stationary-noise guard on tuning audio and replay the real predictor."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, signal

from acoustic.features import RATE
from acoustic.media import decode
from acoustic.note_model import BasicPitch, NoteSpan
from acoustic.note_release import (
    GUITAR_BAND_FLOOR_RATIO,
    GUITAR_FLOOR_FLATNESS,
    GUITAR_NOISE_CUTOFF,
    broadband_noise_ratio,
    stationary_band_evidence,
)
from research.chord_accuracy import digest, write
from research.live_transcription import prediction_hash
from research.live_transcription_release import evaluated
from research.live_transcription_summary import paired
from research.transcription_gt.metrics import score

Record = dict[str, Any]


def tuning_features(root: Path) -> list[Record]:
    slakh = json.loads((root.parent / "transcription-gt/slakh-manifest.json").read_text())
    guitar = json.loads((root / "tune-manifest.json").read_text())
    rows = [r for r in slakh if r["part"] == "guitar" and r["split"] == "tune"]
    rows += [
        r
        for r in guitar
        if r["dataset"] == "guitarset"
        and r["group"].endswith("2")
        and r["condition"] in ("clean", "crowd", "live")
    ]
    results = []
    for row in rows:
        path = Path(row.get("audio", row.get("source")))
        expected = row.get("audio_sha256", row.get("source_sha256"))
        if digest(path) != expected:
            raise ValueError(f"Source changed: {path}")
        _, _, spec = signal.stft(decode(path), fs=RATE, nperseg=1024, noverlap=768)
        power = np.abs(spec) ** 2
        local = ndimage.median_filter(power, size=(9, 1))
        floor = ndimage.median_filter(np.quantile(power, 0.20, axis=1), size=9)[:, None]
        flatness, ratio = stationary_band_evidence(power, floor)
        results.append(
            {
                "id": row["id"],
                "dataset": row["dataset"],
                "condition": row.get("condition", "clean"),
                "program": row.get("program"),
                "broadband": broadband_noise_ratio(power, local),
                "floor_flatness": flatness,
                "band_floor": ratio,
            }
        )
    return results


def select(rows: list[Record]) -> Record:
    clean = [r for r in rows if r["dataset"] == "slakh" and r["broadband"] > GUITAR_NOISE_CUTOFF]
    noisy = [r for r in rows if r["dataset"] == "guitarset" and r["condition"] != "clean"]
    lo = max(r["floor_flatness"] for r in clean)
    hi = min(r["floor_flatness"] for r in noisy)
    if lo >= hi:
        raise ValueError("No tuning-only stationary-floor separation")
    return {
        "broadband": GUITAR_NOISE_CUTOFF,
        "flatness": lo + 0.75 * (hi - lo),
        "band_floor_ratio": 0.5 * min(r["band_floor"] for r in noisy),
        "clean_tuning_max_flatness": lo,
        "noisy_tuning_min_flatness": hi,
    }


def replay(root: Path, cohort: str) -> list[Record]:
    original = root.parent / "transcription-gt"
    if cohort == "clean":
        rows = json.loads((original / "guitarset-manifest.json").read_text())
        rows += json.loads((original / "slakh-manifest.json").read_text())
        rows = [r for r in rows if r["part"] == "guitar" and r["split"] == "test"]
    else:
        rows = json.loads((root / "release/test-manifest.json").read_text())
    model = BasicPitch()
    results = []
    for row in rows:
        path = Path(row.get("audio", row.get("source")))
        if digest(path) != row.get("audio_sha256", row.get("source_sha256")):
            raise ValueError(f"Source changed: {path}")
        baseline: list[NoteSpan] = []
        output = model.predict(decode(path), family="guitar", guitar_baseline=baseline)
        if [(n.pitch, n.start, n.score) for n in baseline] != [
            (n.pitch, n.start, n.score) for n in output
        ]:
            raise ValueError("Admission changed")
        if cohort == "clean":
            scores = [
                score(row["reference"], [asdict(n) for n in notes]) for notes in (baseline, output)
            ]
        else:
            scores = [evaluated(row, notes) for notes in (baseline, output)]
        result = {
            "id": row["id"],
            "group": row["group"],
            "dataset": row["dataset"],
            "program": row.get("program"),
            "condition": row.get("condition", "clean"),
            "baseline": scores[0],
            "candidate": scores[1],
            "changed": baseline != output,
            "baseline_notes_sha256": prediction_hash(baseline),
            "candidate_notes_sha256": prediction_hash(output),
        }
        results.append(result)
        print(row["id"], result["changed"], flush=True)
    return results


def summarize(rows: list[Record]) -> Record:
    summary = {}
    for dataset, condition in sorted({(r["dataset"], r["condition"]) for r in rows}):
        cohort = [r for r in rows if r["dataset"] == dataset and r["condition"] == condition]
        summary[f"{dataset}/{condition}"] = {
            "changed": sum(r["changed"] for r in cohort),
            **{
                metric: paired(
                    [
                        (r["group"], r["baseline"][metric]["f1"], r["candidate"][metric]["f1"])
                        for r in cohort
                    ]
                )
                for metric in ("onset", "offset")
            },
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("tune", "clean", "human"))
    args = parser.parse_args()
    output = args.root / "review-fix"
    if args.stage == "tune":
        rows = tuning_features(args.root)
        write(output / "guard-tuning-replay.json", rows)
        policy = select(rows)
        write(output / "guard-tuning-policy.json", policy)
        assert policy["flatness"] == GUITAR_FLOOR_FLATNESS
        assert policy["band_floor_ratio"] == GUITAR_BAND_FLOOR_RATIO
    else:
        frozen = json.loads((output / "guard-selection.json").read_text())
        if (
            frozen["broadband"] != GUITAR_NOISE_CUTOFF
            or frozen["flatness"] != GUITAR_FLOOR_FLATNESS
            or frozen["band_floor_ratio"] != GUITAR_BAND_FLOOR_RATIO
        ):
            raise ValueError("The product does not match the tuning-only guard")
        rows = replay(args.root, args.stage)
        write(output / f"{args.stage}-rows.json", rows)
        write(output / f"{args.stage}-summary.json", summarize(rows))


if __name__ == "__main__":
    main()
