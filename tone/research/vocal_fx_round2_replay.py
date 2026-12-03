"""Independent PR 43 regression replay and human-annotated dry-pitch validation."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from research.render_vocal_fx import hash_file
from research.vocal_fx_round2_data import SPLITS
from research.vocal_fx_round2_fit import score_rows
from research.vocal_pitch_ground_truth import measure
from vocal_fx import RATE, calibrated_estimates, read_audio
from vocal_fx_refinement import grid_track, measurements

BASE: dict[str, Any] = {}


def init(path: Path) -> None:
    global BASE
    model = json.loads(path.read_text())
    BASE = model["base"]


def replay(job: tuple[Path, str]) -> dict[str, Any]:
    path, domain = job
    row = json.loads(path.read_text())
    audio = Path(row["audio"])
    if hash_file(audio) != row["audio_sha256"]:
        raise ValueError(f"Old holdout identity mismatch: {audio}")
    extra, hist = measurements(read_audio(audio, 0, 30))
    # Old challenge 'harmony_key' and AU automation use A-based storage.
    # Chromatic/Pedalboard rows have no supplied key.
    key = None
    if "harmony_key" in row["truth"]:
        key = (int(row["truth"]["harmony_key"]) - 3) % 12
    elif "harmony_key" in row.get("settings", {}):
        key = (int(row["settings"]["harmony_key"]) - 3) % 12
    elif "Key Root Note" in row.get("settings", {}):
        key = (int(row["settings"]["Key Root Note"]) - 3) % 12
    # PB chromatic counterparts in the same challenge have the same song root,
    # so use the matching AU source setting when available.
    if key is None and "harmony-challenge" in str(path):
        au = path.parents[1].parent / "au" / path.parent.name
        for candidate in sorted(au.glob("*.json")):
            actual = json.loads(candidate.read_text())
            if "harmony_key" in actual["truth"]:
                key = (int(actual["truth"]["harmony_key"]) - 3) % 12
                break
    return {**row, "domain": domain, "key": key, "extra": extra, "hist": hist.tolist(),
            "baseline": calibrated_estimates(row["features"], BASE)}


def pitch_record(source: Path, track: int) -> dict[str, Any]:
    audio = source / "Audio" / f"vocadito_{track}.wav"
    annotation = source / "Annotations" / "F0" / f"vocadito_{track}_f0.csv"
    result = measure(audio, annotation)
    mid = read_audio(audio, 0, 30).mean(axis=0)
    truth = np.loadtxt(annotation, delimiter=",")
    for length in (640, 1280):
        midi, voiced = grid_track(mid, length)
        times = (np.arange(len(midi))*160 + length/2)/RATE
        nearest = np.clip(np.searchsorted(truth[:, 0], times), 1, len(truth)-1)
        nearest -= abs(truth[nearest-1, 0]-times) < abs(truth[nearest, 0]-times)
        ref = truth[nearest, 1]
        valid = times <= truth[-1, 0]
        positive = (ref > 0) & valid
        cents = midi[positive]*100 - (69 + 12*np.log2(ref[positive]/440))*100
        good = abs(cents) <= 50
        chroma = abs((cents+600) % 1200-600)
        selected = voiced[positive]
        # Estimate absolute tuning-grid positions without octave assumptions.
        ref_midi = 69 + 12*np.log2(ref[positive]/440)
        grid_ref = abs(ref_midi - np.rint(ref_midi))*100
        grid_pred = abs(midi[positive] - np.rint(midi[positive]))*100
        result[f"lowband_{length}"] = {
            "frame_hop_s": .01, "frame_center_s": length/2/RATE,
            "raw_pitch_accuracy": float(good.mean()),
            "raw_chroma_accuracy": float((chroma <= 50).mean()),
            "voicing_recall": float(selected.mean()),
            "voicing_false_alarm": float(voiced[~positive & valid].mean()),
            "end_to_end_voiced_pitch_accuracy": float((good & selected).mean()),
            "median_abs_cents": float(np.median(abs(cents))),
            "grid_distance_mae_cents_on_selected": (
                float(np.mean(abs(grid_pred[selected] - grid_ref[selected])))
                if selected.any() else None
            ),
        }
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    model = json.loads(args.calibration.read_text())
    base = args.previous / "revision-2"
    folders = [(base / "features-v3", "original"),
               (base / "separated-features-v3", "original-separated"),
               (base / "harmony-challenge/features-v3", "challenge"),
               (base / "harmony-challenge/separated-features-v3", "challenge-separated")]
    jobs = []
    for folder, domain in folders:
        for path in sorted(folder.glob("*/*/*.json")):
            row = json.loads(path.read_text())
            if row["split"] in ("test", "phrases"):
                label = f"{domain}-phrases" if row["split"] == "phrases" else domain
                jobs.append((path, label))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init,
                             initargs=(args.calibration,)) as pool:
        records = list(pool.map(replay, jobs))
    # No fit is performed in this script and none of these rows can enter calibration.
    items, summary = score_rows(records, model)
    with (args.root / "pr43-replay-items.json").open("x") as stream:
        json.dump(items, stream, allow_nan=False)
    with (args.root / "pr43-replay-summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
    results = [pitch_record(args.previous / "vocadito", i) for i in SPLITS["test"]]
    with (args.root / "pitch-annotations.json").open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
