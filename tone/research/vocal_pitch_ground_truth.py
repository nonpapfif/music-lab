"""Validate the pitch measurement against independently annotated vocadito singing."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from research.evaluate_vocal_fx import sha, write_json
from vocal_fx import RATE, pitch_track, read_audio, windows

IDS = (1, 2, 10, 13, 35, 37)


def measure(path: Path, labels: Path) -> dict[str, Any]:
    audio = read_audio(path, 0, 30).mean(axis=0)
    frames = windows(audio, 1024, 320)
    times = (np.arange(len(frames)) * 320 + 512) / RATE
    truth = np.loadtxt(labels, delimiter=",")
    nearest = np.searchsorted(truth[:, 0], times)
    nearest = np.clip(nearest, 1, len(truth) - 1)
    nearest -= (abs(truth[nearest - 1, 0] - times) < abs(truth[nearest, 0] - times))
    # Only score times on the annotated span. Label 0 means unvoiced.
    valid = times <= truth[-1, 0]
    ref = truth[nearest, 1]
    voiced = (ref > 0) & valid
    energy = np.mean(frames**2, axis=1)
    pitch, confidence = pitch_track(frames)
    active = energy > np.max(energy) * .004
    actual_hz = 440 * 2**((pitch - 69) / 12)
    fft_size = 8192
    spectrum = abs(np.fft.rfft(frames * np.hanning(frames.shape[1]), fft_size))
    frequencies = np.fft.rfftfreq(fft_size, 1 / RATE)
    # Simple spectral dominant peak is the no-pitch-tracker comparison.
    mask = (frequencies >= 65) & (frequencies <= 1000)
    baseline_hz = frequencies[mask][np.argmax(spectrum[:, mask], axis=1)]
    result: dict[str, Any] = {
        "source": str(path), "source_sha256": sha(path), "annotation": str(labels),
        "annotation_sha256": sha(labels), "n_voiced": int(voiced.sum()),
        "n_unvoiced": int((~voiced & valid).sum()), "frame_hop_s": .02,
        "frame_center_s": .032, "pitch_tolerance_cents": 50,
    }
    for name, prediction, detected in (
        ("spectral_peak", baseline_hz, active),
        ("autocorrelation", actual_hz, active & (confidence > .66)),
    ):
        cents = 1200 * np.log2(prediction[voiced] / ref[voiced])
        good = abs(cents) <= 50
        chroma_error = abs((cents + 600) % 1200 - 600)
        result[name] = {
            "raw_pitch_accuracy": float(good.mean()),
            "raw_chroma_accuracy": float((chroma_error <= 50).mean()),
            "voicing_recall": float(detected[voiced].mean()),
            "voicing_false_alarm": float(detected[~voiced & valid].mean()),
            "end_to_end_voiced_pitch_accuracy": float((good & detected[voiced]).mean()),
            "median_abs_cents": float(np.median(abs(cents))),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    base = args.root / "vocadito"
    results = [measure(base / "Audio" / f"vocadito_{i}.wav",
                       base / "Annotations" / "F0" / f"vocadito_{i}_f0.csv") for i in IDS]
    write_json(args.root / "pitch-ground-truth.json", results)


if __name__ == "__main__":
    main()
