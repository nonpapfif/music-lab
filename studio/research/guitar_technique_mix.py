"""Prepare a fixed annotated guitar/accompaniment mix for optional separation validation."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from acoustic.file_identity import file_sha256
from research.guitar_technique import techs_labels

RATE = 44100
SECONDS = 30
CATEGORIES = (
    ("Bendings", "bend"),
    ("Vibrato", "vibrato"),
    ("PalmMute", "palm_mute"),
    ("Harmonics", ""),
    ("PinchHarmonics", ""),
)


def audio(path: Path, seconds: int) -> np.ndarray:
    with sf.SoundFile(path) as stream:
        rate = stream.samplerate
        x = stream.read(rate * seconds, dtype="float32", always_2d=True)
    if rate != RATE:
        gcd = math.gcd(rate, RATE)
        x = resample_poly(x, RATE // gcd, rate // gcd, axis=0)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    if x.shape != (RATE * seconds, 2):
        raise ValueError(f"Expected {seconds} seconds of stereo-compatible audio: {path}")
    return x


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def prepare(data: Path, accompaniment: Path, output: Path) -> None:
    """No label-derived cropping, alignment or threshold selection."""
    output.mkdir(parents=True, exist_ok=True)
    tracks = sorted(p for p in accompaniment.iterdir() if p.is_dir())
    if len(tracks) < 2 * len(CATEGORIES):
        raise ValueError("Need ten existing 15-second accompaniment renders")
    dry, mix, segments, labels = [], [], [], []
    zero = np.zeros((RATE, 2), dtype=np.float32)
    for i, (category, kind) in enumerate(CATEGORIES):
        source = data / "audio/directinput" / f"directinput_{category}.wav"
        annotation = data / "midi" / f"midi_{category}.mid"
        guitar = audio(source, SECONDS)
        beds = tracks[2 * i : 2 * i + 2]
        paths = [
            [t / f"{part}.wav" for part in ("bass", "drums", "piano", "synth", "other", "crowd")]
            for t in beds
        ]
        accompaniment_x = np.concatenate(
            [sum(audio(p, 15) for p in files) for files in paths], axis=0
        )
        guitar = guitar / max(rms(guitar), 1e-8) * 0.05
        accompaniment_x = accompaniment_x / max(rms(accompaniment_x), 1e-8) * 0.05
        total = guitar + accompaniment_x
        gain = min(1.0, 0.95 / max(float(np.max(abs(total))), 1e-8))
        dry.extend([gain * guitar, zero])
        mix.extend([gain * total, zero])
        start = i * (SECONDS + 1)
        for row in techs_labels(annotation, kind):
            if row["start"] < SECONDS and row["end"] <= SECONDS:
                labels.append({**row, "start": row["start"] + start, "end": row["end"] + start})
        segments.append(
            {
                "category": category,
                "start": start,
                "duration": SECONDS,
                "guitar": str(source),
                "guitar_sha256": file_sha256(source),
                "midi": str(annotation),
                "midi_sha256": file_sha256(annotation),
                "accompaniment": [
                    {"path": str(p), "sha256": file_sha256(p)} for v in paths for p in v
                ],
                "gain": gain,
            }
        )
    sf.write(output / "guitar-reference.wav", np.concatenate(dry), RATE, subtype="FLOAT")
    sf.write(output / "mix.wav", np.concatenate(mix), RATE, subtype="FLOAT")
    manifest: dict[str, Any] = {
        "id": "p2-fixed-mix",
        "reference": labels,
        "segments": segments,
        "guitar_reference_sha256": file_sha256(output / "guitar-reference.wav"),
        "mix_sha256": file_sha256(output / "mix.wav"),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("accompaniment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.data, args.accompaniment, args.output)


if __name__ == "__main__":
    main()
