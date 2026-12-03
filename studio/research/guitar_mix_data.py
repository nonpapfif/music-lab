"""Freeze disjoint controlled guitar mixtures using the existing benchmark releases."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

from acoustic.features import Audio
from acoustic.file_identity import file_sha256

SEED = 20261203
RATE = 44100
MAX_SECONDS = 30


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def stereo(path: Path, start: int, duration: float) -> Audio:
    info = sf.info(path)
    audio, rate = sf.read(
        path,
        start=start,
        frames=round(duration * info.samplerate),
        always_2d=True,
        dtype="float64",
    )
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        audio = signal.resample_poly(audio, RATE // divisor, rate // divisor, axis=0)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    if audio.shape[1] != 2:
        raise ValueError(f"Expected mono/stereo: {path}")
    return audio


def rms(audio: Audio) -> float:
    return float(np.sqrt(np.mean(audio**2)))


def compose(guitar: Audio, backing: Audio, ratio_db: float) -> tuple[Audio, Audio, Audio]:
    """A single gain per contribution, then common headroom; preserve guitar note clock."""
    if guitar.shape != backing.shape or rms(guitar) < 1e-7 or rms(backing) < 1e-7:
        raise ValueError("Both equally sized contributions must be audible")
    scaled = guitar * (rms(backing) / rms(guitar)) * 10 ** (ratio_db / 20)
    mix = scaled + backing
    gain = min(1.0, 0.9 / float(np.max(np.abs(mix))))
    return scaled * gain, backing * gain, mix * gain


def clip_notes(reference: list[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    return [
        {"pitch": int(note["pitch"]), "start": note["start"], "end": min(note["end"], duration)}
        for note in reference
        if 0 <= note["start"] < min(duration, note["end"])
    ]


def freeze(root: Path, out: Path) -> None:
    rng = random.Random(SEED)
    prior = root / "tab-strings/independent/manifest.json"
    guitarset = root / "transcription-gt/guitarset-manifest.json"
    slakh = root / "nonband-audio/frozen.json"
    independent = read_json(prior)
    gs = read_json(guitarset)
    # The entire GuitarSet and Slakh corpora are in Basic Pitch's published data.
    # Use them only for development; never include them in the independent test.
    tune = [dict(row, split="tune") for row in independent if row["cohort"] == "egset12"]
    for player in ("00", "01"):
        eligible = [
            row
            for row in gs
            if row["split"] == "tune" and row["id"].startswith("guitarset-" + player)
        ]
        tune.extend(
            dict(row, cohort="guitarset", player=player, piece=row["id"], split="tune")
            for row in rng.sample(eligible, 4)
        )
    test = [dict(row, split="test") for row in independent if row["cohort"] == "techs-music"]
    pieces = sorted({row["piece"] for row in independent if row["cohort"] == "techs-mirror"})
    selected = set(rng.sample(pieces, 7))
    test.extend(
        dict(row, split="test")
        for row in independent
        if row["cohort"] == "techs-mirror" and row["piece"] in selected
    )
    backing_songs = sorted((root / "separation-sdr/datasets/musdb18hq/test").iterdir())
    rng.shuffle(backing_songs)
    human = tune + test
    if len(backing_songs) < len(human):
        raise ValueError("Need one unique backing song per item")
    items: list[dict[str, Any]] = []
    for index, (row, song) in enumerate(zip(human, backing_songs)):
        ident = row["id"]
        folder = out / "mixtures" / ident
        folder.mkdir(parents=True)
        source = Path(row["source"])
        label = Path(row["label"])
        if file_sha256(source) != row["source_sha256"] or file_sha256(label) != row["label_sha256"]:
            raise ValueError(f"Source or annotation changed: {ident}")
        guitar = stereo(source, 0, MAX_SECONDS)
        # Soft panning retains the real guitar waveform without using an amp model.
        guitar = guitar * np.array([0.9, 1.0])
        duration = len(guitar) / RATE
        backing_files = [song / (name + ".wav") for name in ("vocals", "bass", "drums")]
        available = min(sf.info(p).frames for p in backing_files)
        if available < len(guitar):
            raise ValueError(f"Backing too short: {song}")
        start = rng.randint(0, available - len(guitar))
        components = [stereo(p, start, duration) for p in backing_files]
        backing = sum(components[1:], components[0])
        ratio = (-8.0, -4.0, 0.0)[index % 3]
        guitar, backing, mix = compose(guitar, backing, ratio)
        paths = {
            "mixture": folder / "mix.flac",
            "clean": folder / "guitar.flac",
            "backing": folder / "backing.flac",
        }
        for key, audio in zip(paths, (mix, guitar, backing), strict=True):
            sf.write(paths[key], audio, RATE, subtype="PCM_24")
        cohort = row["cohort"]
        cluster = f"{cohort}-{row['piece']}" if cohort == "techs-mirror" else ident
        items.append(
            {
                "id": ident,
                "split": row["split"],
                "cohort": cohort,
                "player": row["player"],
                "cluster": cluster,
                "source": str(source),
                "source_sha256": row["source_sha256"],
                "label": str(label),
                "label_sha256": row["label_sha256"],
                "backing_song": song.name,
                "backing_start_frame": start,
                "backing_sources": {str(p): file_sha256(p) for p in backing_files},
                "guitar_backing_db": ratio,
                "duration": duration,
                "reference": clip_notes(row["reference"], duration),
                **{key: str(path) for key, path in paths.items()},
                **{key + "_sha256": file_sha256(path) for key, path in paths.items()},
            }
        )
    for row in read_json(slakh)["tracks"]:
        # Slakh release "test" here is explicitly a training-overlap diagnostic, not a test.
        ident = row["track"]
        rendered = Path(row["mixture"]).parent
        stems = row["separation"]
        items.append(
            {
                "id": ident,
                "split": "tune" if row["split"] == "validation" else "overlap",
                "cohort": "slakh",
                "player": "MIDI-rendered",
                "cluster": ident,
                "duration": row["duration"],
                "reference": [n for n in row["reference"] if n["family"] == "guitar"],
                "other_reference": [n for n in row["reference"] if n["family"] != "guitar"],
                "mixture": row["mixture"],
                "mixture_sha256": row["mixture_sha256"],
                "label": row["midi"],
                "label_sha256": row["midi_sha256"],
                "clean": str(rendered / "guitar.wav"),
                "clean_sha256": file_sha256(rendered / "guitar.wav"),
                "separation": {
                    "guitar": stems["sw-guitar"],
                    "piano": stems["sw-piano"],
                    "other": stems["sw-other"],
                    "mega-guitar": stems["mega-guitar"],
                },
                "separation_sha256": row["separation_sha256"],
            }
        )
    write_json(
        out / "frozen.json",
        {
            "seed": SEED,
            "parents": {str(p): file_sha256(p) for p in (prior, guitarset, slakh)},
            "items": items,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    freeze(args.root, args.output)
    print(hashlib.sha256((args.output / "frozen.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
