"""Evaluate a pitch-conditioned harmonic-timbre classifier on separated residual notes.

The model is deliberately small and trainable from isolated validation stems.
Validation is leave-one-song-out; a test song is never used to build a prototype.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pretty_midi
import soundfile as sf
from scipy import signal

from acoustic.features import RATE, Audio
from acoustic.media import decode
from acoustic.note_model import NoteSpan
from research.nonband_audio.dataset import label
from research.nonband_audio.evaluate import counts, f1, pooled

Record = dict[str, Any]
FAMILIES = (
    "strings",
    "brass",
    "woodwind",
    "organ",
    "pad",
    "choir",
    "guitar",
    "keys",
    "bass",
    "synth",
)


def features(x: Audio, note: NoteSpan) -> list[float]:
    start = max(0, round(note.start * RATE))
    end = min(len(x), round(note.end * RATE))
    if end - start < RATE * 0.035:
        return []
    # Analyze the note body, not arbitrary whole-stem spectral averages.
    width = min(end - start, round(RATE * 0.15))
    middle = (start + end - width) // 2
    windows = [x[middle : middle + width], x[start : start + width]]
    f = 440 * 2 ** ((note.pitch - 69) / 12)
    rows = []
    for wave in windows:
        fft = abs(np.fft.rfft(wave * np.hanning(len(wave)), 8192)) ** 2
        powers = []
        for harmonic in range(1, 13):
            hz = harmonic * f
            if hz > RATE / 2 - 20:
                powers.append(0.0)
                continue
            center = round(hz * 8192 / RATE)
            radius = max(1, round(center * 0.013))
            powers.append(float(np.sum(fft[max(1, center - radius) : center + radius + 1])))
        partials = np.array(powers)
        harmonic_power = float(np.sum(partials))
        if harmonic_power < 1e-13:
            return []
        rows += np.log10(0.003 + partials / harmonic_power).tolist()
        rows.append(float(np.log10(0.003 + harmonic_power / max(1e-13, float(np.sum(fft))))))
    body, attack = [float(np.sqrt(np.mean(w**2))) for w in windows]
    rows.extend(
        [
            float(np.log10((attack + 1e-6) / (body + 1e-6))),
            float(np.log10(note.end - note.start)),
            note.pitch / 24,
        ]
    )
    return rows


def training(row: Record) -> list[Record]:
    assert row["split"] == "validation"
    score = pretty_midi.PrettyMIDI(row["midi"])
    result = []
    for stem in row["sources"]:
        file = Path(stem["path"])
        index = int(file.stem[1:])
        instrument = score.instruments[index]
        family = label(instrument.program, instrument.is_drum)
        if family not in FAMILIES:
            continue
        x, rate = sf.read(file, always_2d=True)
        wave = signal.resample_poly(x.mean(axis=1), RATE, rate)
        notes = sorted(instrument.notes, key=lambda n: n.start)
        # Deterministic even selection across the recording, not just one chord.
        indices = np.unique(np.linspace(0, len(notes) - 1, min(100, len(notes)), dtype=int))
        for i in indices:
            n = notes[i]
            span = NoteSpan(n.pitch, n.start, n.end, 1.0)
            feat = features(wave, span)
            if feat:
                result.append(
                    {
                        "track": row["track"],
                        "stem": file.stem,
                        "family": family,
                        "features": feat,
                    }
                )
    return result


def predict(train: list[Record], feats: list[list[float]]) -> list[Record]:
    if not feats:
        return []
    # Robust scaling and one distance vote per source stem prevent long tracks
    # with repeated notes from dominating the classifier.
    x = np.array([r["features"] for r in train])
    y = np.array(feats)
    scale = np.maximum(0.15, np.std(x, axis=0))
    d = np.mean(((y[:, None, :] - x[None, :, :]) / scale) ** 2, axis=-1)
    stems = sorted({(r["track"], r["stem"], r["family"]) for r in train})
    distances: dict[str, list[Audio]] = {}
    for track, stem, family in stems:
        columns = [i for i, r in enumerate(train) if (r["track"], r["stem"]) == (track, stem)]
        nearest = np.sort(d[:, columns], axis=1)[:, :3].mean(axis=1)
        distances.setdefault(family, []).append(nearest)
    names = sorted(distances)
    matrix = np.stack([np.min(np.stack(distances[k]), axis=0) for k in names], axis=1)
    result = []
    for row in matrix:
        order = np.argsort(row)
        best, second = order[:2]
        result.append(
            {
                "family": names[best],
                "distance": float(row[best]),
                "margin": float((row[second] - row[best]) / max(1e-6, row[second])),
            }
        )
    return result


def predictions(row: Record, root: Path, train: list[Record]) -> list[Record]:
    audio = decode(Path(row["separation"]["sw-other"]))
    src = json.loads((root / "candidate" / row["track"] / "source.json").read_text())
    spans = [NoteSpan(**n) for t in src["tracks"] if t["name"] == "other" for n in t["model_notes"]]
    notes = []
    feat = []
    for n in spans:
        values = features(audio, n)
        if values:
            notes.append(asdict(n))
            feat.append(values)
    return [{**n, **p} for n, p in zip(notes, predict(train, feat))]


def evaluate(
    rows: list[Record], preds: dict[str, list[Record]], margin: float, distance: float
) -> Record:
    by_track = []
    for row in rows:
        tested = [
            n
            for n in preds[row["track"]]
            if n["margin"] >= margin and n["distance"] <= distance and n["family"] in FAMILIES[:6]
        ]
        # Unclassified estimates are retained as unknown in the pooled denominator.
        complete = [n if n in tested else {**n, "family": "other"} for n in preds[row["track"]]]
        ref = pooled(row["reference"], "nonband")
        by_track.append(
            {
                "track": row["track"],
                "selected": counts(ref, tested, by_family=True),
                "all": counts(ref, complete, by_family=True),
                "pooled": counts(ref, complete),
            }
        )
    result = {}
    for key in ("selected", "all", "pooled"):
        r, e, m = (sum(t[key][i] for t in by_track) for i in range(3))
        result[key] = {"counts": [r, e, m], "f1": f1((r, e, m)), "precision": m / e if e else 0}
    return {"margin": margin, "distance": distance, **result, "tracks": by_track}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text())["tracks"]
    validation = [r for r in rows if r["split"] == "validation"]
    training_path = args.output / "timbre-training.json"
    if training_path.exists():
        train = json.loads(training_path.read_text())
    else:
        train = [sample for row in validation for sample in training(row)]
        training_path.write_text(json.dumps(train))
    selected = [r for r in rows if r["split"] == args.split]
    predictions_path = args.output / f"timbre-{args.split}-predictions.json"
    preds = {}
    for row in selected:
        subset = [r for r in train if r["track"] != row["track"]]
        preds[row["track"]] = predictions(row, args.output, subset)
        print(row["track"], flush=True)
    predictions_path.write_text(json.dumps(preds, indent=2))
    if args.split == "validation":
        options = [
            evaluate(selected, preds, margin, distance)
            for margin in (0.0, 0.10, 0.20, 0.35, 0.50)
            for distance in (0.25, 0.5, 1.0, 2.0, 10.0)
        ]
        (args.output / "timbre-validation-grid.json").write_text(json.dumps(options, indent=2))
        for option in sorted(options, key=lambda x: -x["selected"]["f1"])[:8]:
            print({k: v for k, v in option.items() if k != "tracks"})
    else:
        config = json.loads((args.output / "timbre-selected.json").read_text())
        result = evaluate(selected, preds, config["margin"], config["distance"])
        (args.output / "timbre-test-result.json").write_text(json.dumps(result, indent=2))
        print({k: v for k, v in result.items() if k != "tracks"})


if __name__ == "__main__":
    main()
