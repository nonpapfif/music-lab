"""Measure family energy, raw note recovery and candidate decoding on frozen tracks."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from acoustic.features import Audio
from acoustic.note_model import BasicPitch, NoteSpan
from research.arrangement_cover.evaluate import match_count
from research.transcription_gt.basic import Settings, activations, decode_frames

Record = dict[str, Any]
CORE = {"guitar", "keys", "synth", "bass", "drums", "vocals"}
TARGETS = {"strings", "brass", "woodwind", "organ", "pad", "choir"}


def pooled(notes: list[Record], family: str) -> list[Record]:
    return [
        n
        for n in notes
        if n["family"] == family or (family == "nonband" and n["family"] not in CORE)
    ]


def counts(
    reference: list[Record],
    estimate: list[Record],
    *,
    pitch_class: bool = False,
    by_family: bool = False,
) -> tuple[int, int, int]:
    def groups(notes: list[Record]) -> dict[tuple[str, int], list[float]]:
        result: dict[tuple[str, int], list[float]] = defaultdict(list)
        for n in notes:
            pitch = n["pitch"] % 12 if pitch_class else n["pitch"]
            result[n["family"] if by_family else "", pitch].append(n["start"])
        return result

    ref, est = groups(reference), groups(estimate)
    return len(reference), len(estimate), sum(match_count(v, est[k], 0.05) for k, v in ref.items())


def f1(row: tuple[int, int, int]) -> float:
    r, e, m = row
    return 2 * m / (r + e) if r + e else 0.0


def cache(row: Record, output: Path, model: BasicPitch) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for stem, source in row["separation"].items():
        path = output / f"{stem}.npz"
        if path.exists():
            continue
        activity, attacks, n, baseline = activations(model, Path(source))
        np.savez_compressed(path, activity=activity, attacks=attacks, n=n)
        (output / f"{stem}-default.json").write_text(json.dumps([asdict(s) for s in baseline]))


def decode_cached(path: Path, settings: Settings) -> list[NoteSpan]:
    with np.load(path) as arr:
        return decode_frames(arr["activity"], arr["attacks"], int(arr["n"]), settings)


def as_records(spans: list[NoteSpan], family: str) -> list[Record]:
    return [dict(asdict(span), family=family) for span in spans]


def settings_grid() -> list[Settings]:
    return [
        Settings(f, o, m)
        for f, o, m in itertools.product(
            (0.15, 0.20, 0.29, 0.38, 0.47), (0.35, 0.52, 0.70), (4, 7, 10, 15)
        )
    ]


def score_tune(rows: list[Record], root: Path) -> None:
    """No test rows enter this search."""
    if any(r["split"] != "validation" for r in rows):
        raise ValueError("Tuning accepts validation only")
    out = []
    settings = settings_grid()
    families = ("nonband", *sorted(TARGETS))
    for stem in rows[0]["separation"]:
        for config in settings:
            scores: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
            for row in rows:
                spans = decode_cached(root / "cache" / row["track"] / f"{stem}.npz", config)
                for family in families:
                    scores[family].append(
                        counts(pooled(row["reference"], family), as_records(spans, family))
                    )
            for family in families:
                values = scores[family]
                out.append(
                    {
                        "stem": stem,
                        "family": family,
                        "settings": asdict(config),
                        "counts": values,
                        "macro_f1": float(np.mean([f1(v) for v in values])),
                        "micro_f1": f1(
                            (
                                sum(v[0] for v in values),
                                sum(v[1] for v in values),
                                sum(v[2] for v in values),
                            )
                        ),
                    }
                )
    (root / "tune-grid.json").write_text(json.dumps(out, indent=2))


def energy(row: Record, output: Path) -> None:
    """Compare the clean source-family projections into each wet separation output.

    This is a cross-condition linear projection diagnostic, not clean SI-SDR.
    """
    references: dict[str, Audio] = {}
    for item in row["sources"]:
        name = item["family"]
        source, rate = sf.read(
            item["path"],
            start=round(row["source_start"] * 44100),
            frames=round(row["duration"] * 44100),
            always_2d=True,
        )
        if rate != 44100:
            raise ValueError("Unexpected source clock")
        wave = source.mean(axis=1)
        references[name] = references.get(name, np.zeros_like(wave)) + wave
    matrix = np.stack(list(references.values()), axis=1)
    active = np.sqrt((matrix**2).mean(axis=0)) > 1e-5
    design = matrix[:, active]
    names = np.array(list(references))[active]
    results = {}
    for key, path in row["separation"].items():
        x, rate = sf.read(path, always_2d=True)
        if rate != 44100 or len(x) != len(matrix):
            raise ValueError("Unexpected separation clock")
        x = x.mean(axis=1)
        coef, *_ = np.linalg.lstsq(design, x, rcond=1e-6)
        predicted = design * coef
        results[key] = {
            "projected_source_gain": dict(zip(names.tolist(), coef.tolist())),
            "projected_rms": dict(
                zip(names.tolist(), np.sqrt((predicted**2).mean(axis=0)).tolist())
            ),
            "residual_rms": float(np.sqrt(np.mean((x - predicted.sum(axis=1)) ** 2))),
            "stem_rms": float(np.sqrt(np.mean(x**2))),
        }
    output.write_text(json.dumps(results, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", default="validation", choices=("validation", "test"))
    parser.add_argument("--tune", action="store_true")
    args = parser.parse_args()
    rows = [r for r in json.loads(args.manifest.read_text())["tracks"] if r["split"] == args.split]
    model = BasicPitch()
    for row in rows:
        folder = args.output / "cache" / row["track"]
        cache(row, folder, model)
        energy(row, folder / "energy.json")
        print(row["track"], flush=True)
    if args.tune:
        score_tune(rows, args.output)


if __name__ == "__main__":
    main()
