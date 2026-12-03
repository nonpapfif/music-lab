"""Evaluate the chord symbols that Studio's score markings actually expose."""

import argparse
import hashlib
import importlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.analyzer import AudioAnalyzer
from acoustic.chord_estimation import (
    SYMBOLS,
    HarmonyAudio,
    note_features,
)
from acoustic.features import Audio
from acoustic.harmony_map import apply_harmony_map
from acoustic.media import decode
from arrangement.score.clock import ScoreClock
from arrangement.score.markings import ScoreMarkings

Record = dict[str, Any]
mir_eval = importlib.import_module("mir_eval")
METRICS = (
    "root",
    "majmin",
    "sevenths",
    "seg",
    "overseg",
    "underseg",
    "majmin_inv",
    "sevenths_inv",
    "tetrads",
)
QUALITY = {
    "": "maj",
    "m": "min",
    "7": "7",
    "m7": "min7",
    "maj7": "maj7",
    "dim": "dim",
    "sus4": "sus4",
    "sus2": "sus2",
    "aug": "aug",
    "5": "(1,5)",
    "m7b5": "hdim7",
    "6": "maj6",
    "m6": "min6",
    "9": "9",
    "m9": "min9",
    "maj9": "maj9",
    "add9": "maj(9)",
    "7sus4": "sus4(b7)",
}
LABELS = [
    f"{m[1]}:{QUALITY[m[2]]}"
    for symbol in SYMBOLS
    if (m := re.fullmatch(r"([A-G][#b]?)(.*)", symbol))
] + ["N"]


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def guitarset_manifest(root: Path) -> list[Record]:
    """Reuse the key benchmark's fixed performer split; score verified chord labels."""
    records = []
    for path in sorted((root / "annotation").glob("*.jams")):
        audio = root / "audio" / (path.stem + "_mic.wav")
        jam = json.loads(path.read_text())
        candidates = [a for a in jam["annotations"] if a["namespace"] == "chord"]
        verified = next(
            a
            for a in candidates
            if "manual verification" in a["annotation_metadata"]["data_source"]
        )
        player, song, role = path.stem.split("_")
        split = "train" if int(player) < 3 else "tune" if player == "03" else "test"
        records.append(
            {
                "id": path.stem,
                "audio": str(audio),
                "annotation": str(path),
                "split": split,
                "group": song.split("-")[0],
                "role": role,
                "audio_sha256": digest(audio),
                "annotation_sha256": digest(path),
                "reference": [
                    [r["time"], r["time"] + r["duration"], r["value"]]
                    for r in verified["data"]
                    if r["duration"] > 0
                ],
                "lead_sheet": [
                    [r["time"], r["time"] + r["duration"], r["value"]]
                    for r in candidates[0]["data"]
                    if r["duration"] > 0
                ],
            }
        )
    return records


def boundaries(source: Record) -> Audio:
    return np.asarray(
        [
            *(t for b in source["timeline"] for t in b["cell_starts"]),
            source["timeline"][-1]["end"],
        ]
    )


def symbol_label(symbol: str) -> str:
    # Root/quality scores ignore inversion; segmentation retains the printed
    # bass note as a Harte interval.
    m = re.fullmatch(r"([A-G][#b]?)([^/]*)(?:/([A-G][#b]?))?", symbol)
    if m is None or m[2] not in QUALITY:
        return "N"
    label = f"{m[1]}:{QUALITY[m[2]]}"
    if not m[3]:
        return label
    pitch = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
    root = pitch[m[1][0]] + m[1].count("#") - m[1].count("b")
    bass = pitch[m[3][0]] + m[3].count("#") - m[3].count("b")
    degrees = ("1", "b2", "2", "b3", "3", "4", "b5", "5", "b6", "6", "b7", "7")
    return label + "/" + degrees[(bass - root) % 12]


def markings(source: Record, *, carry: bool = True) -> list[list[Any]]:
    """Expand printed chord marks to intervals, carrying until the next printed mark."""
    clock = ScoreClock.from_source(source, len(source["timeline"]))
    marks = ScoreMarkings(source, clock)
    label = "N"
    result: list[list[Any]] = []
    for bar in source["timeline"]:
        by_step = {m.step: symbol_label(m.symbol) for m in marks.chords[bar["bar"]]}
        if not carry:
            label = "N"
        for i, (a, b) in enumerate(zip(bar["cell_starts"], [*bar["cell_starts"][1:], bar["end"]])):
            label = by_step.get(i, label)
            if result and result[-1][2] == label:
                result[-1][1] = b
            else:
                result.append([a, b, label])
    return result


def adjusted_reference(reference: list[list[Any]], duration: float) -> list[list[Any]]:
    intervals = np.asarray([r[:2] for r in reference], dtype=float)
    intervals, labels = mir_eval.util.adjust_intervals(
        intervals, [r[2] for r in reference], 0.0, duration, "N", "N"
    )
    return [[float(a), float(b), label] for (a, b), label in zip(intervals, labels) if b > a]


def metrics(reference: list[list[Any]], estimate: list[list[Any]]) -> Record:
    ref_i, est_i = (np.asarray([r[:2] for r in rows]) for rows in (reference, estimate))
    ref_l, est_l = ([r[2] for r in rows] for rows in (reference, estimate))
    scores = mir_eval.chord.evaluate(ref_i, ref_l, est_i, est_l)
    result: Record = {k: float(scores[k]) for k in METRICS}
    durations = ref_i[:, 1] - ref_i[:, 0]
    for key in ("root", "majmin", "sevenths", "majmin_inv", "sevenths_inv", "tetrads"):
        valid = getattr(mir_eval.chord, key)(ref_l, ref_l) >= 0
        result[key + "_seconds"] = float(durations[valid].sum())
        if not valid.any():
            result[key] = None
    return result


def cache_item(args: tuple[Record, Path]) -> str:
    item, output = args
    folder = output / item["id"]
    target = folder / "cached.json"
    if target.is_file():
        return item["id"]
    for field in ("audio", "annotation"):
        if item.get(field + "_sha256") and digest(Path(item[field])) != item[field + "_sha256"]:
            raise ValueError(f"Input hash mismatch: {item[field]}")
    for name, expected in item.get("stem_sha256", {}).items():
        if digest(Path(item["stems"][name])) != expected:
            raise ValueError(f"Stem hash mismatch: {name}")
    source = AudioAnalyzer().analyze(
        Path(item["audio"]),
        folder / "studio",
        steps_per_beat=item.get("steps_per_beat", 2),
        backend=item.get("backend", "dsp"),
        stems={k: Path(v) for k, v in item["stems"].items()} if item.get("stems") else None,
    )
    reference = adjusted_reference(item["reference"], source["duration_seconds"])
    product = {
        "marks": source["ensemble_chord_candidates"],
        "metrics": metrics(reference, markings(source)),
        "note_model_status": source["note_model_status"],
    }
    # Recompute the unchanged master note-grid map even when this harness is run
    # from a checkout with the spectral map enabled.
    apply_harmony_map(source)
    clock = boundaries(source)
    mix = decode(Path(item["audio"]))
    evidence = HarmonyAudio(mix)
    for name, path in item.get("stems", {}).items():
        x = decode(Path(path))
        evidence.add(name, x)
    chroma, low, strength = evidence.features(clock)
    old_chroma, old_low, old_strength = evidence.features(clock, legacy=True)
    note_chroma, note_bass = note_features(source["tracks"], clock)
    np.savez_compressed(
        folder / "features.npz",
        chroma=chroma,
        bass=low,
        strength=strength,
        legacy_chroma=old_chroma,
        legacy_bass=old_low,
        legacy_strength=old_strength,
        note_chroma=note_chroma,
        note_bass=note_bass,
    )
    write(
        target,
        {
            "reference": reference,
            "has_model_notes": any(t.get("model_notes") for t in source["tracks"]),
            "product": product,
            "master": metrics(reference, markings(source)),
            "master_no_carry": metrics(reference, markings(source, carry=False)),
            "source": {
                k: source[k]
                for k in (
                    "timeline",
                    "steps_per_beat",
                    "beats_per_bar",
                    "tempo",
                    "key_candidate",
                    "local_key_candidates",
                    "ensemble_chord_candidates",
                    "chord_candidates",
                    "sections",
                )
            },
            "lead_sheet": adjusted_reference(item["lead_sheet"], source["duration_seconds"])
            if item.get("lead_sheet")
            else None,
        },
    )
    return item["id"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    manifest = sub.add_parser("guitarset")
    manifest.add_argument("root", type=Path)
    manifest.add_argument("output", type=Path)
    cache = sub.add_parser("cache")
    cache.add_argument("manifest", type=Path)
    cache.add_argument("output", type=Path)
    cache.add_argument("--split", required=True)
    cache.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.cmd == "guitarset":
        write(args.output, guitarset_manifest(args.root))
    else:
        items = [r for r in json.loads(args.manifest.read_text()) if r["split"] == args.split]
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for i, result in enumerate(
                executor.map(cache_item, [(r, args.output) for r in items]), 1
            ):
                print(f"{i}/{len(items)} {result}", flush=True)


if __name__ == "__main__":
    main()
