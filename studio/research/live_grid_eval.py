"""Freeze, render, and score a paired GTZAN live-clock experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

Record = dict[str, Any]
CONDITIONS = (
    "clean",
    "room",
    "crowd",
    "bleed",
    "compression",
    "mono",
    "aac",
    "opus",
    "live",
    "live-opus",
)
TEST_CONDITIONS = ("clean", "live", "live-opus")


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path: Path, data: Any) -> None:
    with path.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")


def freeze(data: Path, output: Path) -> None:
    split = data / "seungheondoh-gtzan-bind-ba33dc7/dataset/split/sturm2013faults"
    annotations = data / "CPJKU-beat_this_annotations-c3c47fd/gtzan/annotations/beats"
    audio = data / "gtzan/Data/genres_original"
    rows = []
    hashes: set[str] = set()
    for name, file_name, count in (
        ("tune", "valid_filtered.txt", 2),
        ("test", "test_filtered.txt", 4),
    ):
        groups: dict[str, list[Record]] = {}
        for line in (split / file_name).read_text().splitlines():
            path = audio / line
            label = annotations / ("gtzan_" + path.stem.replace(".", "_") + ".beats")
            if not path.is_file() or not label.is_file():
                continue
            try:
                info = sf.info(path)
                beats = np.loadtxt(label, ndmin=2)
            except (ValueError, RuntimeError):
                # Unreadable or missing beat labels are not eligible.
                continue
            if (
                not 29 <= info.duration <= 31
                or beats.shape[1] != 2
                or len(beats) < 12
                or not np.isfinite(beats).all()
                or beats[0, 0] < 0
                or beats[-1, 0] >= info.duration
                or np.any(np.diff(beats[:, 0]) <= 0)
                or not np.all(np.isin(beats[:, 1], [1, 2, 3, 4]))
                or not np.all((beats[:-1, 1] % 4 + 1) == beats[1:, 1])
            ):
                continue
            groups.setdefault(path.parent.name, []).append(
                {
                    "id": path.stem,
                    "source": str(path),
                    "label": str(label),
                    "source_sha256": digest(path),
                    "label_sha256": digest(label),
                    "sort": hashlib.sha256(line.encode()).hexdigest(),
                    "split": name,
                    "seconds": info.duration,
                }
            )
        for genre, group in sorted(groups.items()):
            eligible = [
                row
                for row in sorted(group, key=lambda row: row["sort"])
                if row["source_sha256"] not in hashes
            ]
            if len(eligible) < count:
                raise ValueError(f"Insufficient eligible {name} {genre}")
            for row in eligible[:count]:
                if row["source_sha256"] in hashes:
                    raise ValueError("Duplicate audio in the frozen split")
                hashes.add(row["source_sha256"])
                rows.append(
                    row | {"conditions": list(CONDITIONS if name == "tune" else TEST_CONDITIONS)}
                )
    if len(rows) != 60:
        raise ValueError(f"Unexpected frozen cohort: {len(rows)}")
    save(output, rows)


def render_item(row: Record, condition: str, output: Path) -> Record:
    from recording_timeline.audio import render_reference
    from research.live_separation_conditions import codec_roundtrip, render

    source = Path(row["source"])
    if digest(source) != row["source_sha256"]:
        raise ValueError("Frozen audio changed")
    x, sr = sf.read(source, always_2d=True)
    if sr != 22050:
        raise ValueError("Unexpected GTZAN sample rate")
    x = signal.resample_poly(x, 2, 1, axis=0)
    _, mix, _ = render({"mix": x}, ("mix",), condition)
    folder = output / row["id"] / condition
    folder.mkdir(parents=True, exist_ok=False)
    raw = folder / "pre-codec.wav"
    sf.write(raw, mix, 44100, subtype="FLOAT")
    rendered = raw
    lag = 0
    if condition in ("aac", "opus", "live", "live-opus"):
        codec = "aac" if condition in ("aac", "live") else "opus"
        codec_roundtrip(raw, codec)
        rendered = folder / "decoded.wav"
        decoded, _ = sf.read(rendered, always_2d=True)
        # Diagnostic only: no label/audio alignment is corrected.
        corr = signal.correlate(decoded[:, 0], mix[:, 0], method="fft")
        center = len(mix) - 1
        lag = int(np.argmax(corr[center - 1024 : center + 1025]) - 1024)
    target = folder / "audio.flac"
    _, _, _, info = render_reference(rendered, target, None, None)
    return {
        "path": str(target),
        "sha256": digest(target),
        "seconds": info["duration_seconds"],
        "codec_lag_samples": lag,
        "condition": condition,
        "id": row["id"],
    }


def events(bars: list[Record]) -> tuple[list[float], list[float]]:
    return (
        [b for bar in bars for b in bar["beats"]],
        [bar["start"] for bar in bars if bar["kind"] == "measure"],
    )


def predict(path: Path, method: str, raw: Record | None = None) -> Record:
    from acoustic.rhythm import _grid, source_timeline
    from recording_timeline.audio import decode_reference

    x = decode_reference(path)
    from acoustic.live_onsets import robust_grid
    from acoustic.live_rhythm import from_events

    grid = None
    if method in ("model", "cascade"):
        assert raw is not None
        grid = from_events(x, raw["raw_beats"], raw["raw_downbeats"], 4)
    if grid is None and method in ("dsp", "cascade"):
        grid = robust_grid(x, 4)
    tempo, beats, candidates, source, downbeat = grid or _grid(x, None, 4, None)
    bars = source_timeline(x, beats, tempo, 4, downbeat, 4)
    b, d = events(bars)
    return {"tempo": tempo, "source": source, "beats": b, "downbeats": d, "candidates": candidates}


def score(row: Record, prediction: Record) -> Record:
    import mir_eval  # type: ignore[import-not-found]

    label = Path(row["label"])
    if digest(label) != row["label_sha256"]:
        raise ValueError("Frozen label changed")
    ref = np.loadtxt(label, ndmin=2)
    beats = np.asarray([t for t in prediction["beats"] if 0 <= t < row["seconds"]])
    downbeats = np.asarray([t for t in prediction["downbeats"] if 0 <= t < row["seconds"]])
    tempo = 60 / np.median(np.diff(ref[:, 0]))
    rel = abs(prediction["tempo"] - tempo) / tempo
    return {
        "beat_f": float(mir_eval.beat.f_measure(ref[:, 0], beats, f_measure_threshold=0.07)),
        "downbeat_f": float(
            mir_eval.beat.f_measure(ref[ref[:, 1] == 1, 0], downbeats, f_measure_threshold=0.07)
        ),
        "cmlt": float(mir_eval.beat.continuity(ref[:, 0], beats)[1]),
        "tempo_error": float(rel),
        "tempo_correct": bool(rel <= 0.04),
        "fallback": prediction["source"] == "fallback",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("freeze", "render", "baseline", "dsp", "model", "cascade", "score")
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=("tune", "test"))
    parser.add_argument("--renders", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--combined-only", action="store_true")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.data, args.manifest)
        return
    rows = [r for r in json.loads(args.manifest.read_text()) if r["split"] == args.split]
    if not rows:
        raise ValueError("Missing split")
    if args.action == "render":
        items = []
        for r in rows:
            for condition in r["conditions"]:
                items.append(render_item(r, condition, args.output))
                print(r["id"], condition, flush=True)
        save(args.output / "renders.json", items)
    elif args.action != "score":
        items = []
        for r in json.loads(args.renders.read_text()):
            if args.combined_only and r["condition"] not in TEST_CONDITIONS:
                continue
            p = Path(r["path"])
            if digest(p) != r["sha256"]:
                raise ValueError("Frozen render changed")
            items.append(r | predict(p, args.action, r))
            print(r["id"], r["condition"], items[-1]["source"], flush=True)
        save(args.output, items)
    else:
        lookup = {r["id"]: r for r in rows}
        preds = json.loads(args.predictions.read_text())
        expected = {
            (r["id"], c)
            for r in rows
            for c in r["conditions"]
            if not args.combined_only or c in TEST_CONDITIONS
        }
        if len(preds) != len(expected) or {(r["id"], r["condition"]) for r in preds} != expected:
            raise ValueError("Incomplete predictions")
        save(args.output, [r | score(lookup[r["id"]], r) for r in preds])


if __name__ == "__main__":
    main()
