"""Held-out IDMT isolated keyboard/synth chord probe on the authored 2 s clock."""

import argparse
import copy
import hashlib
import json
import resource
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.chord_estimation import (
    ChordSettings,
    HarmonyAudio,
    apply_chord_path,
    chord_boundaries,
    decode_chords,
    model_logits,
    note_features,
    rotated_features,
)
from acoustic.chord_model import WEIGHTS
from acoustic.chord_refinement import (
    NoteSettings,
    apply_refined_path,
    decode_with_notes,
    learned_scores,
)
from acoustic.features import RATE, Audio
from acoustic.media import decode
from acoustic.note_model import BasicPitch
from research.chord_accuracy import Record, adjusted_reference, digest, markings, metrics, write
from research.chord_round2 import load_selection, report_rows, verify_frozen

MD5 = "af2239fcc468ce653c9d9350ceaa3eb5"
SOURCE = "https://zenodo.org/records/7544213"
CLIP_SECONDS = 60


def clip_predictions(
    args: tuple[Path, int, int, str, NoteSettings, Audio, Audio, Path],
) -> Record:
    audio_path, start, stop, family, config, weights, note_weights, target = args
    if target.exists():
        return json.loads(target.read_text())
    audio = np.asarray(np.load(audio_path, mmap_mode="r")[start:stop])
    duration = len(audio) / RATE
    # The authored sequence changes every 2 s. Use a fixed 4-step grid,
    # independently reset at each complete 60 s excerpt.
    timeline = [
        {
            "bar": i + 1,
            "start": float(a),
            "end": min(float(a + 2), duration),
            "cell_starts": np.arange(a, min(a + 2, duration), 0.125).tolist(),
        }
        for i, a in enumerate(np.arange(0, duration, 2.0))
    ]
    source = {
        "tempo": 120.0,
        "beats_per_bar": 4,
        "steps_per_beat": 4,
        "timeline": timeline,
        "key_candidate": None,
    }
    clock = chord_boundaries(source)
    chroma, bass, strength = HarmonyAudio(audio).features(clock)
    spans = [asdict(n) for n in BasicPitch().predict(audio, family=family)]
    notes, low = note_features([{"name": family, "model_notes": spans}], clock)
    features = {
        "chroma": chroma,
        "bass": bass,
        "strength": strength,
        "note_chroma": notes,
        "note_bass": low,
    }
    baseline = copy.deepcopy(source)
    base = ChordSettings(bass_weight=0.0, key_weight=0.12, seventh_bias=-0.02, switch_cost=0.16)
    path = decode_chords(
        chroma,
        bass,
        strength,
        None,
        base,
        0.01 * model_logits(rotated_features(chroma, bass), np.asarray(WEIGHTS)),
    )
    apply_chord_path(baseline, path, chroma)
    candidate = copy.deepcopy(source)
    if notes.any():
        path = decode_with_notes(
            candidate, features, config, *learned_scores(features, weights, note_weights)
        )
        apply_refined_path(candidate, path, features, config)
    else:
        candidate = copy.deepcopy(baseline)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    result = {
        "start": start / RATE,
        "duration": duration,
        "peak_rss_bytes": peak,
        "baseline": markings(baseline),
        "candidate": markings(candidate),
    }
    write(target, result)
    return result


def join_clips(clips: list[Record], key: str) -> list[list[Any]]:
    """Merge contiguous identical labels without creating artificial file splits."""
    result: list[list[Any]] = []
    for clip in clips:
        offset = clip["start"]
        for a, b, label in clip[key]:
            if result and result[-1][2] == label and abs(result[-1][1] - (a + offset)) < 1e-7:
                result[-1][1] = b + offset
            else:
                result.append([a + offset, b + offset, label])
    return result


def run(experiment: Path) -> None:
    archive = experiment / "datasets/idmt/verified-download.zip"
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != MD5:
            raise ValueError("IDMT archive checksum mismatch")
    config, weights, note_weights = load_selection(experiment / "round2-selection/product")
    output = experiment / "round2-test/idmt"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(archive) as z:
        lab = z.read("IDMT-SMT-CHORDS/non_guitar/non_guitar_annotation.lab").decode("utf-8")
        reference: list[list[Any]] = [
            [float(a), float(b), label]
            for a, b, label in (line.split() for line in lab.splitlines() if line.strip())
        ]
        end = float(reference[-1][1])
        for name in sorted(z.namelist()):
            if "/non_guitar/" not in name or not name.endswith(".wav"):
                continue
            item = Path(name).stem
            rowfile = output / f"{item}.json"
            if rowfile.exists():
                rows.append(json.loads(rowfile.read_text()))
                continue
            audio_file = output / Path(name).name
            if not audio_file.exists():
                with z.open(name) as src, audio_file.open("wb") as dest:
                    while block := src.read(1 << 20):
                        dest.write(block)
            folder = output / "clip-cache" / item
            folder.mkdir(parents=True, exist_ok=True)
            audio_path = folder / "decoded.npy"
            if not audio_path.exists():
                np.save(audio_path, decode(audio_file)[: round(end * RATE)])
            samples = len(np.load(audio_path, mmap_mode="r"))
            duration = samples / RATE
            if duration < end - 0.01:
                raise ValueError(f"IDMT recording shorter than annotations: {item}")
            family = "synth" if "pad" in item.lower() or "organ" in item.lower() else "keys"
            size = RATE * CLIP_SECONDS
            jobs = [
                (
                    audio_path,
                    start,
                    min(start + size, samples),
                    family,
                    config,
                    weights,
                    note_weights,
                    folder / f"clip-{start:012d}.json",
                )
                for start in range(0, samples, size)
            ]
            clips = []
            # A fresh process per excerpt prevents allocator retention across
            # this long synthetic sequence; each model job remains small.
            with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1) as pool:
                for clip in pool.map(clip_predictions, jobs):
                    if clip["peak_rss_bytes"] > 1.5 * 1024**3:
                        raise MemoryError("IDMT clip exceeded the small-model resource budget")
                    clips.append(clip)
                    print(item, "clip", len(clips), "/", len(jobs), flush=True)
            baseline, candidate = join_clips(clips, "baseline"), join_clips(clips, "candidate")
            ref = adjusted_reference(reference, duration)
            row: Record = {
                "id": item,
                "group": item,
                "role": family,
                "audio_sha256": digest(audio_file),
                "source_url": SOURCE,
                "duration": duration,
                "clip_seconds": CLIP_SECONDS,
                "clips": len(clips),
                "max_clip_rss_bytes": max(c["peak_rss_bytes"] for c in clips),
                "master": metrics(ref, baseline),
                "candidate": metrics(ref, candidate),
                "estimate": candidate,
                "reference": ref,
            }
            write(rowfile, row)
            rows.append(row)
            print(item, row["master"]["sevenths"], row["candidate"]["sevenths"], flush=True)
    report_rows(output, rows, ("master",))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    verify_frozen(args.experiment)
    run(args.experiment)


if __name__ == "__main__":
    main()
