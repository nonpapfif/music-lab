"""Convert independent solo AU renders and human labels into note and frame truth."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.features import RATE, Audio
from acoustic.file_identity import file_sha256
from acoustic.media import decode
from research.vocal_harmony_data import clipped
from research.vocal_harmony_decode import diatonic_shift

TUNE = (4, 5, 6, 7, 11, 12, 14, 18, 20, 22, 24, 25, 27, 30, 33)
TEST = (1, 2, 10, 13, 15, 19, 21, 23, 26, 29, 32, 34, 35, 37)
HOLDOUT2 = (3, 8, 17, 28, 31, 36, 38, 39)
STEP = 220
DT = STEP / RATE


def solo_f0(path: Path) -> tuple[Audio, Audio]:
    librosa = importlib.import_module("librosa")
    x = decode(path)
    # Solo render has only one shift, even if the L/R pair is enabled.
    # Independent YIN estimator, not a candidate transcriber.
    hz = librosa.yin(x, fmin=40.0, fmax=2000.0, sr=RATE, frame_length=2048, hop_length=STEP)
    frame = np.lib.stride_tricks.sliding_window_view(np.pad(x, 1024), 2048)[::STEP]
    rms = np.sqrt(np.mean(frame * frame, axis=1))
    hz[rms < max(0.0001, float(np.max(rms)) * 0.015)] = 0
    return np.arange(len(hz), dtype=np.float64) * DT, np.asarray(hz, dtype=np.float64)


def source_f0(folder: Path, record: dict[str, Any], time: Audio) -> Audio:
    annot = np.loadtxt(folder / "source-f0.csv", delimiter=",")
    return np.interp(time + record["origin"], annot[:, 0], annot[:, 1], left=0, right=0)


def local_period(x: Audio, center: float, expected: float) -> float | None:
    """Refine unavailable YIN labels from actual solo periodicity near the known register."""
    hz = 440 * 2 ** ((expected - 69) / 12)
    a, b = max(0, round((center - 0.045) * RATE)), min(len(x), round((center + 0.045) * RATE))
    y = x[a:b].copy()
    if len(y) < 256:
        return None
    y -= y.mean()
    if np.sqrt(np.mean(y * y)) < 0.0003:
        return None
    low = max(2, int(RATE / (hz * 2 ** (2.5 / 12))))
    high = min(len(y) // 2, int(RATE / (hz * 2 ** (-2.5 / 12))))
    if high - low < 3:
        return None
    values = []
    for lag in range(low, high + 1):
        left, right = y[:-lag], y[lag:]
        values.append(
            float(left @ right) / max(1e-9, float(np.linalg.norm(left) * np.linalg.norm(right)))
        )
    j = int(np.argmax(values))
    if j == 0 or j == len(values) - 1 or values[j] < 0.45:
        return None
    before, middle, after = values[j - 1 : j + 2]
    delta = 0.5 * (before - after) / max(1e-10, 2 * middle - before - after)
    refined_lag = low + j - delta
    return float(69 + 12 * np.log2(RATE / (refined_lag * 440)))


def measure_latency(root: Path, output: Path) -> None:
    detail = []
    # Fix the calibration subset to the first three tuning singers.
    for track in TUNE[:3]:
        folder = root / "tune" / f"vocadito_{track}"
        if not (folder / "complete.json").is_file():
            raise ValueError(f"Missing completed tune render {track}")
        r = json.loads((folder / "00.json").read_text())
        time, hz = solo_f0(folder / "00-solo-0.wav")
        shift = r["voices"][0]["shift"]
        values = []
        for lag in np.arange(-0.02, 0.151, 0.005):
            lead = source_f0(folder, r, time - lag) * 2 ** (shift / 12)
            voiced = (lead > 0) & (hz > 0)
            cents = 1200 * np.abs(np.log2(np.maximum(hz, 1) / np.maximum(lead, 1)))
            values.append((float(np.mean((cents < 50) & voiced)), float(lag)))
        best = max(values)
        detail.append({"track": track, "lag": best[1], "support": best[0]})
    result = {"latency": float(np.median([r["lag"] for r in detail])), "tracks": detail}
    with output.open("x") as f:
        json.dump(result, f, indent=2)


def truth(
    root: Path, split: str, latency: float, output: Path, tracks: list[int] | None = None
) -> None:
    output.mkdir(parents=True, exist_ok=False)
    manifest = []
    allowed = {"tune": TUNE, "test": TEST, "holdout2": HOLDOUT2}[split]
    if tracks is not None and set(tracks) - set(allowed):
        raise ValueError("Track outside selected split")
    for track in tracks or allowed:
        src = root / split / f"vocadito_{track}"
        receipt = json.loads((src / "complete.json").read_text())
        for name, digest in receipt.items():
            if file_sha256(src / name) != digest:
                raise ValueError(f"Changed AU render: {src / name}")
        for i in range(8):
            name = f"{i:02d}"
            r = json.loads((src / (name + ".json")).read_text())
            folder = output / f"vocadito_{track}-{name}"
            folder.mkdir()
            lead = [tuple(n) for n in r["lead_notes"]]
            key = {"root": r["key"], "mode": r["key_mode"]}
            voice_notes = []
            times = np.arange(0, r["length"], 0.01)
            lead_hz = source_f0(src, r, times)
            frame_hz = [lead_hz]
            fallback = 0
            fallback_indices = []
            local_refinements = 0
            for j, voice in enumerate(r["voices"]):
                shift = voice["shift"]
                solo = src / f"{name}-solo-{j}.wav"
                # Chromatic truth is directly controlled. Diatonic voices
                # need the actual rendered F0 to resolve off-scale notes.
                tt, hz = solo_f0(solo)
                shifted = np.interp(times + latency, tt, hz, left=0, right=0)
                gate = np.zeros(len(times), bool)
                for a, b in r["segments"]:
                    gate |= (times >= a) & (times < b)
                if not r["scale"]:
                    shifted = lead_hz * 2 ** (shift / 12)
                shifted[~gate | (lead_hz <= 0)] = 0
                frame_hz.append(shifted)
                ns: list[tuple[float, float, float]] = []
                solo_audio: Audio | None = None
                for span in r["segments"]:
                    for a, b, p in clipped(lead, 0.0, r["length"], tuple(span)):
                        if r["scale"]:
                            expected = p + diatonic_shift(round(p), shift, key)
                            margin = min(0.025, 0.2 * (b - a))
                            values = hz[
                                (tt >= a + latency + margin)
                                & (tt < b + latency - margin)
                                & (hz > 0)
                            ]
                            actual = 69 + 12 * np.log2(values / 440)
                            # A valid YIN estimate may reflect an off-scale
                            # note; octave errors and unvoiced samples do not.
                            actual = actual[abs(actual - expected) < 2.1]
                            if len(actual):
                                pitch = float(np.median(actual))
                            else:
                                if solo_audio is None:
                                    solo_audio = decode(solo)
                                local = local_period(solo_audio, (a + b) / 2 + latency, expected)
                                if local is None:
                                    pitch = expected
                                    fallback += 1
                                    fallback_indices.append([j, len(ns)])
                                else:
                                    pitch = local
                                    local_refinements += 1
                        else:
                            pitch = p + shift
                        ns.append((a, b, pitch))
                voice_notes.append(ns)
            np.savez_compressed(folder / "f0.npz", time=times, hz=np.stack(frame_hz))
            record = {
                "id": f"mantra-{track}-{name}",
                "split": split,
                "dataset": "mantra",
                "group": f"vocadito-{track}",
                "length": r["length"],
                "key": key,
                "lead_notes": lead,
                "voices": voice_notes,
                "shifts": [v["shift"] for v in r["voices"]],
                "scale": r["scale"],
                "unison_double": r["unison_double"],
                "humanize": r["humanize"],
                "gate": r["segments"],
                "fallback_notes": fallback,
                "fallback_indices": fallback_indices,
                "local_period_refinements": local_refinements,
                "paths": {
                    "lead": str(src / "lead.wav"),
                    "backing": str(src / f"{name}-backing.wav"),
                    "mix": str(src / f"{name}-mix.wav"),
                },
                "extra_files": [
                    str(src / (name + ".json")),
                    str(src / "source-f0.csv"),
                    str(src / "source-notes.csv"),
                    str(src / "complete.json"),
                    *[str(src / f"{name}-solo-{j}.wav") for j in range(len(voice_notes))],
                ],
            }
            path = folder / "truth.json"
            path.write_text(json.dumps(record, indent=2))
            manifest.append(str(path))
        print(split, track, flush=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))


def repair_frames(manifest: Path, output: Path) -> None:
    """Keep note truths and use controlled chromatic F0, masked to voiced lead."""
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for file in json.loads(manifest.read_text()):
        p = Path(file)
        r = json.loads(p.read_text())
        with np.load(p.parent / "f0.npz") as z:
            time, hz = z["time"], z["hz"].copy()
        folder = output / r["id"]
        folder.mkdir()
        gate = np.zeros(len(time), bool)
        for a, b in r["gate"]:
            gate |= (time >= a) & (time < b)
        for i, shift in enumerate(r["shifts"], 1):
            if not r["scale"]:
                hz[i] = hz[0] * 2 ** (shift / 12)
            hz[i, ~gate | (hz[0] <= 0)] = 0
        np.savez_compressed(folder / "f0.npz", time=time, hz=hz)
        r["extra_files"].append(file)
        dest = folder / "truth.json"
        dest.write_text(json.dumps(r, indent=2))
        records.append(str(dest))
    (output / "manifest.json").write_text(json.dumps(records, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("latency", "tune", "test", "holdout2"))
    p.add_argument("output", type=Path)
    p.add_argument("--latency", type=Path)
    p.add_argument("--tracks", type=int, nargs="+")
    p.add_argument("--frames-only", type=Path)
    a = p.parse_args()
    if a.frames_only:
        repair_frames(a.frames_only, a.output)
    elif a.mode == "latency":
        measure_latency(a.root, a.output)
    else:
        if a.latency is None:
            p.error("--latency required")
        truth(
            a.root, a.mode, float(json.loads(a.latency.read_text())["latency"]), a.output, a.tracks
        )


if __name__ == "__main__":
    main()
