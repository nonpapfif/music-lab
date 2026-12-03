"""Build singer-disjoint multivoice Mantra AU renders for the harmony benchmark."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from research.render_vocal_fx import hash_file
from research.repair_vocal_fx_eq import pcm
from scripts.measure_fx import BLOCK, BYPASS, RATE

TUNE = (4, 5, 6, 7, 11, 12, 14, 18, 20, 22, 24, 25, 27, 30, 33)
TEST = (1, 2, 10, 13, 15, 19, 21, 23, 26, 29, 32, 34, 35, 37)
# Fresh singers-disjoint-from-tune tracks; their singers appear only in TEST.
HOLDOUT2 = (3, 8, 17, 28, 31, 36, 38, 39)
ARCHIVE_SHA = "e0d6b99d3f9c594afe5ae5c4d7bdacebe569e53b809e90b89d1c771c4f9990e3"
SCALES = ((0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10))
POOLS = (
    [-12, -12, -7, -5, -5, -4, -4, -3, -3, 3, 3, 4, 4, 5, 7, 7, 12, 12, 8],
    [-7, -5, -4, -3, -3, -2, -2, -2, -2, 2, 2, 2, 2, 3, 4, 4, 5, 7],
)
Note = tuple[float, float, float]
signal = importlib.import_module("scipy.signal")
wavfile = importlib.import_module("scipy.io.wavfile")


def key_fit(notes: list[Note]) -> tuple[int, int]:
    weights = np.zeros(12)
    for a, b, p in notes:
        weights[round(p) % 12] += b - a
    profiles = (
        (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
        (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17),
    )
    _, _, key, mode = max(
        (
            round(float(sum(weights[(root + p) % 12] for p in scale)), 2),
            float(weights @ np.roll(profiles[i], root)),
            root,
            i + 1,
        )
        for i, scale in enumerate(SCALES)
        for root in range(12)
    )
    return key, mode


def gate(x: NDArray[np.floating[Any]], spans: list[tuple[float, float]]) -> NDArray[np.float64]:
    env = np.zeros(x.shape[-1])
    for a, b in spans:
        i, j = max(0, round(a * RATE)), min(len(env), round(b * RATE))
        n = min(round(0.05 * RATE), (j - i) // 2)
        env[i:j] = 1
        if n > 0:
            env[i : i + n] = np.linspace(0, 1, n)
            env[j - n : j] = np.linspace(1, 0, n)
    return np.asarray(x * env, dtype=np.float64)


def settings(
    voices: list[dict[str, Any]],
    scale: int,
    key: int,
    humanize: bool,
    solo: int | None,
) -> dict[str, float]:
    values: dict[str, float] = dict(BYPASS)
    values.update(
        {
            "Harmonies Section Active": 1,
            "Harmonies MIDI Mode": 0,
            "Scale": scale,
            "Key Root Note": key,
            "Harmonies DI Mute": 1,
            "Harmonies DI Level": 0.9411765,
            "Harmonies Level": 0.85,
            "Harmonies Width": 1,
            "Harmonies Low Cut": 0,
            "Harmonies High Cut": 1,
            "Harmonies Scale Snap": 0,
            "Harmonies Pitch Randomization": 0.6 if humanize else 0,
            "Harmonies Time Randomization": 0.5 if humanize else 0,
        }
    )
    for i in range(4):
        values[f"Link Voice Pair {i + 1}"] = 0
        for side in ("L", "R"):
            prefix = f"Voice {i + 1} {side} "
            v = voices[i] if i < len(voices) else None
            active = v is not None and (side == "L" or v["pair"])
            values[prefix + "Active"] = int(active and (solo is None or solo == i))
            if v is not None:
                shift = v["shift"]
                values.update(
                    {
                        prefix + "Level": v["level"],
                        prefix + "Offset": 0.5,
                        prefix + "Pan": (0.25 if side == "L" else 0.75) if v["pair"] else v["pan"],
                        prefix + "Octave": 1,
                        prefix + "Semitones": 0.5 if scale else (shift + 12) / 24,
                        prefix + "Interval": (shift + 7) / 14 if scale else 0.5,
                    }
                )
    return values


def render(root: Path, archive: Path, host: Path, split: str, track: int) -> None:
    folder = root / split / f"vocadito_{track}"
    if (folder / "complete.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=False)
    member = f"vocadito_{track}"
    with zipfile.ZipFile(archive) as z:
        z.extract(f"Audio/{member}.wav", folder)
        metadata = z.read(f"Annotations/Notes/{member}_notesA1.csv").decode()
        f0 = z.read(f"Annotations/F0/{member}_f0.csv")
    (folder / "source-f0.csv").write_bytes(f0)
    (folder / "source-notes.csv").write_text(metadata)
    samplerate, original = wavfile.read(folder / "Audio" / f"{member}.wav")
    notes = [
        (float(a), float(a) + float(d), float(69 + 12 * np.log2(float(h) / 440)))
        for a, h, d in csv.reader(metadata.splitlines())
        if float(h) > 0
    ]
    start = max(0.0, notes[0][0] - 0.5)
    x = original[round(start * samplerate) : round((start + 24) * samplerate)].astype(float)
    if x.ndim != 1:
        raise ValueError("Expected mono recording")
    x = signal.resample_poly(x, RATE, samplerate)
    x *= 0.35 / np.max(abs(x))
    length = len(x) / RATE
    notes = [
        (max(0.0, a - start), min(length, b - start), p)
        for a, b, p in notes
        if b > start and a < start + length
    ]
    key, mode = key_fit(notes)
    source = np.zeros(int(np.ceil((len(x) + RATE * 3) / BLOCK) * BLOCK), np.float32)
    source[RATE : RATE + len(x)] = x
    source.tofile(folder / "source.f32")
    seed = 2026120402 if split == "holdout2" else 20261204
    rng = np.random.default_rng(seed + track * 131)
    jobs: list[dict[str, Any]] = [{"id": "di", "settings": dict(BYPASS), "midi": False}]
    records: list[dict[str, Any]] = []
    for i in range(8):
        name = f"{i:02d}"
        scale = mode if i % 2 else 0
        choices, counts = np.unique(POOLS[int(bool(scale))], return_counts=True)
        shifts = rng.choice(choices, size=1 + i % 3, replace=False, p=counts / counts.sum())
        voices = [
            {
                "shift": int(s),
                "pair": bool(rng.integers(2)),
                "level": float(rng.uniform(0.5, 0.74)),
                "pan": float(rng.uniform(0.15, 0.85)),
            }
            for s in sorted(shifts)
        ]
        unison, humanize = i % 4 == 2, i % 4 >= 2
        slots = voices + (
            [{"shift": 0, "pair": True, "level": 0.55, "pan": 0.25}] if unison else []
        )
        edges = [
            0.0,
            *(
                (b + c) / 2
                for (_, b, _), (c, _, _) in zip(notes, notes[1:], strict=False)
                if c - b > 0.25
            ),
            length,
        ]
        spans = [(0.0, length)]
        if i % 2 and len(edges) > 2:
            a = int(rng.integers(len(edges) - 1))
            b = int(rng.integers(a + 1, len(edges)))
            spans = [(edges[a], edges[b])]
        bus = settings(slots, scale, key, humanize, None)
        jobs.append({"id": name + "-bus", "settings": bus, "midi": False})
        for j in range(len(voices)):
            jobs.append(
                {
                    "id": f"{name}-solo-{j}",
                    "settings": settings(slots, scale, key, humanize, j),
                    "midi": False,
                }
            )
        records.append(
            {
                "id": f"{member}/{name}",
                "split": split,
                "track": track,
                "key": key,
                "key_mode": "major" if mode == 1 else "minor",
                "scale": scale,
                "voices": voices,
                "humanize": humanize,
                "unison_double": unison,
                "segments": spans,
                "lead_notes": notes,
                "origin": start,
                "length": length,
                "settings": bus,
                "source_sha256": hash_file(folder / "Audio" / f"{member}.wav"),
            }
        )
    (folder / "jobs.json").write_text(json.dumps(jobs, indent=2))
    with (folder / "host.log").open("w") as log:
        subprocess.run(
            [str(host), str(folder / "source.f32"), str(folder / "jobs.json"), str(folder)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=3600,
        )
    for job in jobs:
        readback = json.loads((folder / f"{job['id']}.json").read_text())
        for k, v in job["settings"].items():
            if abs(readback[k] - v) > 0.0001:
                raise ValueError(f"Readback mismatch: {job['id']} {k}: {v}, {readback[k]}")

    def audio(name: str) -> NDArray[np.float64]:
        return np.asarray(pcm(folder / f"{name}.f32")[:, RATE : RATE + len(x)], dtype=np.float64)

    def save(name: str, data: NDArray[np.floating[Any]]) -> None:
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite AU output")
        wavfile.write(folder / name, RATE, data.T.astype(np.float32))

    lead = audio("di")
    save("lead.wav", lead)
    for i, record in enumerate(records):
        name = f"{i:02d}"
        backing = gate(audio(name + "-bus"), record["segments"])
        save(name + "-backing.wav", backing)
        save(name + "-mix.wav", lead + backing)
        for j in range(len(record["voices"])):
            solo = f"{name}-solo-{j}"
            save(solo + ".wav", gate(audio(solo), record["segments"]))
        (folder / (name + ".json")).write_text(json.dumps(record, indent=2))
    (folder / "complete.json").write_text(
        json.dumps(
            {str(p.relative_to(folder)): hash_file(p) for p in folder.glob("*.wav")}, indent=2
        )
    )
    print(split, track, len(records), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("host", type=Path)
    p.add_argument("split", choices=("tune", "test", "holdout2"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--tracks", type=int, nargs="+")
    args = p.parse_args()
    if hash_file(args.archive) != ARCHIVE_SHA:
        raise ValueError("Vocadito archive checksum mismatch")
    allowed = {"tune": TUNE, "test": TEST, "holdout2": HOLDOUT2}[args.split]
    if args.tracks and set(args.tracks) - set(allowed):
        raise ValueError("Track outside the declared split")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(
            pool.map(
                lambda t: render(args.root, args.archive, args.host, args.split, t),
                args.tracks or allowed,
            )
        )


if __name__ == "__main__":
    main()
