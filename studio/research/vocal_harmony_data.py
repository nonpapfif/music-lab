"""Build deterministic choir mixtures from checksum-verified public multitracks."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from acoustic.features import RATE, Audio
from acoustic.file_identity import file_sha256

ARCHIVES = {
    "csd": "7a9643609a1c3902b5255d78dbba3303",
    "esmuc": "ba2b4b5c4326dbe0a6d391167fa30574",
    "dcs": "2f2a81852169a2e5e5d2c76d8ef82180",
}
PARTS = {"S": "soprano", "A": "alto", "T": "tenor", "B": "bass"}
Note = tuple[float, float, float]


@dataclass
class Singer:
    name: str
    part: str
    audio: Audio
    f0: Audio
    notes: list[Note]


def midi(hz: float) -> float:
    return 69 + 12 * math.log2(hz / 440)


def read_table(z: zipfile.ZipFile, name: str, delimiter: str | None = None) -> Audio:
    return np.atleast_2d(np.loadtxt(io.BytesIO(z.read(name)), delimiter=delimiter))


def load_singer(
    z: zipfile.ZipFile,
    wave: str,
    part: str,
    f0: str,
    lab: str,
    dcs: bool = False,
) -> Singer:
    x, rate = sf.read(io.BytesIO(z.read(wave)), dtype="float64", always_2d=True)
    x = resample_poly(x.mean(axis=1), RATE, rate)
    f = read_table(z, f0, "," if dcs else None)
    rows = read_table(z, lab, "," if dcs else None)
    notes = []
    for a, b, c in rows:
        end, pitch = (b, c) if dcs else (a + c, midi(float(b)) if b > 0 else -1)
        if pitch < 0 or end <= a:
            continue
        voiced = f[(f[:, 0] >= a) & (f[:, 0] < end) & (f[:, 1] > 0), 1]
        if len(voiced):
            pitch = midi(float(np.median(voiced)))
        notes.append((float(a), float(end), float(pitch)))
    return Singer(wave, part, x, f, notes)


def groups(z: zipfile.ZipFile, dataset: str) -> dict[str, list[tuple[str, str, str, str]]]:
    names = set(z.namelist())
    result: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    for w in sorted(names):
        if dataset == "csd":
            m = re.fullmatch(r"(.*/CSD_(\w+)_(\w+))_[1-4]\.wav", w)
            if m:
                result[m[2]].append((w, m[3], w[:-4] + ".f0", m[1] + "_notes.lab"))
        elif dataset == "esmuc":
            m = re.fullmatch(r"((\w+_FT_take\d+)_([SATB])\d+)\.wav", w)
            if m and m[1] + ".f0" in names and m[1] + ".lab" in names:
                result[m[2]].append((w, PARTS[m[3]], m[1] + ".f0", m[1] + ".lab"))
        else:
            m = re.fullmatch(
                r"(.*/)audio_wav_22050_mono/(DCS_\w+_Quartet[AB]_Take04)_([SATB])\d_LRX\.wav", w
            )
            if m:
                f0 = m[1] + "annotations_csv_F0_manual/" + Path(w).stem + ".csv"
                lab = (
                    m[1]
                    + "annotations_csv_scorerepresentation/"
                    + m[2]
                    + "_Stereo_STM_"
                    + m[3]
                    + ".csv"
                )
                if f0 in names and lab in names:
                    result[m[2]].append((w, PARTS[m[3]], f0, lab))
    return {k: v for k, v in result.items() if len({row[1] for row in v}) == 4}


def gated(x: Audio, a: float, b: float) -> Audio:
    i, j = max(0, round(a * RATE)), min(len(x), round(b * RATE))
    y = np.zeros_like(x)
    y[i:j] = x[i:j]
    n = min(round(0.05 * RATE), (j - i) // 2)
    if n > 0:
        y[i : i + n] *= np.linspace(0, 1, n)
        y[j - n : j] *= np.linspace(1, 0, n)
    return y


def clipped(notes: list[Note], start: float, end: float, gate: tuple[float, float]) -> list[Note]:
    left, right = start + gate[0], min(end, start + gate[1])
    return [
        (max(a, left) - start, min(b, right) - start, p)
        for a, b, p in notes
        if min(b, right) - max(a, left) >= 0.03
    ]


def frame_labels(times: Audio, f0: Audio) -> Audio:
    """Use nearest annotated frame, never bridge a missing annotation interval."""
    right = np.searchsorted(f0[:, 0], times)
    a = np.clip(right - 1, 0, len(f0) - 1)
    b = np.clip(right, 0, len(f0) - 1)
    indices = np.where(abs(f0[a, 0] - times) <= abs(f0[b, 0] - times), a, b)
    hz = f0[indices, 1].copy()
    hz[abs(f0[indices, 0] - times) > 0.012] = 0.0
    return hz


def key_fit(notes: list[Note]) -> dict[str, Any]:
    weight = np.zeros(12)
    for a, b, p in notes:
        weight[round(p) % 12] += b - a
    scales = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}
    _, key, mode = max(
        (float(sum(weight[(root + d) % 12] for d in scale)), root, mode)
        for mode, scale in scales.items()
        for root in range(12)
    )
    return {"root": key, "mode": mode}


def build(archive: Path, dataset: str, output: Path) -> None:
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "md5").hexdigest()
    if digest != ARCHIVES[dataset]:
        raise ValueError(f"Bad archive checksum: {archive}")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with zipfile.ZipFile(archive) as z:
        for group, members in sorted(groups(z, dataset).items()):
            singers = [load_singer(z, *m, dcs=dataset == "dcs") for m in members]
            duration = min(len(s.audio) / RATE for s in singers)
            parts = sorted({s.part for s in singers})
            lead_pool = [s for s in singers if s.part != "bass"]
            # Every CSD window gets four independent mixtures. ESMUC uses two
            # and DCS manual-F0 quartets use four, with no automatic F0 truth.
            variants = 2 if dataset == "esmuc" else 4
            for offset in range(0, int(duration - 8) + 1, 20):
                length = min(20.0, duration - offset)
                for variant in range(variants):
                    name = f"{dataset}-{group}-{offset:03d}-{variant}"
                    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big")
                    rng = np.random.default_rng(seed)
                    lead = lead_pool[(offset // 20 * variants + variant) % len(lead_pool)]
                    choices = [p for p in parts if p != lead.part]
                    count = 1 + (offset // 20 + variant) % 3
                    chosen = rng.choice(choices, size=count, replace=False)
                    backs = [
                        cast(Singer, rng.choice([s for s in singers if s.part == p]))
                        for p in chosen
                    ]
                    span = (
                        (0.0, length)
                        if variant % 2 == 0
                        else (
                            float(rng.uniform(1, length / 3)),
                            float(rng.uniform(2 * length / 3, length - 1)),
                        )
                    )
                    lead_notes = clipped(lead.notes, offset, offset + length, (0.0, length))
                    back_notes = [clipped(s.notes, offset, offset + length, span) for s in backs]
                    if not lead_notes or any(not notes for notes in back_notes):
                        continue
                    folder = output / name
                    folder.mkdir()

                    def excerpt(s: Singer, start: int = offset, size: float = length) -> Audio:
                        return s.audio[start * RATE : start * RATE + round(size * RATE)].copy()

                    def normal(x: Audio) -> Audio:
                        return x * (0.05 / max(float(np.sqrt(np.mean(x * x))), 1e-8))

                    x = normal(excerpt(lead))
                    y = np.zeros_like(x)
                    gain_db = rng.uniform(-9, -2, size=count)
                    for s, g in zip(backs, gain_db, strict=True):
                        y += gated(normal(excerpt(s)), *span) * 10 ** (float(g) / 20)
                    peak = max(float(np.max(abs(x + y))), 0.95)
                    x, y = x * 0.95 / peak, y * 0.95 / peak
                    for label, data in (("lead", x), ("backing", y), ("mix", x + y)):
                        sf.write(folder / (label + ".wav"), data, RATE, subtype="FLOAT")
                    time = np.arange(0, length, 0.01)
                    f0s = np.stack([frame_labels(time + offset, s.f0) for s in [lead, *backs]])
                    f0s[1:, (time < span[0]) | (time >= span[1])] = 0
                    np.savez_compressed(folder / "f0.npz", time=time, hz=f0s)
                    record = {
                        "id": name,
                        "split": "test" if dataset == "csd" else "tune",
                        "dataset": dataset,
                        "group": f"{dataset}-{group}-{offset}",
                        "length": length,
                        "origin": offset,
                        "key": key_fit(lead_notes),
                        "lead_notes": lead_notes,
                        "voices": back_notes,
                        "gate": span,
                        "singers": [s.name for s in [lead, *backs]],
                        "gain_db": gain_db.tolist(),
                        "paths": {
                            k: str(folder / (k + ".wav")) for k in ("lead", "backing", "mix")
                        },
                    }
                    record["hashes"] = {p.name: file_sha256(p) for p in folder.iterdir()}
                    (folder / "truth.json").write_text(json.dumps(record, indent=2))
                    rows.append(str(folder / "truth.json"))
            print(dataset, group, len(rows), flush=True)
    (output / "manifest.json").write_text(json.dumps(rows, indent=2))


def rebuild_frames(archive: Path, dataset: str, manifest: Path, output: Path) -> None:
    """Repair frame interpolation in a new truth directory; reuse exact note/audio artifacts."""
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != ARCHIVES[dataset]:
            raise ValueError("Archive checksum mismatch")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    with zipfile.ZipFile(archive) as z:
        sources = {m[0]: m[2] for group in groups(z, dataset).values() for m in group}
        cache: dict[str, Audio] = {}
        for path in json.loads(manifest.read_text()):
            r = json.loads(Path(path).read_text())
            folder = output / r["id"]
            folder.mkdir()
            time = np.arange(0.0, r["length"], 0.01)
            values = []
            for singer in r["singers"]:
                if singer not in cache:
                    cache[singer] = read_table(
                        z, sources[singer], "," if dataset == "dcs" else None
                    )
                values.append(frame_labels(time + r["origin"], cache[singer]))
            hz = np.stack(values)
            a, b = r["gate"]
            hz[1:, (time < a) | (time >= b)] = 0
            np.savez_compressed(folder / "f0.npz", time=time, hz=hz)
            r["extra_files"] = [path]
            r["hashes"]["f0.npz"] = file_sha256(folder / "f0.npz")
            new = folder / "truth.json"
            new.write_text(json.dumps(r, indent=2))
            records.append(str(new))
    (output / "manifest.json").write_text(json.dumps(records, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=ARCHIVES)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--frames-only", type=Path)
    a = p.parse_args()
    if a.frames_only:
        rebuild_frames(a.archive, a.dataset, a.frames_only, a.output)
    else:
        build(a.archive, a.dataset, a.output)


if __name__ == "__main__":
    main()
