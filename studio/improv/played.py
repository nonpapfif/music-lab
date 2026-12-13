import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from acoustic.features import RATE
from acoustic.note_model import MODEL, BasicPitch


def stem(manifest: Path, key: str) -> np.ndarray:
    entry = json.loads(manifest.read_text())["stems"][key]
    x, sr = sf.read(manifest.parent / entry["path"], dtype="float32")
    return signal.resample_poly(x.mean(1) if x.ndim > 1 else x, RATE, sr).astype(np.float32)


def transcribe(manifest: Path, out: Path, model: Path = MODEL) -> None:
    stems = json.loads(manifest.read_text())["stems"]
    bp, found = BasicPitch(model), {}
    for k in ("piano", "guitar"):
        if k not in stems:
            continue
        found[k] = [
            [n.pitch, round(n.start, 3), round(n.end, 3), round(n.score, 3)]
            for n in bp.predict(stem(manifest, k), family="guitar" if k == "guitar" else None)
        ]
    out.write_text(json.dumps(found))


def line(rows: list) -> list[list[float]]:
    kept: list = []
    for row in sorted((r for r in rows if r[3] > 0.35 and 48 <= r[0] <= 84), key=lambda r: r[1]):
        if row[2] - row[1] <= 0.06:
            continue
        if kept and row[1] < kept[-1][2] - 0.03:
            if row[3] * (row[2] - row[1]) > kept[-1][3] * (kept[-1][2] - kept[-1][1]):
                kept[-1] = row
            continue
        kept.append(row)
    return [[p, round(a, 3), round(b, 3)] for p, a, b, _ in kept]


def melody(manifest: Path, out: Path, model: Path = MODEL) -> None:
    found = BasicPitch(model).predict(stem(manifest, "vocals"), family=None)
    out.write_text(json.dumps(line([[n.pitch, n.start, n.end, n.score] for n in found])))


def voicing(notes: dict, start: float, end: float) -> list[int]:
    weight: dict[int, float] = defaultdict(float)
    for rows in notes.values():
        for pitch, a, b, score in rows:
            if 36 <= pitch <= 84 and (over := min(b, end) - max(a, start)) > 0:
                weight[pitch] += over * score
    top = max(weight.values(), default=0)
    keep = sorted((p for p in weight if weight[p] >= 0.3 * top), key=lambda p: -weight[p])
    keep = sorted(keep[:6])
    for i in (1, 2):
        if len(keep) - i >= 3 and keep[-i] - keep[-i - 1] > 12:
            del keep[-i:]
            break
    return keep
