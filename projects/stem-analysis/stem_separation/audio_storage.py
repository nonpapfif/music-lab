from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def verify_flac(raw: Path, flac: Path, gain: float = 1.0) -> dict[str, Any]:
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Invalid conversion gain")
    if raw.is_symlink() or flac.is_symlink():
        raise ValueError("Audio verification requires regular files")
    before = [path.stat() for path in (raw, flac)]
    maximum_error = 0.0
    frames_read = 0
    with sf.SoundFile(raw) as source, sf.SoundFile(flac) as target:
        dimensions = (source.samplerate, source.channels, source.frames)
        if dimensions != (target.samplerate, target.channels, target.frames):
            raise ValueError(f"FLAC dimensions differ from WAV: {flac}")
        if source.frames <= 0 or target.format != "FLAC":
            raise ValueError(f"Invalid FLAC audio: {flac}")
        bits = {"PCM_16": 16, "PCM_24": 24}.get(target.subtype)
        if bits is None:
            raise ValueError(f"Unsupported FLAC subtype: {target.subtype}")
        tolerance = float(2.0 ** (1 - bits) + 2 * np.finfo(np.float32).eps)
        while True:
            original = source.read(441000, dtype="float64", always_2d=True)
            converted = target.read(441000, dtype="float64", always_2d=True)
            if original.shape != converted.shape:
                raise ValueError(f"Incomplete FLAC decode: {flac}")
            if not original.size:
                break
            if not np.isfinite(original).all() or not np.isfinite(converted).all():
                raise ValueError(f"Non-finite audio samples: {flac}")
            error = float(np.max(np.abs(original * gain - converted)))
            maximum_error = max(maximum_error, error)
            if error > tolerance:
                raise ValueError(
                    f"FLAC samples differ from WAV: {flac} "
                    f"(error={error:.9g}, tolerance={tolerance:.9g}, gain={gain:.12g})"
                )
            frames_read += len(original)
        if frames_read != source.frames:
            raise ValueError(f"Incomplete audio decode: {flac}")
    hashes = []
    for path in (raw, flac):
        with path.open("rb") as handle:
            hashes.append(hashlib.file_digest(handle, "sha256").hexdigest())
    after = [path.stat() for path in (raw, flac)]
    for previous, current in zip(before, after, strict=True):
        if (previous.st_dev, previous.st_ino, previous.st_size, previous.st_mtime_ns) != (
            current.st_dev,
            current.st_ino,
            current.st_size,
            current.st_mtime_ns,
        ):
            raise ValueError("Audio changed during FLAC verification")
    return {
        "status": "passed",
        "verified_at": datetime.now(UTC).isoformat(),
        "raw": str(raw),
        "flac": str(flac),
        "raw_sha256": hashes[0],
        "flac_sha256": hashes[1],
        "sample_rate": dimensions[0],
        "channels": dimensions[1],
        "frames": frames_read,
        "gain": gain,
        "maximum_sample_error": maximum_error,
        "sample_error_tolerance": tolerance,
    }
