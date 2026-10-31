from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample_poly

from scripts.fetch_public_samples import RangeReader
from scripts.midi_to_notes import read_midi

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/continuous-v1"
SR = 22050
OPEN_PITCHES = {6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64}


def fetch_additional() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA / "downloads.json"
    if manifest_path.exists():
        return
    metadata = json.loads((ROOT / "data/public/pilot-2026-10-31/zenodo-14963133.json").read_text())
    choices = {
        "P2_singlenotes.zip": [
            "P2_singlenotes/audio/directinput/directinput_allsinglenotes.wav",
            "P2_singlenotes/midi/midi_allsinglenotes.mid",
        ],
        "P3_music.zip": [
            f"P3_music/{folder}/{prefix}_{number}.{extension}"
            for number in ("01", "02")
            for folder, prefix, extension in (
                ("audio/directinput", "directinput", "wav"),
                ("audio/micamp", "micamp", "wav"),
                ("midi", "midi", "mid"),
            )
        ],
    }
    downloaded = []
    for archive_name, members in choices.items():
        entry = next(f for f in metadata["files"] if f["key"] == archive_name)
        reader = RangeReader(entry["links"]["self"], entry["size"])
        with zipfile.ZipFile(reader) as archive:
            for member in members:
                payload = archive.read(member)
                path = DATA / member
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                downloaded.append(
                    {
                        "path": str(path.relative_to(ROOT)),
                        "archive": archive_name,
                        "member": member,
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "bytes": len(payload),
                        "zip_crc_verified": True,
                    }
                )
                print(f"Fetched {member}", flush=True)
    manifest_path.write_text(
        json.dumps(
            {
                "source": "https://zenodo.org/records/14963133",
                "license": "CC-BY-4.0",
                "files": downloaded,
                "labels_human_reviewed": False,
            },
            indent=2,
        )
        + "\n"
    )


def make_bank(audio_path: Path, midi_path: Path, output: Path) -> dict[str, Any]:
    notes = read_midi(midi_path)
    audio, rate = sf.read(audio_path, dtype="float32", always_2d=True)
    audio = audio[:, 0]
    if rate != 48000:
        raise ValueError("The source bank expects the published 48 kHz recordings")
    audio = resample_poly(audio, 147, 320).astype(np.float32)
    assets = {}
    excluded = []
    for index in range(138):
        string = 6 - index // 23
        fret = index % 23
        pitch = OPEN_PITCHES[string] + fret
        matching = [
            n
            for n in notes
            if n["midi_pitch"] == pitch and abs(n["start_seconds"] - index * 4) < 0.3
        ]
        if not matching:
            excluded.append({"string": string, "fret": fret, "reason": "no_matching_midi"})
            continue
        note = min(matching, key=lambda n: abs(n["start_seconds"] - index * 4))
        begin = max(0, round((note["start_seconds"] - 0.1) * SR))
        window = audio[begin : begin + 2 * SR]
        envelope = np.sqrt(np.maximum(uniform_filter1d(window * window, 44), 0))
        attack = np.flatnonzero(envelope > max(float(envelope.max()) * 0.08, 1e-5))
        if not len(attack):
            excluded.append({"string": string, "fret": fret, "reason": "silent_asset"})
            continue
        onset = max(0, int(attack[0]) - 44)
        asset = window[onset : onset + SR].copy()
        asset /= max(float(np.max(np.abs(asset))), 1e-6)
        asset[:66] *= np.linspace(0, 1, 66, dtype=np.float32)
        assets[f"{string}_{fret}"] = asset
    if len(assets) < 120:
        raise ValueError(f"Too few usable source notes: {len(assets)}")
    np.savez_compressed(output, **assets)
    with audio_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "audio": str(audio_path.relative_to(ROOT)),
        "source_sha256": digest,
        "assets": len(assets),
        "excluded": excluded,
        "labels_human_reviewed": False,
        "label_basis": "Four-second source slots inferred and checked against source MIDI",
    }


def prepare() -> None:
    fetch_additional()
    report_path = DATA / "banks.json"
    if report_path.exists():
        return
    p1 = ROOT / "data/public/pilot-2026-10-31/14963133/P1_singlenotes"
    p2 = DATA / "P2_singlenotes"
    report: dict[str, Any] = {}
    for name, source in (("train_p1", p1), ("validation_p2", p2)):
        report[name] = make_bank(
            source / "audio/directinput/directinput_allsinglenotes.wav",
            source / "midi/midi_allsinglenotes.mid",
            DATA / f"{name}.npz",
        )
    report["split_rule"] = "P1 trains; P2 validates; P3 01 is external development; P3 02 reserved"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    prepare()
