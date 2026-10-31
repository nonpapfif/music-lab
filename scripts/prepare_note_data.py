from __future__ import annotations

import hashlib
import json
import zipfile
import zlib
from typing import Any
from urllib.request import urlopen

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from scripts.continuous_research import timestamp, write_json
from scripts.fetch_public_samples import RangeReader
from scripts.research_model import ROOT, SR

DATA = ROOT / "data/note-v2"
KNOWN_ERRORS = ("04_BN3-154-E_comp", "04_Jazz1-200-B_comp", "02_Funk2-119-G_comp")
TRAIN_SHEETS = ("Funk1-114-Ab", "Jazz2-110-Bb", "Rock3-117-Bb")
DEV_SHEETS = ("BN2-131-B", "Jazz3-137-Eb", "SS1-68-E")


def selected_recordings() -> dict[str, str]:
    result = {
        f"{player:02d}_{sheet}_{mode}": "train"
        for player in range(4)
        for sheet in TRAIN_SHEETS
        for mode in ("comp", "solo")
    }
    result.update(
        {f"04_{sheet}_{mode}": "development" for sheet in DEV_SHEETS for mode in ("comp", "solo")}
    )
    if set(result).intersection(KNOWN_ERRORS):
        raise ValueError("Selected recordings include a published annotation error")
    return result


def read_annotations(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    contours = {}
    notes = []
    for annotation in raw["annotations"]:
        source = annotation["annotation_metadata"]["data_source"]
        if annotation["namespace"] == "pitch_contour":
            data = annotation["data"]
            rows = zip(data["time"], data["value"], strict=True)
            selected = [
                (t, 69 + 12 * np.log2(v["frequency"] / 440))
                for t, v in rows
                if v["voiced"] and v["frequency"] > 0
            ]
            contours[source] = np.asarray(selected, dtype=float).reshape(-1, 2)
        elif annotation["namespace"] == "note_midi":
            for row in annotation["data"]:
                start, end = float(row["time"]), float(row["time"] + row["duration"])
                if end <= start or not np.isfinite([start, end, row["value"]]).all():
                    raise ValueError("Invalid source note")
                notes.append(
                    {
                        "start_seconds": start,
                        "end_seconds": end,
                        "midi_pitch": float(row["value"]),
                        "source_string": source,
                        "kind": "performed",
                    }
                )
    checks = []
    for note in notes:
        values = contours[note["source_string"]]
        active = (values[:, 0] >= note["start_seconds"]) & (values[:, 0] < note["end_seconds"])
        selected_pitch = values[active, 1]
        if len(selected_pitch):
            checks.append(
                {
                    "pitch_difference_cents": float(
                        abs(np.median(selected_pitch) - note["midi_pitch"]) * 100
                    ),
                    "contour_range_cents": float(
                        np.ptp(np.percentile(selected_pitch, [10, 90])) * 100
                    ),
                }
            )
    return sorted(notes, key=lambda n: n["start_seconds"]), {
        "notes": len(notes),
        "contour_checked_notes": len(checks),
        "over_75_cent_disagreements": sum(c["pitch_difference_cents"] > 75 for c in checks),
        "over_50_cent_contour_ranges": sum(c["contour_range_cents"] > 50 for c in checks),
        "label_status": "source_annotations_algorithmically_checked_not_human_reviewed",
        "continuous_pitch": "Original per-string contours remain in the source JAMS file",
    }


def prepare() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for row in manifest["files"]:
            with (DATA / row["path"]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError(f"Prepared file hash mismatch: {row['path']}")
        print("Prepared source hashes verified", flush=True)
        return
    metadata_path = DATA / "zenodo-3371780.json"
    if not metadata_path.exists():
        with urlopen("https://zenodo.org/api/records/3371780", timeout=60) as response:
            metadata_path.write_bytes(response.read())
    metadata = json.loads(metadata_path.read_text())
    if metadata["metadata"]["license"]["id"] != "cc-by-4.0":
        raise ValueError("Review the source license before downloading")
    selection = selected_recordings()
    files = []
    transferred = 0
    for archive_name, suffix, folder in (
        ("annotation.zip", ".jams", "annotations"),
        ("audio_mono-pickup_mix.zip", "_mix.wav", "source-audio"),
    ):
        entry = next(f for f in metadata["files"] if f["key"] == archive_name)
        reader = RangeReader(entry["links"]["self"], entry["size"])
        with zipfile.ZipFile(reader) as archive:
            for recording in selection:
                member = recording + suffix
                path = DATA / folder / member
                path.parent.mkdir(exist_ok=True)
                if path.exists():
                    payload = path.read_bytes()
                    if zlib.crc32(payload) != archive.getinfo(member).CRC:
                        raise ValueError(f"Partial source CRC mismatch: {member}")
                else:
                    payload = archive.read(member)
                    path.write_bytes(payload)
                files.append(
                    {
                        "path": str(path.relative_to(DATA)),
                        "archive": archive_name,
                        "member": member,
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "bytes": len(payload),
                        "zip_member_crc_verified": True,
                    }
                )
                print(f"Prepared {member}", flush=True)
        transferred += reader.transferred
    records: list[dict[str, Any]] = []
    (DATA / "audio").mkdir(exist_ok=True)
    (DATA / "labels").mkdir(exist_ok=True)
    for recording, split in selection.items():
        source_path = DATA / "source-audio" / f"{recording}_mix.wav"
        audio, rate = sf.read(source_path, dtype="float32", always_2d=True)
        if audio.shape[1] != 1:
            raise ValueError("Expected the published mono pickup mix")
        audio = resample_poly(audio[:, 0], SR, rate).astype(np.float32)
        if not len(audio) or not np.isfinite(audio).all():
            raise ValueError("Invalid source waveform")
        duration = len(audio) / SR
        notes, quality = read_annotations(
            json.loads((DATA / "annotations" / f"{recording}.jams").read_text())
        )
        timing_adjustments = sum(
            n["start_seconds"] < 0 or n["end_seconds"] > duration for n in notes
        )
        bounded = [
            {
                **n,
                "start_seconds": max(0, n["start_seconds"]),
                "end_seconds": min(duration, n["end_seconds"]),
            }
            for n in notes
            if n["end_seconds"] > 0 and n["start_seconds"] < duration
        ]
        waveform = DATA / "audio" / f"{recording}.wav"
        label_path = DATA / "labels" / f"{recording}.json"
        sf.write(waveform, audio, SR, subtype="FLOAT")
        write_json(
            label_path,
            {"notes": bounded, "quality": quality, "boundary_clipped_events": timing_adjustments},
        )
        for path in (waveform, label_path):
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            files.append(
                {
                    "path": str(path.relative_to(DATA)),
                    "sha256": digest,
                    "bytes": path.stat().st_size,
                }
            )
        records.append(
            {
                "id": recording,
                "split": split,
                "duration_seconds": duration,
                "audio": str(waveform.relative_to(DATA)),
                "labels": str(label_path.relative_to(DATA)),
                "quality": quality,
            }
        )
    write_json(
        manifest_path,
        {
            "created_at": timestamp(),
            "source": "https://zenodo.org/records/3371780",
            "license": "CC-BY-4.0",
            "creators": metadata["metadata"]["creators"],
            "records": records,
            "files": files,
            "http_transferred_bytes_this_run": transferred,
            "known_error_exclusions": list(KNOWN_ERRORS),
            "known_error_sources": [
                "https://github.com/marl/GuitarSet/issues/5",
                "https://github.com/marl/GuitarSet/issues/4",
            ],
            "split_rule": (
                "Players 00-03 and training sheets train; player 04 and disjoint sheets develop. "
                "Player 05 is not downloaded."
            ),
            "shared_harmony_limit": "Different sheets can share standard harmonic progressions",
            "label_status": "source_annotations_not_human_reviewed",
            "full_archive_checksum_verified": False,
        },
    )
    print(
        json.dumps(
            {
                "recordings": len(records),
                "train": sum(r["split"] == "train" for r in records),
                "development": sum(r["split"] == "development" for r in records),
                "source_notes": sum(r["quality"]["notes"] for r in records),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    prepare()
