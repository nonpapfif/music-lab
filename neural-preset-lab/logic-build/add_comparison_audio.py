"""Embed a shared, sample-exact guitar DI comparison in each generated Logic project."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import plistlib
import shutil
import tempfile
import uuid

import numpy as np
import soundfile as sf

from build_projects import (
    ARRANGE, META, PROJECT_DATA, Chunk, after_name, b16, b32, long_name, one, pack_project,
    u16, u32, unpack_project,
)
from worker import DI_NAMES, DI_ROOT, hash_file

LAYOUT = (
    Path.home() / "Music" / "Logic" / "cory-wong-companion-pass-qc"
    / "companion-pass.logicx" / PROJECT_DATA
)
WAV_NAME = "Miyavi Tele DI - P1 to P5.wav"
WAV_PATH = Path("Media") / "Audio Files" / WAV_NAME
REGION_NAME = "Miyavi Tele DI - P1 to P5"
SAMPLE_RATE = 48_000
BPM = 90
SECTION_FRAMES = 1_024_000
POSITION_COUNT = 5
TOTAL_FRAMES = SECTION_FRAMES * POSITION_COUNT


def load_di() -> tuple[np.ndarray, list[dict]]:
    excerpts, evidence = [], []
    for position, filename in DI_NAMES.items():
        path = DI_ROOT / filename
        audio, rate = sf.read(path, dtype="int32")
        if rate != SAMPLE_RATE or audio.ndim != 1 or len(audio) < SECTION_FRAMES:
            raise ValueError(f"Expected a mono 48 kHz eight-bar source: {path}")
        if np.any(audio[SECTION_FRAMES:]) or np.any(audio & 0xFF):
            raise ValueError(f"Trimming or PCM-24 would change the source signal: {path}")
        evidence.append(
            {
                "pickup_position": position, "start_bar": 1 + 8 * len(excerpts),
                "source_filename": filename, "source_sha256": hash_file(path),
                "source_frames": len(audio), "retained_frames": SECTION_FRAMES,
                "zero_frames_removed": len(audio) - SECTION_FRAMES,
            }
        )
        excerpts.append(audio[:SECTION_FRAMES])
    if len(excerpts) != POSITION_COUNT:
        raise ValueError("Expected five pickup positions")
    return np.concatenate(excerpts), evidence


def audio_filename(data: bytearray) -> tuple[str, int]:
    end = 10 + 2 * u16(data, 8)
    return data[10:end].decode("utf-16-le"), end


def native_media_layout() -> tuple[Chunk, Chunk, bytes]:
    _, chunks = unpack_project(LAYOUT.read_bytes())
    files = [
        chunk for chunk in chunks if chunk.kind == "AuFl"
        and audio_filename(chunk.payload)[0] == "Plugin Reference - P1 to P5.wav"
    ]
    if len(files) != 1:
        raise ValueError("Could not identify the native Logic audio bin fixture")
    audio_file = files[0]
    media_id = audio_file.group[1]
    region = one(chunks, "AuRg", (11, media_id))
    arrange = one(chunks, "EvSq", ARRANGE).payload
    pattern = [
        bytes(arrange[offset : offset + 80])
        for offset in range(0, len(arrange) - 79, 16)
        if arrange[offset] == 0x24 and arrange[offset + 55] == 0x8A
        and u32(arrange, offset + 44) == media_id
        and u32(arrange, offset + 40) == region.channel
    ]
    if len(pattern) != 1:
        raise ValueError("Expected one native Logic audio region placement")
    return audio_file, region, pattern[0]


def make_media_chunks(file_seed: Chunk, region_seed: Chunk, size: int) -> tuple[Chunk, Chunk]:
    audio_file = file_seed.clone()
    audio_file.header[10:14] = b32(0)
    unused_name, end = audio_filename(audio_file.payload)
    tail = audio_file.payload[end:]
    if tail[:4] != b"LFUA" or tail[138:150] != b"Audio Files\0":
        raise ValueError("Native audio fixture is not project-relative")
    if (u32(tail, 468), u32(tail, 476), u16(tail, 480), u16(tail, 482)) != (
        TOTAL_FRAMES, SAMPLE_RATE, 1, 24
    ):
        raise ValueError("Native fixture differs in timing or PCM format")
    name = WAV_NAME.encode("utf-16-le")
    tail[406:410] = b32(size)
    tail[512:516] = b32(0)
    tail[518:522] = b32(0xFFFFFFFF)
    audio_file.payload[8:] = b16(len(name) // 2) + name + tail
    region = region_seed.clone()
    region.header[10:18] = b32(0) + b32(0)
    data = region.payload
    if u32(data, 6) != 0 or u32(data, 22) != TOTAL_FRAMES:
        raise ValueError("Native audio region is not the complete source")
    data[74 : after_name(data, 74)] = long_name(REGION_NAME)
    data[-47:-31] = uuid.uuid5(uuid.NAMESPACE_URL, WAV_NAME).bytes
    return audio_file, region


def register_media(song: bytearray) -> None:
    last = b32(10) + b32(0)
    next_record = b32(12) + b32(0)
    header = b32(11) + b32(0)
    guid = uuid.uuid5(uuid.NAMESPACE_URL, f"logic-media/{WAV_NAME}")
    # Logic writes two object registries with distinct UUID encodings.
    first = song.index(last, 4500)
    second = song.index(last, first + 24)
    if song[first + 24 : first + 32] != next_record:
        raise ValueError("Unexpected modern audio registry in native project")
    if song[second + 16 : second + 24] != next_record:
        raise ValueError("Unexpected legacy audio registry in native project")
    legacy_guid = b32(guid.time_low) + b16(guid.time_mid) + b16(guid.time_hi_version & 0x0FFF)
    song[second + 16 : second + 16] = header + legacy_guid
    song[first + 24 : first + 24] = header + guid.bytes


def attach_audio(
    chunks: list[Chunk], media: tuple[Chunk, Chunk], native_event: bytes, count: int
) -> None:
    song = one(chunks, "Song", (0xFFFFFFFF, 0xFFFFFFFF)).payload
    for offset in (110, 114):
        if u32(song, offset) != 1_200_000:
            raise ValueError("Unexpected cached tempo in native project")
        song[offset : offset + 4] = b32(BPM * 10_000)
    register_media(song)
    tempo = one(chunks, "EvSq", (3, 0)).payload
    if tempo[0] != 0x60 or u32(tempo, 16) != 1_200_000:
        raise ValueError("Unexpected tempo event in native project")
    tempo[16:20] = b32(BPM * 10_000)
    arrange = one(chunks, "EvSq", ARRANGE).payload
    if len(arrange) != 16 or arrange[0] != 0xF1:
        raise ValueError("Expected the preset project to have an empty arrangement")
    tracks = sorted(
        (c for c in chunks if c.kind == "Trak" and c.group == ARRANGE and c.payload[:1] == b"\x01"),
        key=lambda c: c.row,
    )
    if len(tracks) != count:
        raise ValueError("Expected the manifest to match the number of preset tracks")
    placements = bytearray()
    for track in tracks:
        event = bytearray(native_event)
        event[4:8] = b32(0)
        event[16:20] = track.payload[8:12]
        event[20:22] = b16(track.row + 1)
        event[40:48] = b32(0) + b32(0)
        placements.extend(event)
    arrange[:0] = placements
    insert_at = chunks.index(one(chunks, "Styl", (12, 0)))
    chunks[insert_at:insert_at] = media


def verify(
    project: Path, count: int, signal: np.ndarray, original_units: list[bytes]
) -> None:
    _, chunks = unpack_project((project / PROJECT_DATA).read_bytes())
    audio, rate = sf.read(project / WAV_PATH, dtype="int32")
    if rate != SAMPLE_RATE or not np.array_equal(signal, audio):
        raise ValueError("Embedded PCM differs from the source comparison")
    if [c.pack() for c in chunks if c.kind == "AuCU"] != original_units:
        raise ValueError("An Audio Unit state changed during audio embedding")
    file, end = audio_filename(one(chunks, "AuFl", (11, 0)).payload)
    if file != WAV_NAME or u32(one(chunks, "AuFl", (11, 0)).payload, end + 468) != TOTAL_FRAMES:
        raise ValueError("Embedded Audio File reference is incorrect")
    audio_region = one(chunks, "AuRg", (11, 0)).payload
    if u32(audio_region, 6) != 0 or u32(audio_region, 22) != TOTAL_FRAMES:
        raise ValueError("Embedded audio region does not cover bars 1–40")
    arrange = one(chunks, "EvSq", ARRANGE).payload
    if len(arrange) != count * 80 + 16 or arrange[count * 80] != 0xF1:
        raise ValueError("Audio region placement count does not match track count")
    tracks = {
        c.row: u32(c.payload, 8)
        for c in chunks if c.kind == "Trak" and c.group == ARRANGE and c.payload[:1] == b"\x01"
    }
    for row in range(count):
        event = arrange[row * 80 : (row + 1) * 80]
        if (
            event[0] != 0x24 or u32(event, 4) != 0 or u32(event, 16) != tracks[row]
            or u16(event, 20) != row + 1 or u32(event, 40) != 0 or u32(event, 44) != 0
        ):
            raise ValueError(f"Invalid audio region placement at track {row + 1}")
    if u32(one(chunks, "EvSq", (3, 0)).payload, 16) != BPM * 10_000:
        raise ValueError("Arrangement tempo does not align with the DI")


def make_project(
    source: Path, output: Path, signal: np.ndarray, source_evidence: list[dict],
    native_layout: tuple[Chunk, Chunk, bytes],
) -> None:
    manifest = json.loads(source.with_suffix(".json").read_bytes())
    count = len(manifest)
    with tempfile.TemporaryDirectory(prefix=".logic-audio-", dir=output.parent) as staging:
        staged = Path(staging) / output.name
        shutil.copytree(source, staged)
        wave = staged / WAV_PATH
        wave.parent.mkdir(parents=True, exist_ok=True)
        sf.write(wave, signal, SAMPLE_RATE, subtype="PCM_24")
        h, chunks = unpack_project((staged / PROJECT_DATA).read_bytes())
        audio_file, region, event = native_layout
        units = [c.pack() for c in chunks if c.kind == "AuCU"]
        attach_audio(chunks, make_media_chunks(audio_file, region, wave.stat().st_size), event, count)
        (staged / PROJECT_DATA).write_bytes(pack_project(h, chunks))
        meta = staged / META
        metadata = plistlib.loads(meta.read_bytes())
        metadata["AudioFiles"] = [str(Path("Audio Files") / WAV_NAME)]
        metadata["BeatsPerMinute"] = BPM
        meta.write_bytes(plistlib.dumps(metadata, fmt=plistlib.FMT_BINARY))
        verify(staged, count, signal, units)
        report = {
            "project": output.name,
            "audio_file": str(WAV_PATH),
            "audio_sha256": hash_file(wave),
            "bpm": BPM,
            "sample_rate": SAMPLE_RATE,
            "audio_frames": len(signal),
            "initially_enabled_tracks": 1,
            "audio_region_placements": count,
            "positions": source_evidence,
            "tracks": manifest,
        }
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
        output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Validated {count} AU tracks with embedded audio in {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset_projects", type=Path)
    parser.add_argument("comparison_projects", type=Path)
    parser.add_argument("--plugin")
    args = parser.parse_args()
    args.comparison_projects.mkdir(parents=True, exist_ok=True)
    signal, sources = load_di()
    layout = native_media_layout()
    for project in sorted(args.preset_projects.glob("*.logicx")):
        if args.plugin and not project.name.startswith(f"{args.plugin} -"):
            continue
        make_project(project, args.comparison_projects / project.name, signal, sources, layout)


if __name__ == "__main__":
    main()
