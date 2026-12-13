"""Build the file interface shared by recording-timeline and its consumers."""

import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from acoustic.clock_features import RATE, _db
from acoustic.recording_manifest import timeline_hash
from acoustic.rhythm import recording_grid, source_timeline
from acoustic.section_features import key_section_ranges

from .audio import decode_reference, download_youtube, file_hash, inspect_audio, render_reference
from .live_clock import live_grid
from .sections import estimate_sections


def _adopt(
    audio_file: Path, metadata: dict[str, Any], target: Path
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    expected = metadata["sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or file_hash(audio_file) != expected:
        raise ValueError("Prepared audio does not match the saved SHA-256")
    shutil.copyfile(audio_file, target)
    if file_hash(target) != expected:
        raise ValueError("Prepared audio changed during import")
    audio = inspect_audio(target)
    if (audio["format"], audio["sample_rate"], audio["channels"]) != ("FLAC", 44100, 2):
        raise ValueError("Imported prepared audio must be stereo 44.1 kHz FLAC")
    original = metadata.get("original_sha256")
    if original is not None and not re.fullmatch(r"[0-9a-f]{64}", original):
        raise ValueError("Invalid original source SHA-256")
    offset = float(metadata.get("start_seconds", metadata.get("source_start_seconds", 0)))
    if not math.isfinite(offset) or offset < 0:
        raise ValueError("Invalid imported trim offset")
    gain = float(metadata["gain_db"])
    if not math.isfinite(gain):
        raise ValueError("Invalid imported gain")
    trim_end = offset + audio["duration_seconds"]
    declared_end = metadata.get("end_seconds", metadata.get("source_end_seconds"))
    if declared_end is not None:
        declared_end = float(declared_end)
        if not math.isfinite(declared_end) or abs(declared_end - trim_end) > 0.1 + 1 / 44100:
            raise ValueError("Saved trim end does not match the prepared audio")
    source = {
        "kind": "prepared",
        "version": metadata.get("version"),
        "url": metadata.get("url") or metadata.get("source_url"),
        "source_id": metadata.get("source_id"),
        "identity_basis": "original-sha256" if original else "prepared-sha256",
        "trim_offset_seconds": offset,
        "original_duration_seconds": None,
        "trim_end_seconds": trim_end,
        "boundary_verified": metadata.get("boundary_verified") is True,
        "gain_db": gain,
    }
    for key in ("boundary_basis", "in_song_mv_sound_effects_removed"):
        if key in metadata:
            source[key] = metadata[key]
    if declared_end is not None:
        source["requested_trim_end_seconds"] = declared_end
    return original or expected, source, audio


def _timing(
    target: Path,
    *,
    duration: float,
    bpm: float | None,
    meter: int,
    first_downbeat: float | None,
    steps: int,
    section_evidence: Path | None,
    sha256: str,
    meter_map: dict[str, Any] | None = None,
    live_clock: str | None,
) -> dict[str, Any]:
    if bpm is not None and not 4 <= bpm <= 300:
        raise ValueError("bpm must be in 4..300")
    if type(meter) is not int or not 1 <= meter <= 16:
        raise ValueError("meter must be in 1..16")
    if type(steps) is not int or steps not in (1, 2, 4):
        raise ValueError("steps per beat must be 1, 2, or 4")
    if first_downbeat is not None and not 0 <= first_downbeat < duration:
        raise ValueError("first_downbeat must be a finite prepared timestamp before the end")
    samples = decode_reference(target)
    if live_clock not in (None, "auto", "onset", "beat-this"):
        raise ValueError("Unsupported live grid method")
    if (
        live_clock is not None
        and bpm is None
        and first_downbeat is None
        and meter_map is not None
        and "beat_times" not in meter_map
    ):
        raise ValueError("A live grid needs a meter map with beat_times, or no meter map")
    if live_clock is not None and bpm is None and first_downbeat is None and meter_map is None:
        tempo, beats, candidates, tempo_source, downbeat = live_grid(
            samples, target, meter, live_clock
        )
        bars = source_timeline(samples, beats, tempo, meter, downbeat, steps)
    else:
        tempo, candidates, tempo_source, downbeat, bars = recording_grid(
            samples, bpm, meter, first_downbeat, steps, meter_map
        )
    bars[-1]["end"] = duration
    bars[-1]["cell_starts"] = [t for t in bars[-1]["cell_starts"] if t < duration]
    energies = [_db(samples[round(b["start"] * RATE) : round(b["end"] * RATE)]) for b in bars]
    phrases = []
    evidence_hash = None
    if section_evidence is not None:
        payload = section_evidence.read_bytes()
        data = json.loads(payload)
        evidence_hash = hashlib.sha256(payload).hexdigest()
        clock = data["timeline"]
        if (
            data["mix_sha256"] != sha256
            or len(clock) != len(bars)
            or any(
                a["bar"] != b["bar"]
                or a["kind"] != b["kind"]
                or a.get("beats_per_bar", meter) != b.get("beats_per_bar", meter)
                or a.get("swing", 0.5) != b.get("swing", 0.5)
                or a.get("beat_clock") != b.get("beat_clock")
                or abs(a["start"] - b["start"]) > 1 / RATE
                or abs(a["end"] - b["end"]) > 1 / RATE
                or len(a["cell_starts"]) != len(b["cell_starts"])
                or any(abs(s - t) > 1 / RATE for s, t in zip(a["cell_starts"], b["cell_starts"]))
                for a, b in zip(clock, bars)
            )
        ):
            raise ValueError("Section evidence belongs to different audio or a different clock")
        phrases = data["phrases"]
    sections, basis = estimate_sections(bars, energies, phrases, samples)
    return {
        "coordinate_system": "prepared-audio-seconds",
        "tempo": tempo,
        "tempo_candidates": candidates,
        "tempo_source": tempo_source,
        "beats_per_bar": meter,
        "steps_per_beat": steps,
        "first_downbeat": downbeat,
        **({"meter_map": meter_map} if meter_map else {}),
        "bars": bars,
        "sections": sections,
        **({"key_sections": key_section_ranges(bars, energies, phrases)} if basis else {}),
        "section_basis": basis or ("bar-activity-and-phrases" if phrases else "bar-activity"),
        "section_evidence_sha256": evidence_hash,
    }


def prepare(
    output: Path,
    *,
    title: str,
    original: Path | None = None,
    url: str | None = None,
    prepared_source: Path | None = None,
    source_url: str | None = None,
    version: str | None = None,
    start: float | None = None,
    end: float | None = None,
    bpm: float | None = None,
    meter: int = 4,
    first_downbeat: float | None = None,
    steps: int = 2,
    section_evidence: Path | None = None,
    legacy_measurements: bool = False,
    meter_map: dict[str, Any] | None = None,
    live_clock: str | None = None,
) -> dict[str, Any]:
    """Create an immutable reference bundle at a new directory."""
    if (original is None) == (url is None):
        raise ValueError("Supply exactly one local input or YouTube URL")
    if source_url is not None and original is None:
        raise ValueError("A provenance URL requires a local input")
    if prepared_source is not None and (original is None or start is not None or end is not None):
        raise ValueError("Prepared-source import requires a local input without a new trim")
    if not title.strip():
        raise ValueError("Recording title is required")
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".recording-", dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        target = bundle / "audio.flac"
        input_file = original
        if url is not None:
            input_file = download_youtube(url, bundle)
        assert input_file is not None
        if prepared_source is not None:
            metadata = json.loads(prepared_source.read_text())
            identity, source, audio = _adopt(input_file, metadata, target)
        else:
            identity, duration, offset, audio = render_reference(input_file, target, start, end)
            source = {
                "kind": "youtube" if url else "local",
                "url": url,
                "identity_basis": "original-sha256",
                "trim_offset_seconds": offset,
                "original_duration_seconds": duration,
                "trim_end_seconds": offset + audio["duration_seconds"],
                "boundary_verified": start is not None and end is not None,
                "gain_db": -4,
            }
            if start is not None:
                source["requested_trim_start_seconds"] = start
            if end is not None:
                source["requested_trim_end_seconds"] = end
            if url:
                source["original_path"] = input_file.name
        source["version"] = version if version is not None else source.get("version")
        if source_url is not None:
            source["url"] = source_url
        for field in ("version", "url", "source_id", "boundary_basis"):
            if source.get(field) is not None and not isinstance(source[field], str):
                raise ValueError(f"source.{field} must be text or null")
        digest = file_hash(target)
        timeline = _timing(
            target,
            duration=audio["duration_seconds"],
            bpm=bpm,
            meter=meter,
            first_downbeat=first_downbeat,
            steps=steps,
            section_evidence=section_evidence,
            sha256=digest,
            meter_map=meter_map,
            live_clock=live_clock,
        )
        if legacy_measurements:
            from .measurements import features

            features(target, bundle / "measurements.json")
        manifest = {
            "schema_version": 1,
            "recording_id": identity,
            "title": title,
            "source": source,
            "audio": audio | {"path": target.name, "sha256": digest},
            "timeline": timeline,
            "timeline_revision": timeline_hash(timeline),
        }
        (bundle / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        bundle.rename(output)
    return manifest
