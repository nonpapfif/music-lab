"""Run the migrated note extractors on a verified v1 stem bundle."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from acoustic.arrangement_source import build_source
from acoustic.meter_map import bar_meter, bar_swing
from acoustic.note_model import SHA256, BasicPitch
from acoustic.source_midi import SourceMidiWriter
from acoustic.transcription import GridTranscriber
from acoustic.transcription_instruments import source_family, sw_guitar_stems
from acoustic.transcription_media import AudioStageError, _digest, decode
from audio_transcription import (
    Record,
    artifact_path,
    audio_clock,
    digest,
    inspect_stems,
    record,
    verify_recording,
)


def number(value: Any, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return float(value)


def grid(timeline: dict[str, Any], duration: float) -> tuple[list[dict[str, Any]], int, int]:
    bars = timeline.get("bars")
    meter = timeline.get("beats_per_bar")
    steps = timeline.get("steps_per_beat")
    if not isinstance(bars, list) or not bars:
        raise ValueError("DSP requires a recording timeline with bars")
    if type(meter) is not int or not 1 <= meter <= 16:
        raise ValueError("Invalid timeline beats_per_bar")
    if type(steps) is not int or steps not in (1, 2, 4):
        raise ValueError("Invalid timeline steps_per_beat")
    previous = 0.0
    for index, bar in enumerate(bars, 1):
        bar = record(bar, f"Timeline bar {index}")
        start = number(bar.get("start"), "Bar start")
        end = number(bar.get("end"), "Bar end")
        if (
            type(bar.get("bar")) is not int
            or bar["bar"] != index
            or abs(start - previous) > 1e-7
            or not 0 <= start < end <= duration + 1e-7
        ):
            raise ValueError(f"Timeline bar {index} does not follow the prepared audio clock")
        local_meter = bar_meter(bar, meter)
        bar_swing(bar, steps)
        for field, limit in (("beats", local_meter), ("cell_starts", local_meter * steps)):
            values = bar.get(field)
            if not isinstance(values, list) or not 0 < len(values) <= limit:
                raise ValueError(f"Invalid timeline bar {index} {field}")
            times = [number(value, field) for value in values]
            if start != times[0] or any(a >= b for a, b in zip(times, [*times[1:], end])):
                raise ValueError(f"Invalid timeline bar {index} {field}")
        previous = end
    if abs(previous - duration) > 1e-7:
        raise ValueError("DSP timeline must cover the prepared audio")
    return bars, meter, steps


def write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def transcribe_stems(
    manifest: Path,
    recording_path: Path | None,
    layer_ids: list[str],
    output: Path,
    method: str,
    checkpoint: Path | None,
    *,
    synth_pitch_ranker: bool = False,
    synth_pitch_combined: bool = False,
) -> Path:
    if not layer_ids:
        raise ValueError("Select at least one stem")
    if synth_pitch_ranker and synth_pitch_combined:
        raise ValueError("Choose one synth pitch decoder")
    if synth_pitch_combined and (
        method != "basic-pitch" or not any(source_family(name) == "synth" for name in layer_ids)
    ):
        raise ValueError(
            "Combined synth pitch decoder requires Basic Pitch and a recognized synth stem"
        )
    if synth_pitch_ranker and (
        method != "basic-pitch" or not any(source_family(name) == "synth" for name in layer_ids)
    ):
        raise ValueError("Synth pitch ranker requires Basic Pitch and a recognized synth stem")
    if method == "dsp" and (recording_path is None or checkpoint is not None):
        raise ValueError("DSP requires --recording and uses no checkpoint")
    if method == "basic-pitch" and checkpoint is None:
        raise ValueError("Basic Pitch requires --checkpoint")
    if len(layer_ids) != len(set(layer_ids)):
        raise ValueError("Select each stem only once")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output directory already exists: {output}")
    bundle = inspect_stems(manifest)
    clock = audio_clock(bundle, "Stem manifest")
    sample_rate, _, frames = clock
    duration = frames / sample_rate
    if unknown := sorted(set(layer_ids) - bundle["stems"].keys()):
        raise ValueError(f"Unknown stem IDs: {', '.join(unknown)}")
    if checkpoint is not None and any(source_family(name) == "drums" for name in layer_ids):
        raise ValueError("Select DSP with a recording timeline for drums or percussion")

    timeline: Record = {}
    recording: Record | None = None
    if recording_path is not None:
        recording = verify_recording(
            recording_path,
            digest(bundle["recording_id"], "recording_id"),
            digest(bundle["timeline_revision"], "timeline_revision"),
            digest(bundle["source_audio_sha256"], "source_audio_sha256"),
            clock,
        )
        timeline = recording["timeline"]
        if timeline.get("coordinate_system") != "prepared-audio-seconds":
            raise ValueError("Recording timeline must use prepared-audio-seconds")
    tempo = number(
        timeline.get("tempo", 120) if checkpoint else timeline.get("tempo"),
        "MIDI tempo",
    )
    if not 4 <= tempo <= 300:
        raise ValueError("MIDI tempo must be in 4..300")

    model = None
    if checkpoint is not None:
        if synth_pitch_ranker:
            model = BasicPitch(checkpoint, stage_error=AudioStageError, synth_pitch_ranker=True)
        elif synth_pitch_combined:
            model = BasicPitch(checkpoint, stage_error=AudioStageError, synth_pitch_combined=True)
        else:
            model = BasicPitch(checkpoint, stage_error=AudioStageError)
    bars, meter, steps = grid(timeline, duration) if model is None else ([], 0, 0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        work = Path(temporary)
        layers = write_candidates(
            work,
            bundle,
            layer_ids,
            duration,
            tempo,
            method,
            model,
            (bars, meter, steps),
        )
        source_artifact = {}
        if model is None and recording is not None and recording_path is not None:
            reference = artifact_path(
                recording_path.resolve().parent,
                recording["audio"]["path"],
                ".flac",
                "Recording audio",
            )
            source_path = work / "source.json"
            write_json(source_path, build_source(work, recording, reference, bundle, layers))
            source_artifact["arrangement_source"] = {
                "path": source_path.name,
                "sha256": _digest(source_path),
            }
        write_json(
            work / "manifest.json",
            {
                "schema_version": 1,
                "status": "machine_candidates",
                "listening_verified": False,
                "coordinate_system": "prepared-audio-seconds",
                "source_stem_manifest": str(manifest.resolve()),
                **{
                    key: bundle[key]
                    for key in (
                        "recording_id",
                        "timeline_revision",
                        "source_audio_sha256",
                        "sample_rate",
                        "channels",
                        "frames",
                        "layer_map",
                    )
                },
                "separation_model": bundle["model"],
                "transcription": {
                    "method": method,
                    "checkpoint_sha256": SHA256 if model else None,
                    **({"synth_pitch_ranker": True} if synth_pitch_ranker else {}),
                    **({"synth_pitch_combined": True} if synth_pitch_combined else {}),
                },
                "midi_tempo_bpm": tempo,
                "midi_tempo_basis": (
                    "recording_timeline" if "tempo" in timeline else "fixed_time_encoding"
                ),
                "layers": layers,
                **source_artifact,
            },
        )
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output directory already exists: {output}")
        work.rename(output)
    return output / "manifest.json"


def write_candidates(
    output: Path,
    bundle: Record,
    layer_ids: list[str],
    duration: float,
    tempo: float,
    method: str,
    model: BasicPitch | None,
    timing: tuple[list[Record], int, int],
) -> list[Record]:
    bars, meter, steps = timing
    layers = []
    writer = SourceMidiWriter(family_for=source_family)
    transcriber = GridTranscriber(family_for=source_family)
    mixed_guitars = sw_guitar_stems(bundle)
    for layer_id in layer_ids:
        audio_path = Path(bundle["stem_paths"][layer_id])
        samples = decode(audio_path)
        if model is None:
            evidence = transcriber.transcribe(layer_id, "aligned_stem", samples, bars, meter, steps)
            spans = writer.quantized_spans(evidence["events"])
            kind = "quantized_source_candidates"
            evidence = {key: value for key, value in evidence.items() if key != "hist"}
        else:
            family = source_family(layer_id)
            if layer_id in mixed_guitars:
                spans = model.predict(samples, family=family, guitar_from_mix=True)
            else:
                spans = model.predict(samples, family=family)
            kind = "raw_model_spans"
            evidence = {}
        spans = [
            replace(note, end=min(note.end, duration))
            for note in spans
            if note.start < min(note.end, duration)
        ]
        notes_path = output / f"{layer_id}.notes.json"
        midi_path = output / f"{layer_id}.mid"
        write_json(
            notes_path,
            {
                "layer_id": layer_id,
                "coordinate_system": "prepared-audio-seconds",
                "status": "machine_candidates",
                "listening_verified": False,
                "method": method,
                "notes": [
                    {
                        "pitch": note.pitch,
                        "start_seconds": note.start,
                        "end_seconds": note.end,
                        "score": note.score,
                    }
                    for note in spans
                ],
                **evidence,
            },
        )
        writer.write_spans(midi_path, layer_id, tempo, spans, duration, kind)
        layers.append(
            {
                "layer_id": layer_id,
                "source": bundle["stems"][layer_id],
                "note_count": len(spans),
                "note_kind": kind,
                **(
                    {"guitar_from_mix": True}
                    if model is not None and layer_id in mixed_guitars
                    else {}
                ),
                "notes": {"path": notes_path.name, "sha256": _digest(notes_path)},
                "midi": {"path": midi_path.name, "sha256": _digest(midi_path)},
            }
        )
    return layers
