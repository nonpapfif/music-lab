"""Assemble the shared source.json format from DSP stem evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .features import RATE, _db, mix_support
from .harmony_map import apply_harmony_map
from .media import decode
from .structure import rank_phrases

Record = dict[str, Any]


def build_source(
    output: Path,
    recording: Record,
    reference: Path,
    bundle: Record,
    layers: list[Record],
) -> Record:
    timeline = recording["timeline"]
    bars = timeline["bars"]
    mix = decode(reference)
    mix_energy = [
        _db(mix[round(bar["start"] * RATE) : round(bar["end"] * RATE)]) for bar in bars
    ]
    phrases = []
    tracks = []
    chords = []
    uncertain = []
    for layer in layers:
        name = layer["layer_id"]
        evidence = json.loads((output / layer["notes"]["path"]).read_bytes())
        for phrase in evidence["phrases"]:
            index = phrase["bar"] - 1
            energy = evidence["energy"][index]
            phrase["bar_rms_dbfs"] = energy
            phrase["relative_bar_db"] = round(energy - mix_energy[index], 2)
        phrases.extend(evidence["phrases"])
        chords.extend(evidence["chords"])
        uncertain.extend(evidence["uncertain"])
        mix_support(mix, evidence["events"])
        tracks.append(
            {
                "name": name,
                "path": bundle["stem_paths"][name],
                "sha256": layer["source"]["sha256"],
                "origin": "aligned_stem",
                "midi_path": layer["midi"]["path"],
                "midi_kind": layer["note_kind"],
                "bar_rms_dbfs": evidence["energy"],
                **{
                    key: evidence[key]
                    for key in (
                        "events",
                        "passage_effects",
                        "model_notes",
                        "spectral_candidates",
                        "grid_collisions",
                        "transcription_backend",
                        "effects",
                    )
                },
            }
        )

    rank_phrases(phrases, bars)
    provenance = recording.get("source", {})
    source = {
        "title": recording.get("title", "Prepared recording"),
        "tempo": timeline["tempo"],
        "beats_per_bar": timeline["beats_per_bar"],
        "steps_per_beat": timeline["steps_per_beat"],
        "timeline": bars,
        "sections": timeline.get("sections", []),
        "phrases": phrases,
        "tracks": tracks,
        "duration_seconds": bundle["frames"] / bundle["sample_rate"],
        "mix_path": str(reference),
        "mix_sha256": bundle["source_audio_sha256"],
        "recording_id": bundle["recording_id"],
        "original_sha256": (
            bundle["recording_id"]
            if provenance.get("identity_basis") == "original-sha256"
            else None
        ),
        "timeline_revision": bundle["timeline_revision"],
        "coordinate_system": "prepared-audio-seconds",
        "analysis_sample_rate": RATE,
        "requested_backend": "dsp",
        "note_model_status": "dsp_requested",
        "tempo_candidates": timeline.get("tempo_candidates", []),
        "first_downbeat": timeline.get("first_downbeat"),
        "tempo_source": timeline.get("tempo_source"),
        "chord_candidates": chords,
        "uncertain_regions": uncertain,
        "section_basis": timeline.get("section_basis"),
        "listening_verified": False,
    }
    apply_harmony_map(source)
    return source
