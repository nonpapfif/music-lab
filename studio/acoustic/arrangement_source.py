"""Assemble the shared source.json format from DSP stem evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .chord_estimation import HarmonyAudio, apply_spectral_harmony
from .features import RATE, mix_support
from .harmony_map import apply_harmony_map
from .key_estimation import estimate_key
from .source_evidence import SourceEvidence, track_evidence
from .structure import rank_phrases
from .transcription_instruments import source_family
from .transcription_media import decode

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
    source_evidence = SourceEvidence(mix, bars)
    harmony_audio = HarmonyAudio(mix)
    tracks = []
    for layer in layers:
        name = layer["layer_id"]
        evidence = json.loads((output / layer["notes"]["path"]).read_bytes())
        family = source_family(name)
        if family in {"bass", "keys", "piano", "synth", "guitar", "other"}:
            harmony_audio.add(family, decode(Path(bundle["stem_paths"][name])))
        source_evidence.add_track(evidence)
        mix_support(mix, evidence["events"])
        tracks.append(
            {
                "name": name,
                "path": bundle["stem_paths"][name],
                "sha256": layer["source"]["sha256"],
                "origin": "aligned_stem",
                "midi_path": layer["midi"]["path"],
                "midi_kind": layer["note_kind"],
                **track_evidence(evidence),
            }
        )

    rank_phrases(source_evidence.phrases, bars)
    provenance = recording.get("source", {})
    source = {
        "title": recording.get("title", "Prepared recording"),
        "tempo": timeline["tempo"],
        "beats_per_bar": timeline["beats_per_bar"],
        "steps_per_beat": timeline["steps_per_beat"],
        "timeline": bars,
        "sections": timeline.get("sections", []),
        **({"key_sections": timeline["key_sections"]} if "key_sections" in timeline else {}),
        "phrases": source_evidence.phrases,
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
        "key_candidate": estimate_key(mix),
        "chord_candidates": source_evidence.chords,
        "uncertain_regions": source_evidence.uncertain,
        "section_basis": timeline.get("section_basis"),
        "listening_verified": False,
    }
    apply_harmony_map(source, family_for=source_family)
    apply_spectral_harmony(source, harmony_audio)
    return source
