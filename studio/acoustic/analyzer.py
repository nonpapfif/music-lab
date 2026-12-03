"""Orchestrate local source acquisition, timing, transcription and evidence export."""

import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from arrangement.playability import source_family, source_name

from .attribution import ambiguous_bass_bars
from .features import RATE, Audio, _db, _rms, mix_support
from .harmony_map import apply_harmony_map
from .key_estimation import estimate_key
from .media import EvidenceTrack, SeparationStrategy, _digest, archive, decode, select_strategy
from .note_model import MODEL, BasicPitch, NoteSpan
from .rhythm import _grid, source_timeline
from .source_evidence import SourceEvidence, track_evidence
from .source_midi import SourceMidiWriter
from .structure import rank_phrases, section_candidates
from .transcription import PITCHED_MODEL_TRACKS, GridTranscriber
from .transcription_instruments import source_family as transcription_family
from .tsumugi import transcribe_bass, transcribe_part, validate_bass_assets, validate_part_assets


class AudioAnalyzer:
    def __init__(
        self,
        separator: SeparationStrategy | None = None,
        transcriber: GridTranscriber | None = None,
    ):
        self.separator = separator
        self.transcriber = transcriber

    def analyze(
        self,
        path: Path,
        output: Path,
        *,
        bpm: float | None = None,
        beats_per_bar: int = 4,
        steps_per_beat: int = 2,
        stems: dict[str, Path] | None = None,
        backend: str = "auto",
        first_downbeat: float | None = None,
        prepared_reference: dict[str, Any] | None = None,
        tsumugi_bass: bool = False,
        tsumugi_guitar: bool = False,
        tsumugi_synth: bool = False,
        tsumugi_keys: bool = False,
    ) -> dict[str, Any]:
        if backend not in {"auto", "dsp", "demucs", "demucs-6s"}:
            raise ValueError("backend must be auto, dsp, demucs or demucs-6s")
        if bpm is not None and not 4 <= bpm <= 300:
            raise ValueError("bpm must be in 4..300")
        if type(beats_per_bar) is not int or not 1 <= beats_per_bar <= 16:
            raise ValueError("beats_per_bar must be in 1..16")
        if type(steps_per_beat) is not int or steps_per_beat not in {1, 2, 4}:
            raise ValueError("steps_per_beat must be 1, 2 or 4")
        requested = {
            family: part
            for family, part, enabled in (
                ("bass", "bass", tsumugi_bass),
                ("guitar", "guitar", tsumugi_guitar),
                ("synth", "keyboard", tsumugi_synth),
                ("keys", "keyboard", tsumugi_keys),
            )
            if enabled
        }
        if tsumugi_bass:
            validate_bass_assets()
        for part in dict.fromkeys(p for p in requested.values() if p != "bass"):
            validate_part_assets(part)
        output.mkdir(parents=True, exist_ok=True)
        folder = output / "audio"
        folder.mkdir(exist_ok=True)
        mix_path = folder / ("mix" + path.suffix.lower())
        archive(path, mix_path)
        mix = decode(mix_path)
        mix_digest = _digest(mix_path)
        seconds = len(mix) / RATE
        if prepared_reference is None:
            tempo, beats, candidates, clock, downbeat = _grid(
                mix, bpm, beats_per_bar, first_downbeat
            )
            timeline = source_timeline(mix, beats, tempo, beats_per_bar, downbeat, steps_per_beat)
        else:
            if mix_digest != prepared_reference["audio"]["sha256"]:
                raise ValueError("The staged audio differs from the prepared reference")
            shared = prepared_reference["timeline"]
            seconds = prepared_reference["audio"]["duration_seconds"]
            tempo = shared["tempo"]
            beats_per_bar = shared["beats_per_bar"]
            steps_per_beat = shared["steps_per_beat"]
            candidates = shared["tempo_candidates"]
            clock = shared["tempo_source"]
            downbeat = shared["first_downbeat"]
            timeline = shared["bars"]

        if stems:
            tracks = []
            for name, src in stems.items():
                if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                    raise ValueError(f"Invalid stem label: {name}")
                dest = archive(src, folder / ("stem-" + name + src.suffix.lower()))
                tracks.append(EvidenceTrack(name, dest, "user_supplied"))
        else:
            tracks = (self.separator or select_strategy(backend)).extract(mix_path, folder)
        specialist_spans: dict[str, list[NoteSpan]] = {}
        specialist_tracks: list[tuple[EvidenceTrack, str]] = []
        for family, part in requested.items():
            matching = [t for t in tracks if transcription_family(t.name) == family]
            if not matching:
                raise ValueError(f"Tsumugi {family} transcription requires a {family} stem")
            if self.transcriber is not None:
                raise ValueError(f"Tsumugi {family} cannot be combined with a custom transcriber")
            specialist_tracks.extend((track, part) for track in matching)
        # Finish the isolated workers before loading Basic Pitch.
        for track, part in specialist_tracks:
            if abs(len(decode(track.path)) - len(mix)) > 0.10 * RATE:
                raise ValueError(
                    f"Stem {track.name} has different duration; supply time-aligned audio"
                )
            notes_path = folder / f"{track.name}-tsumugi.json"
            specialist_spans[track.name] = (
                transcribe_bass(track.path, notes_path, seconds)
                if part == "bass"
                else transcribe_part(track.path, notes_path, seconds, part)
            )
        evidence = SourceEvidence(mix, timeline)
        manifest: list[dict[str, Any]] = []

        eligible = any(
            transcription_family(t.name) in PITCHED_MODEL_TRACKS and t.name not in specialist_spans
            for t in tracks
        )
        if self.transcriber:
            model_status = "custom_transcriber"
        elif backend == "dsp":
            model_status = "dsp_requested"
        elif not eligible:
            model_status = "no_eligible_instrument"
        elif not MODEL.is_file():
            model_status = "checkpoint_absent"
        elif importlib.util.find_spec("onnxruntime") is None:
            model_status = "runtime_absent"
        else:
            model_status = "ready"
        model = BasicPitch(MODEL) if model_status == "ready" else None
        residual = mix.copy()
        comparison_tracks = {t.name: t for t in tracks if t.origin.endswith("_estimate")}
        comparisons: dict[str, Audio] = {}
        for track in tracks:
            name, dest, origin = track.name, track.path, track.origin
            x = mix if origin == "unseparated_mix" else comparisons.pop(name, None)
            if x is None:
                x = decode(dest)
            if abs(len(x) - len(mix)) > 0.10 * RATE:
                raise ValueError(f"Stem {name} has different duration; supply time-aligned audio")
            bass_evidence = {}
            if (
                name == "bass"
                and self.transcriber is None
                and {"bass", "drums", "other"}.issubset(comparison_tracks)
            ):
                comparisons.update(
                    {n: decode(comparison_tracks[n].path) for n in ("other", "drums")}
                )
                bass_evidence = ambiguous_bass_bars(
                    x, comparisons["other"], comparisons["drums"], timeline
                )
            transcriber = self.transcriber or GridTranscriber(
                model,
                mix=mix if origin.endswith("_estimate") else None,
                ambiguous_bass=bass_evidence,
                tsumugi_spans=specialist_spans.get(name),
                vocal_side=decode(dest, side=True)
                if source_family(name) == "vocals" and not source_name(name).startswith("backing")
                else None,
            )
            result = transcriber.transcribe(
                name, origin, x, timeline, beats_per_bar, steps_per_beat
            )
            evidence.add_track(result)
            n = min(len(mix), len(x))
            if origin != "unseparated_mix":
                residual[:n] -= x[:n]
            mix_support(mix, result["events"])
            mix_db = _db(mix[:n])
            midi_path = folder / f"{name}-source.mid"
            midi_kind = SourceMidiWriter().write(midi_path, name, tempo, result, seconds)
            manifest.append(
                {
                    "name": name,
                    "path": dest.relative_to(output).as_posix(),
                    "origin": origin,
                    "midi_path": midi_path.relative_to(output).as_posix(),
                    "midi_kind": midi_kind,
                    "sha256": _digest(dest),
                    **track_evidence(result),
                    "mix_relative_rms_db": round(_db(x[:n]) - mix_db, 2),
                }
            )
        rank_phrases(evidence.phrases, timeline)
        sections = (
            section_candidates(timeline, evidence.mix_levels, evidence.phrases)
            if prepared_reference is None
            else shared["sections"]
        )
        source = {
            "title": path.stem if prepared_reference is None else prepared_reference["title"],
            "tempo": round(tempo) if prepared_reference is None else tempo,
            "beats_per_bar": beats_per_bar,
            "steps_per_beat": steps_per_beat,
            "timeline": timeline,
            "sections": sections,
            "phrases": evidence.phrases,
            "mix_path": mix_path.relative_to(output).as_posix(),
            "duration_seconds": seconds,
            "mix_sha256": mix_digest,
            "tracks": manifest,
            "stem_sum_residual_relative_db": round(
                20 * np.log10(max(_rms(residual), 1e-6) / max(_rms(mix), 1e-6)), 2
            )
            if tracks[0].origin != "unseparated_mix"
            else None,
            "analysis_sample_rate": RATE,
            "requested_backend": backend,
            "note_model_status": model_status,
            "tempo_candidates": candidates,
            "first_downbeat": downbeat,
            "tempo_source": clock,
            "key_candidate": estimate_key(mix),
            "chord_candidates": evidence.chords,
            "uncertain_regions": evidence.uncertain,
            "section_basis": "bar chroma, rhythmic attacks, ensemble density, level and recurrence",
            "limitations": [
                "Meter phase is an accent-based candidate unless a first downbeat was supplied.",
                "Attacks and continuations are proposals from grid pitch and waveform evidence.",
                "Backing vocals require identifiable stem evidence; mix cannot establish voices.",
            ],
        }
        if prepared_reference is not None:
            source.update(
                recording_id=prepared_reference["recording_id"],
                timeline_revision=prepared_reference["timeline_revision"],
                section_basis=shared["section_basis"],
            )
        apply_harmony_map(source)
        (output / "source.json").write_text(json.dumps(source, indent=2, allow_nan=False) + "\n")
        return source
