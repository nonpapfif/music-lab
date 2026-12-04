"""Orchestrate local source acquisition, timing, transcription and evidence export."""

import importlib.util
import json
import re
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from arrangement.playability import source_family, source_name

from .attribution import ambiguous_bass_bars
from .chord_estimation import HarmonyAudio, apply_spectral_harmony
from .features import RATE, Audio, _db, _rms, mix_support
from .guitar_string_evidence import add_string_evidence
from .harmony_map import apply_harmony_map
from .key_estimation import estimate_key
from .media import EvidenceTrack, SeparationStrategy, _digest, archive, decode, select_strategy
from .nonband import NONBAND_CORE_RATIOS, attribute_notes, residual_notes
from .note_model import MODEL, BasicPitch, NoteSpan
from .rhythm import recording_grid
from .section_features import key_section_ranges
from .source_evidence import SourceEvidence, track_evidence
from .source_midi import SourceMidiWriter
from .structure import estimate_sections, rank_phrases
from .transcription import PITCHED_MODEL_TRACKS, GridTranscriber
from .transcription_instruments import source_family as transcription_family
from .transcription_instruments import sw_guitar_stems, validate_transcription_choices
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
        prepared_input: bool = False,
        tsumugi_bass: bool = False,
        synth_pitch_ranker: bool = False,
        guitar_palm_mute: bool = False,
        guitar_mix_provenance: dict[str, Any] | None = None,
        guitar_pull_off: bool = False,
        synth_pitch_combined: bool = False,
        tsumugi_guitar: bool = False,
        tsumugi_synth: bool | None = None,
        tsumugi_keys: bool = False,
        meter_map: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if backend not in {"auto", "dsp", "demucs", "demucs-6s"}:
            raise ValueError("backend must be auto, dsp, demucs or demucs-6s")
        if bpm is not None and not 4 <= bpm <= 300:
            raise ValueError("bpm must be in 4..300")
        if type(beats_per_bar) is not int or not 1 <= beats_per_bar <= 16:
            raise ValueError("beats_per_bar must be in 1..16")
        if type(steps_per_beat) is not int or steps_per_beat not in {1, 2, 4}:
            raise ValueError("steps_per_beat must be 1, 2 or 4")
        validate_transcription_choices(
            tsumugi_synth=tsumugi_synth,
            synth_pitch_ranker=synth_pitch_ranker,
            synth_pitch_combined=synth_pitch_combined,
            tsumugi_guitar=tsumugi_guitar,
            guitar_palm_mute=guitar_palm_mute,
            guitar_pull_off=guitar_pull_off,
        )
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
        if stems:
            families = {transcription_family(name) for name in stems}
            for required_family in requested:
                if required_family not in families:
                    raise ValueError(
                        f"Tsumugi {required_family} transcription requires a {required_family} stem"
                    )
        if tsumugi_bass:
            validate_bass_assets()
        if synth_pitch_combined and (backend == "dsp" or self.transcriber is not None):
            raise ValueError("Combined synth pitch decoder requires Basic Pitch analysis")
        if synth_pitch_ranker and (backend == "dsp" or self.transcriber is not None):
            raise ValueError("Synth pitch ranker requires Basic Pitch analysis")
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
            tempo, candidates, clock, downbeat, timeline = recording_grid(
                mix, bpm, beats_per_bar, first_downbeat, steps_per_beat, meter_map
            )
        elif meter_map:
            raise ValueError("Use the prepared clock or a new meter map, not both")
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
        synth_transcription_status = None
        if (
            tsumugi_synth is None
            and backend != "dsp"
            and self.transcriber is None
            and not (synth_pitch_ranker or synth_pitch_combined)
            and any(transcription_family(track.name) == "synth" for track in tracks)
        ):
            try:
                validate_part_assets("keyboard")
            except FileNotFoundError:
                # Preserve the available Basic Pitch / DSP route on installations
                # without the optional specialist assets. Explicit requests fail above.
                synth_transcription_status = "tsumugi_assets_absent"
            else:
                requested["synth"] = "keyboard"
                synth_transcription_status = "tsumugi_selected"
        mixed_guitars = sw_guitar_stems(guitar_mix_provenance) if guitar_mix_provenance else {}
        if mixed_guitars:
            assert guitar_mix_provenance is not None
            if guitar_mix_provenance["source_audio_sha256"] != mix_digest:
                raise ValueError("Guitar separation provenance belongs to a different recording")
            for name, expected in mixed_guitars.items():
                track = next((t for t in tracks if t.name == name), None)
                if (
                    track is None
                    or track.origin != "user_supplied"
                    or _digest(track.path) != expected
                ):
                    raise ValueError(f"Guitar separation provenance differs from stem {name}")
        specialist_spans: dict[str, list[NoteSpan]] = {}
        specialist_tracks: list[tuple[EvidenceTrack, str]] = []
        for requested_family, part in requested.items():
            matching = [t for t in tracks if transcription_family(t.name) == requested_family]
            if not matching:
                raise ValueError(
                    f"Tsumugi {requested_family} transcription requires a {requested_family} stem"
                )
            if self.transcriber is not None:
                raise ValueError(
                    f"Tsumugi {requested_family} cannot be combined with a custom transcriber"
                )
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
        key_tracks: list[dict[str, Any]] = []
        refined_guitar = False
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
        if synth_pitch_ranker:
            if model_status != "ready":
                raise ValueError(f"Synth pitch ranker requires Basic Pitch: {model_status}")
            if not any(transcription_family(t.name) == "synth" for t in tracks):
                raise ValueError("Synth pitch ranker requires a recognized synth stem")
        if synth_pitch_combined:
            if model_status != "ready":
                raise ValueError(
                    f"Combined synth pitch decoder requires Basic Pitch: {model_status}"
                )
            if not any(transcription_family(t.name) == "synth" for t in tracks):
                raise ValueError("Combined synth pitch decoder requires a recognized synth stem")
        model = None
        if model_status == "ready":
            if synth_pitch_ranker:
                model = BasicPitch(MODEL, synth_pitch_ranker=True)
            elif synth_pitch_combined:
                model = BasicPitch(MODEL, synth_pitch_combined=True)
            else:
                model = BasicPitch(MODEL)
        residual_comparison = (
            [decode(t.path) for t in tracks if transcription_family(t.name) in {"guitar", "keys"}]
            if model and any(transcription_family(t.name) in NONBAND_CORE_RATIOS for t in tracks)
            else []
        )
        residual = mix.copy()
        harmony_audio = HarmonyAudio(mix)
        comparison_tracks = {t.name: t for t in tracks if t.origin.endswith("_estimate")}
        comparisons: dict[str, Audio] = {}
        prefetched: dict[str, list[NoteSpan]] = {}
        nonband_tracks = [t for t in tracks if transcription_family(t.name) in NONBAND_CORE_RATIOS]
        # Multi-output attribution is only possible when named family evidence is supplied.
        if (
            model
            and len(nonband_tracks) > 1
            and any(transcription_family(t.name) != "other" for t in nonband_tracks)
        ):
            groups: dict[str, tuple[str, list[NoteSpan], Audio]] = {}
            for t in nonband_tracks:
                family = transcription_family(t.name)
                assert family is not None
                wave = decode(t.path)
                if abs(len(wave) - len(mix)) > 0.10 * RATE:
                    raise ValueError(
                        f"Stem {t.name} has different duration; supply time-aligned audio"
                    )
                spans = residual_notes(
                    model.predict(wave, family=family),
                    wave,
                    residual_comparison,
                    minimum_ratio=NONBAND_CORE_RATIOS[family],
                )
                groups[t.name] = (family, spans, wave)
                comparisons[t.name] = wave
            prefetched = attribute_notes(groups, residual_ratio=0.25)
        for track in tracks:
            name, dest, origin = track.name, track.path, track.origin
            x = mix if origin == "unseparated_mix" else comparisons.pop(name, None)
            if x is None:
                x = decode(dest)
            if abs(len(x) - len(mix)) > 0.10 * RATE:
                raise ValueError(f"Stem {name} has different duration; supply time-aligned audio")
            harmony_audio.add(transcription_family(name), x)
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
            guitar_baseline: list[NoteSpan] = []
            transcriber = self.transcriber or GridTranscriber(
                model,
                mix=mix if origin.endswith("_estimate") else None,
                ambiguous_bass=bass_evidence,
                tsumugi_spans=specialist_spans.get(name),
                residual_comparison=residual_comparison,
                model_spans=prefetched.get(name),
                guitar_from_mix=name in mixed_guitars and name not in specialist_spans,
                # A supplied stem alone is not proof of isolation: the song agent
                # supplies separator outputs through the same interface.
                dedicated_guitar=(
                    bool(stems)
                    and not prepared_input
                    and prepared_reference is None
                    and origin == "user_supplied"
                    and transcription_family(name) == "guitar"
                    and name not in mixed_guitars
                    and np.array_equal(x, mix)
                ),
                guitar_baseline=guitar_baseline,
                guitar_palm_mute=guitar_palm_mute is True,
                guitar_pull_off=guitar_pull_off is True,
                vocal_side=decode(dest, side=True)
                if source_family(name) == "vocals" and not source_name(name).startswith("backing")
                else None,
            )
            result = transcriber.transcribe(
                name, origin, x, timeline, beats_per_bar, steps_per_beat
            )
            # A guitar release-only revision must not act as new evidence for a regional key.
            # Reuse its admitted span list on the same grid; no second master model inference.
            if guitar_baseline and [asdict(n) for n in guitar_baseline] != result["model_notes"]:
                transcriber.model_spans = guitar_baseline
                key_tracks.append(
                    transcriber.transcribe(name, origin, x, timeline, beats_per_bar, steps_per_beat)
                )
                refined_guitar = True
            else:
                key_tracks.append(result)
            if (
                self.transcriber is None
                and transcription_family(name) == "guitar"
                and result["transcription_backend"]
                in {"basic_pitch_onnx_and_spectrum", "tsumugi_and_spectrum"}
            ):
                add_string_evidence(dest, result["phrases"], timeline)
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
                    **(
                        {"guitar_from_mix": True}
                        if (
                            model is not None
                            and name in mixed_guitars
                            and result["transcription_backend"] == "basic_pitch_onnx_and_spectrum"
                        )
                        else {}
                    ),
                    "mix_relative_rms_db": round(_db(x[:n]) - mix_db, 2),
                }
            )
        key_phrases = None
        if refined_guitar:
            key_evidence = SourceEvidence(mix, timeline)
            for key_track in key_tracks:
                key_evidence.add_track(
                    {
                        "phrases": deepcopy(key_track["phrases"]),
                        "energy": key_track["energy"],
                        "chords": [],
                        "uncertain": [],
                    }
                )
            key_phrases = key_evidence.phrases
            rank_phrases(key_phrases, timeline)
        rank_phrases(evidence.phrases, timeline)
        section_basis = "bar chroma, rhythmic attacks, ensemble density, level and recurrence"
        key_sections = None
        if prepared_reference is None:
            sections, basis = estimate_sections(
                timeline, evidence.mix_levels, evidence.phrases, mix
            )
            section_basis = basis or section_basis
            if basis:
                key_sections = key_section_ranges(timeline, evidence.mix_levels, evidence.phrases)
            if key_phrases is not None:
                key_sections = key_section_ranges(timeline, evidence.mix_levels, key_phrases)
        else:
            sections = shared["sections"]
            key_sections = shared.get("key_sections")
        source = {
            "title": path.stem if prepared_reference is None else prepared_reference["title"],
            "tempo": round(tempo) if prepared_reference is None else tempo,
            "beats_per_bar": beats_per_bar,
            "steps_per_beat": steps_per_beat,
            "timeline": timeline,
            "sections": sections,
            **({"key_sections": key_sections} if key_sections is not None else {}),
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
            **(
                {"synth_transcription_status": synth_transcription_status}
                if synth_transcription_status
                else {}
            ),
            **({"synth_pitch_ranker": True} if synth_pitch_ranker else {}),
            **({"synth_pitch_combined": True} if synth_pitch_combined else {}),
            "tempo_candidates": candidates,
            "first_downbeat": downbeat,
            "tempo_source": clock,
            "key_candidate": estimate_key(mix),
            "chord_candidates": evidence.chords,
            "uncertain_regions": evidence.uncertain,
            "section_basis": section_basis,
            "limitations": [
                "Meter phase is an accent-based candidate unless a first downbeat was supplied.",
                "Attacks and continuations are proposals from grid pitch and waveform evidence.",
                "Backing vocals require identifiable stem evidence; mix cannot establish voices.",
            ],
        }
        if guitar_palm_mute is True:
            source["guitar_palm_mute"] = True
        if guitar_pull_off is True:
            source["guitar_pull_off"] = True
        if prepared_reference is not None:
            source.update(
                recording_id=prepared_reference["recording_id"],
                timeline_revision=prepared_reference["timeline_revision"],
                section_basis=shared["section_basis"],
            )
        apply_harmony_map(source)
        if key_phrases is not None:
            key_source = {**source, "phrases": key_phrases}
            apply_harmony_map(key_source)
            source["local_key_candidates"] = key_source["local_key_candidates"]
        apply_spectral_harmony(source, harmony_audio)
        (output / "source.json").write_text(json.dumps(source, indent=2, allow_nan=False) + "\n")
        return source
