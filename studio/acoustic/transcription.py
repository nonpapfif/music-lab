"""Quantize conservative pitch and percussion candidates from one aligned track."""

from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import numpy as np

from .difficulty import assess_difficulty
from .features import RATE, Audio, _chord, _db, _effects, _rms, _tones
from .harmonics import harmonic_voices, spatial_harmonies, vocal_grid
from .instruments import source_family, source_name
from .meter_map import bar_meter
from .nonband import NONBAND_CORE_RATIOS, residual_notes
from .note_grid import NearestNoteGrid
from .note_model import BasicPitch, NoteModel, NoteSpan
from .percussion import percussion_grid
from .transcription_instruments import source_family as transcription_family

PITCHED_MODEL_TRACKS = frozenset({"piano", "keys", "guitar", "bass", "synth", *NONBAND_CORE_RATIOS})

ROLES = {
    "vocals": "melody",
    "vocal": "melody",
    "voice": "melody",
    "melody": "melody",
    "backing": "backing",
    "backing_vocals": "backing",
    "bass": "bass",
    "drums": "drums",
    "percussion": "drums",
    "guitar": "pulse",
    "piano": "harmony",
    "keys": "harmony",
    "synth": "harmony",
    "other": "harmony",
    "hook": "hook",
}


def _continuations(x: Audio, start: float, notes: list[int], previous: list[int]) -> list[int]:
    common = [n for n in notes if n in previous]
    if not common:
        return []
    index = round(start * RATE)
    width = round(0.012 * RATE)
    if index < 4 * width:
        return []
    before = _rms(x[index - 4 * width : index - 2 * width])
    after = _rms(x[index + width : index + 3 * width])
    near = min(_rms(x[index - width : index]), _rms(x[index : index + width]))
    if near < 0.45 * max(before, after) or after > 1.8 * before:
        return []
    return common


class GridTranscriber:
    def __init__(
        self,
        model: NoteModel | None = None,
        *,
        mix: Audio | None = None,
        vocal_side: Audio | None = None,
        ambiguous_bass: dict[int, dict[str, float]] | None = None,
        family_for: Callable[[object], str | None] = source_family,
        tsumugi_spans: list[NoteSpan] | None = None,
        residual_comparison: list[Audio] | None = None,
        model_spans: list[NoteSpan] | None = None,
        dedicated_guitar: bool = False,
        guitar_baseline: list[NoteSpan] | None = None,
        guitar_from_mix: bool = False,
        guitar_palm_mute: bool = False,
        guitar_pull_off: bool = False,
    ):
        self.model = model
        self.mix = mix
        self.vocal_side = vocal_side
        self.ambiguous_bass = ambiguous_bass or {}
        self.family_for = family_for
        self.tsumugi_spans = tsumugi_spans
        self.residual_comparison = residual_comparison or []
        self.model_spans = model_spans
        self.dedicated_guitar = dedicated_guitar
        self.guitar_baseline = guitar_baseline
        self.guitar_from_mix = guitar_from_mix
        self.guitar_palm_mute = guitar_palm_mute
        self.guitar_pull_off = guitar_pull_off

    def transcribe(
        self,
        name: str,
        origin: str,
        x: Audio,
        timeline: list[dict[str, Any]],
        beats_per_bar: int,
        steps_per_beat: int = 2,
    ) -> dict[str, Any]:
        mix = self.mix if origin.endswith("_estimate") else None
        vocal_side = self.vocal_side
        hist = np.zeros(12)
        phrases: list[dict[str, Any]] = []
        chords: list[dict[str, Any]] = []
        uncertain: list[dict[str, Any]] = []
        family = self.family_for(name) or name
        backing_stem = family == "vocals" and source_name(name).startswith("backing")
        role = (
            "backing"
            if backing_stem
            else ROLES.get(family, "melody" if family == "mix" else "harmony")
        )
        # Model aliases must not replace the original arrangement family or role.
        model_family = transcription_family(name) if isinstance(self.model, BasicPitch) else family
        tsumugi = self.tsumugi_spans is not None
        specialist = self.model if not tsumugi and model_family in PITCHED_MODEL_TRACKS else None
        if self.tsumugi_spans is not None:
            spans = self.tsumugi_spans
        elif isinstance(specialist, BasicPitch) and self.model_spans is not None:
            spans = self.model_spans
        elif isinstance(specialist, BasicPitch):
            if model_family == "guitar" and self.guitar_from_mix:
                spans = specialist.predict(
                    x,
                    family=model_family,
                    guitar_from_mix=True,
                    guitar_baseline=self.guitar_baseline,
                )
            elif model_family == "guitar" and self.guitar_baseline is not None:
                spans = specialist.predict(
                    x, family=model_family, guitar_baseline=self.guitar_baseline
                )
            else:
                spans = specialist.predict(x, family=model_family)
            if model_family in NONBAND_CORE_RATIOS:
                spans = residual_notes(
                    spans,
                    x,
                    self.residual_comparison,
                    minimum_ratio=NONBAND_CORE_RATIOS[model_family],
                )
        else:
            spans = specialist.predict(x) if specialist else []
        grid = (
            NearestNoteGrid(
                [s for bar in timeline for s in bar["cell_starts"]], timeline[-1]["end"], spans
            )
            if specialist or tsumugi
            else None
        )
        starts_all = [t for bar in timeline for t in bar["cell_starts"]]
        vocal = family == "vocals"
        voices = vocal_grid(x, starts_all, timeline[-1]["end"]) if vocal else {}
        spatial = (
            spatial_harmonies(x, vocal_side, voices, timeline[-1]["end"])
            if vocal and vocal_side is not None
            else {}
        )
        drums = percussion_grid(x, starts_all) if role == "drums" else {}
        spectral_candidates: list[dict[str, Any]] = []
        fx = _effects(x)
        energy: list[float] = []
        events: list[dict[str, Any]] = []
        previous: list[int] = []
        local_effects: list[dict[str, Any]] = []
        for bar in timeline:
            start, end = bar["start"], bar["end"]
            segment = x[round(start * RATE) : round(end * RATE)]
            energy.append(_db(segment))
            passage_fx = _effects(segment)
            local_effects.append(
                {"bar": bar["bar"], "start": start, "end": end, "measurements": passage_fx}
            )
            cells: list[list[int]] = []
            strengths: list[float] = []
            secondary: list[list[int]] = []
            missing = 0
            suppressed = 0
            unattributed_steps: list[int] = []
            attribution = self.ambiguous_bass.get(bar["bar"])
            quiet_bar = False
            if mix is not None:
                mix_level = _db(mix[round(start * RATE) : round(end * RATE)])
                quiet_bar = energy[-1] < -50 and energy[-1] < mix_level - 35
            starts = bar["cell_starts"]
            holds: list[list[int]] = []
            states: list[str] = []
            for a, b in zip(starts, [*starts[1:], end]):
                window = x[round(a * RATE) : round(b * RATE)]
                notes: list[int]
                additional: list[int] = []
                model_cell = grid.cells[a] if grid else None
                method = "drum_transient" if role == "drums" else "spectral_peaks"
                weak = quiet_bar
                if mix is not None and not weak:
                    stem_db = _db(window)
                    weak = (
                        stem_db < -50 and stem_db < _db(mix[round(a * RATE) : round(b * RATE)]) - 35
                    )
                if (weak or attribution) and _rms(window) > 0.00003:
                    unattributed_steps.append(len(cells))
                if attribution:
                    notes, strength = [], 0.0
                elif weak:
                    notes, strength = [], 0.0
                    suppressed += 1
                elif role == "drums":
                    notes = drums[a]
                    strength = 0.55 if notes else 0.0
                elif vocal:
                    pitches, strength = voices[a]
                    notes, additional = pitches[:1], pitches[1:]
                    if a in spatial:
                        lead, harmony, strength = spatial[a]
                        notes, additional = [lead], [harmony]
                    method = "vocal_harmonic_series"
                else:
                    if role == "bass":
                        notes, strength = harmonic_voices(window, 23, 72)
                        notes = notes[:1]
                    else:
                        notes, strength = _tones(window, 35, 102)
                    if model_cell is not None:
                        model_notes = list(model_cell.scores)
                        shared = set(notes) & set(model_notes)
                        extra = [n for n in notes if n not in model_cell.scores]
                        if extra:
                            spectral_candidates.append(
                                {
                                    "start": a,
                                    "end": b,
                                    "pitches": extra,
                                    "spectral_score": strength,
                                    "reason": "absent_from_model_grid",
                                }
                            )
                        notes = sorted(model_notes)
                        if role == "bass" and shared and strength >= 0.45:
                            fundamental = min(shared)
                            notes = [n for n in notes if n <= fundamental or (n - fundamental) % 12]
                        strength = (
                            float(np.mean([model_cell.scores[n] for n in notes])) if notes else 0.0
                        )
                        method = (
                            ("tsumugi_with_spectral_agreement" if shared else "tsumugi_candidate")
                            if tsumugi
                            else (
                                "basic_pitch_with_spectral_agreement"
                                if shared
                                else "basic_pitch_candidate"
                            )
                        )
                    elif role in {"melody", "bass", "hook"}:
                        chord = _chord(notes)
                        if chord and name == "mix":
                            chords.append({"start": a, "end": b, "symbol": chord, "track": name})
                        notes = notes[:1]
                if model_cell is not None:
                    held = [n for n in notes if n not in model_cell.attacks and n in previous]
                else:
                    held = _continuations(x, a, notes, previous) if role != "drums" else []
                    if vocal and notes == previous and strength < 0.55:
                        # A breath or vowel release may briefly reset the envelope.
                        # A weak pitch estimate alone cannot establish a new syllable.
                        held = notes
                previous = notes
                holds.append(held)
                states.append(
                    "pitched"
                    if notes
                    else "unknown"
                    if (unattributed_steps and unattributed_steps[-1] == len(cells))
                    or _rms(window) >= 0.0006
                    else "rest"
                )
                if notes:
                    strengths.append(strength)
                    events.append(
                        {
                            "start": round(a, 4),
                            "end": round(b, 4),
                            "pitches": notes,
                            "continued": held,
                            "method": method,
                            "confidence": round(strength, 3),
                        }
                    )
                    if role != "drums":
                        for note in notes:
                            hist[note % 12] += (b - a) * strength
                        chord = _chord(notes)
                        if chord:
                            chords.append({"start": a, "end": b, "symbol": chord, "track": name})
                elif not weak and _rms(window) >= 0.0006:
                    missing += 1
                secondary.append(additional[:1] if vocal and not backing_stem else [])
                cells.append(notes)
            cells.extend(
                [[] for _ in range(steps_per_beat * bar_meter(bar, beats_per_bar) - len(cells))]
            )
            holds.extend([[] for _ in range(len(cells) - len(holds))])
            states.extend(["padding"] * (len(cells) - len(states)))
            if attribution:
                uncertain.append(
                    {
                        "track": name,
                        "bar": bar["bar"],
                        "start": start,
                        "end": end,
                        "reason": "estimated low bass overlaps accompaniment; instrument unresolved",
                        "measurements": attribution,
                    }
                )
            if suppressed:
                uncertain.append(
                    {
                        "track": name,
                        "bar": bar["bar"],
                        "start": start,
                        "end": end,
                        "reason": "stem too quiet relative to aligned mix for attribution",
                        "count": suppressed,
                    }
                )
            if missing:
                uncertain.append(
                    {
                        "track": name,
                        "bar": bar["bar"],
                        "start": start,
                        "end": end,
                        "reason": "active cells without reliable events",
                        "count": missing,
                    }
                )
            level, difficulty = assess_difficulty(cells, holds, starts, end, bar["beats"], role)
            phrases.append(
                {
                    "id": f"{name}-{bar['bar']}",
                    "bar": bar["bar"],
                    "role": role,
                    "level": level,
                    "difficulty_evidence": difficulty,
                    "required": role in {"melody", "bass", "drums"},
                    "cells": None if missing and not strengths else cells,
                    "confidence": round(float(np.mean(strengths)), 3) if strengths else 0.0,
                    "importance": 0.9 if role in {"melody", "bass", "drums"} else 0.6,
                    "evidence": f"{origin} {name}, {start:.3f}-{end:.3f}s",
                    "instrument": name,
                    "continuations": holds,
                    "cell_states": states,
                    "effects": passage_fx,
                }
            )

            if unattributed_steps:
                phrases[-1]["unattributed_steps"] = unattributed_steps

            # Adjacent windows must agree before exposing a tentative second voice.
            backing = [
                cell
                if cell
                and (
                    (i and secondary[i - 1] == cell)
                    or (i + 1 < len(secondary) and secondary[i + 1] == cell)
                )
                else []
                for i, cell in enumerate(secondary)
            ]
            if any(backing):
                backing.extend([[] for _ in range(len(cells) - len(backing))])
                phrases.append(
                    {
                        **phrases[-1],
                        "id": f"{name}-secondary-{bar['bar']}",
                        "role": "backing",
                        "instrument": "vocal harmony candidate",
                        "level": 1,
                        "required": False,
                        "importance": 0.45,
                        "confidence": 0.42,
                        "cells": backing,
                        "continuations": [
                            [
                                n
                                for n in c
                                if i
                                and n in backing[i - 1]
                                and _continuations(x, starts[i], [n], [n])
                            ]
                            for i, c in enumerate(backing)
                        ],
                        "cell_states": ["pitched" if c else "unknown" for c in backing],
                        "evidence": (
                            f"Persistent center/side pitch contrast in {name}, {start:.3f}-{end:.3f}s; stereo effects possible"
                            if any(a in spatial for a in starts)
                            else f"Persistent simultaneous pitch in {name}, {start:.3f}-{end:.3f}s; leakage possible"
                        ),
                    }
                )

                candidate = phrases[-1]
                candidate["level"], candidate["difficulty_evidence"] = assess_difficulty(
                    backing, candidate["continuations"], starts, end, bar["beats"], "backing"
                )

        if (
            self.dedicated_guitar
            and isinstance(specialist, BasicPitch)
            and model_family == "guitar"
            and origin == "user_supplied"
        ):
            from .guitar_techniques import (
                add_motion_evidence,
                add_strict_palm_evidence,
                add_technique_evidence,
            )

            if self.guitar_palm_mute:
                add_technique_evidence(x, phrases, timeline, spans)
            else:
                add_strict_palm_evidence(x, phrases, timeline, spans)
            if self.guitar_pull_off:
                add_motion_evidence(x, phrases, timeline, spans)
        return {
            "phrases": phrases,
            "chords": chords,
            "uncertain": uncertain,
            "hist": hist,
            "energy": energy,
            "effects": fx,
            "events": events,
            "passage_effects": local_effects,
            "spectral_candidates": spectral_candidates,
            "grid_collisions": grid.collisions if grid else [],
            "model_notes": [asdict(span) for span in spans],
            "transcription_backend": (
                "tsumugi_and_spectrum"
                if tsumugi
                else "basic_pitch_onnx_and_spectrum"
                if specialist
                else "dsp"
            ),
        }
