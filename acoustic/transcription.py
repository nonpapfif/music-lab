"""Quantize conservative pitch and percussion candidates from one aligned track."""

from dataclasses import asdict
from typing import Any

import numpy as np

from .difficulty import assess_difficulty
from .features import RATE, Audio, _chord, _db, _effects, _rms, _tones
from .note_grid import NearestNoteGrid
from .note_model import NoteModel

PITCHED_MODEL_TRACKS = frozenset({"piano", "keys", "guitar", "bass", "synth", "other"})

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
    def __init__(self, model: NoteModel | None = None):
        self.model = model

    def transcribe(
        self,
        name: str,
        origin: str,
        x: Audio,
        timeline: list[dict[str, Any]],
        beats_per_bar: int,
        steps_per_beat: int = 2,
    ) -> dict[str, Any]:
        hist = np.zeros(12)
        phrases: list[dict[str, Any]] = []
        chords: list[dict[str, Any]] = []
        uncertain: list[dict[str, Any]] = []
        role = ROLES.get(name.lower(), "melody" if name == "mix" else "harmony")
        specialist = self.model if name.lower() in PITCHED_MODEL_TRACKS else None
        spans = specialist.predict(x) if specialist else []
        grid = (
            NearestNoteGrid(
                [s for bar in timeline for s in bar["cell_starts"]], timeline[-1]["end"], spans
            )
            if specialist
            else None
        )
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
            starts = bar["cell_starts"]
            holds: list[list[int]] = []
            states: list[str] = []
            for a, b in zip(starts, [*starts[1:], end]):
                window = x[round(a * RATE) : round(b * RATE)]
                additional: list[int] = []
                model_cell = grid.cells[a] if grid else None
                method = "drum_transient" if role == "drums" else "spectral_peaks"
                if role == "drums" and len(window) > RATE * 0.04 and _rms(window) > 0.001:
                    # Each onset is classified by low/mid/high frequency energy.
                    envelope = abs(window)
                    peak = int(np.argmax(envelope))
                    if peak > RATE * 0.09 or np.max(envelope) < 2 * _rms(window):
                        notes, strength = [], 0.0
                    else:
                        spec = abs(np.fft.rfft(window * np.hanning(len(window)))) ** 2
                        hz = np.fft.rfftfreq(len(window), 1 / RATE)
                        bands = [
                            spec[hz < 150].sum(),
                            spec[(hz >= 150) & (hz < 3500)].sum(),
                            spec[hz >= 3500].sum(),
                        ]
                        notes, strength = [[36, 38, 42][int(np.argmax(bands))]], 0.55
                elif role == "drums":
                    notes, strength = [], 0.0
                else:
                    notes, strength = _tones(
                        window, 24 if role == "bass" else 35, 68 if role == "bass" else 102
                    )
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
                        strength = (
                            float(np.mean(list(model_cell.scores.values()))) if notes else 0.0
                        )
                        method = (
                            "basic_pitch_with_spectral_agreement"
                            if shared
                            else "basic_pitch_candidate"
                        )
                    elif role in {"melody", "bass", "hook"}:
                        chord = _chord(notes)
                        if chord and name == "mix":
                            chords.append({"start": a, "end": b, "symbol": chord, "track": name})
                        if name.lower() in {"vocals", "vocal", "voice"} and strength >= 0.65:
                            additional = [
                                n for n in notes[1:] if (n - notes[0]) % 12 in {3, 4, 7, 8, 9}
                            ]
                        notes = notes[:1]
                if model_cell is not None:
                    held = [n for n in notes if n not in model_cell.attacks and n in previous]
                else:
                    held = _continuations(x, a, notes, previous) if role != "drums" else []
                previous = notes
                holds.append(held)
                states.append(
                    "pitched" if notes else "unknown" if _rms(window) >= 0.0006 else "rest"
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
                elif _rms(window) >= 0.0006:
                    missing += 1
                secondary.append(additional[:1])
                cells.append(notes)
            cells.extend([[] for _ in range(steps_per_beat * beats_per_bar - len(cells))])
            holds.extend([[] for _ in range(len(cells) - len(holds))])
            states.extend(["padding"] * (len(cells) - len(states)))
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
                            [n for n in c if i and n in backing[i - 1] and holds[i]]
                            for i, c in enumerate(backing)
                        ],
                        "cell_states": ["pitched" if c else "unknown" for c in backing],
                        "evidence": f"Persistent simultaneous pitch in {name}, {start:.3f}-{end:.3f}s; leakage possible",
                    }
                )

                candidate = phrases[-1]
                candidate["level"], candidate["difficulty_evidence"] = assess_difficulty(
                    backing, candidate["continuations"], starts, end, bar["beats"], "backing"
                )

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
            "transcription_backend": "basic_pitch_onnx_and_spectrum" if specialist else "dsp",
        }
