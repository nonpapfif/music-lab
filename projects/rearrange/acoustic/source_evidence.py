"""Assemble shared arrangement evidence from local or bundled stem analysis."""

from typing import Any

from .features import RATE, Audio, _db

Record = dict[str, Any]


class SourceEvidence:
    def __init__(self, mix: Audio, bars: list[Record]) -> None:
        self.mix_levels = [
            _db(mix[round(bar["start"] * RATE) : round(bar["end"] * RATE)]) for bar in bars
        ]
        self.phrases: list[Record] = []
        self.chords: list[Record] = []
        self.uncertain: list[Record] = []

    def add_track(self, track: Record) -> None:
        for phrase in track["phrases"]:
            index = phrase["bar"] - 1
            energy = track["energy"][index]
            phrase["bar_rms_dbfs"] = energy
            phrase["relative_bar_db"] = round(energy - self.mix_levels[index], 2)
        self.phrases.extend(track["phrases"])
        self.chords.extend(track["chords"])
        self.uncertain.extend(track["uncertain"])


def track_evidence(track: Record) -> Record:
    return {
        "bar_rms_dbfs": track["energy"],
        "events": track["events"],
        "passage_effects": track["passage_effects"],
        "model_notes": track["model_notes"],
        "spectral_candidates": track["spectral_candidates"],
        "grid_collisions": track["grid_collisions"],
        "transcription_backend": track["transcription_backend"],
        "effects": track["effects"],
    }
