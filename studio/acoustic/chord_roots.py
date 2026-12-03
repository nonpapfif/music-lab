"""Root evidence from transcribed notes and multi-beat context for the spectral chord map."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import logsumexp

from .features import Audio
from .transcription_instruments import source_family

Record = dict[str, Any]
NOTE_FAMILIES = {
    "bass",
    "keys",
    "piano",
    "synth",
    "guitar",
    "other",
    "mix",
    "strings",
    "woodwind",
    "brass",
}
# Half-window sizes, in beats, of the centered context means.
CONTEXT_BEATS = (1, 3, 8)
BLOCKS = ("chroma", "bass", "note_chroma", "note_bass")
FEATURES = 12 * len(BLOCKS) * (1 + len(CONTEXT_BEATS)) + 1


@dataclass(frozen=True)
class RootSettings:
    """A zero root weight keeps the shipped decoder unchanged."""

    root_weight: float = 0.0
    switch_cost: float = 0.16


def _normalize(rows: Audio) -> Audio:
    return rows / np.maximum(rows.sum(axis=1, keepdims=True), 1e-12)


def note_features(tracks: list[Record], boundaries: Audio) -> tuple[Audio, Audio]:
    """Aggregate time/confidence weighted pitches and low-register evidence per cell.

    Model note spans are preferred; grid events (attacks plus continuations) are the fallback.
    An identified bass stem supplies the low register even when it rests.
    """
    cells = max(0, len(boundaries) - 1)
    pitches = np.zeros((cells, 128))
    bass_pitches = np.zeros_like(pitches)
    has_bass = False
    for track in tracks:
        family = source_family(track.get("name"))
        if family not in NOTE_FAMILIES:
            continue
        has_bass |= family == "bass"
        spans = track.get("model_notes") or [
            {
                "pitch": pitch,
                "start": event["start"],
                "end": event["end"],
                "score": event.get("confidence", 1.0),
            }
            for event in track.get("events", [])
            for pitch in set(event["pitches"]) | set(event.get("continued", []))
        ]
        for note in spans:
            pitch = int(note["pitch"])
            if not 0 <= pitch < 128:
                continue
            overlap = np.maximum(
                0,
                np.minimum(boundaries[1:], note["end"])
                - np.maximum(boundaries[:-1], note["start"]),
            )
            weight = overlap * max(0.0, float(note.get("score", 1.0)))
            pitches[:, pitch] += weight
            if family == "bass":
                bass_pitches[:, pitch] += weight
    low = bass_pitches if has_bass else pitches
    present = low > 0
    lowest = np.where(present.any(axis=1), present.argmax(axis=1), 128)
    distance = np.arange(128)[None, :] - lowest[:, None]
    low = low * np.exp(-np.maximum(distance, 0) / 4)
    chroma = np.column_stack([pitches[:, p::12].sum(axis=1) for p in range(12)])
    bass = np.column_stack([low[:, p::12].sum(axis=1) for p in range(12)])
    return _normalize(chroma), _normalize(bass)


def context_mean(rows: Audio, half: int) -> Audio:
    """Mean over rows i-half..i+half, clipped at the edges."""
    total = np.cumsum(np.vstack([np.zeros((1, rows.shape[1])), rows]), axis=0)
    count = len(rows)
    low = np.clip(np.arange(count) - half, 0, count)
    high = np.clip(np.arange(count) + half + 1, 0, count)
    return (total[high] - total[low]) / np.maximum(high - low, 1)[:, None]


def root_features(blocks: dict[str, Audio], steps_per_beat: int) -> Audio:
    """Return cells x 12 candidate roots x FEATURES, tied across transpositions."""
    columns = [blocks[name] for name in BLOCKS]
    columns += [
        context_mean(blocks[name], beats * steps_per_beat)
        for beats in CONTEXT_BEATS
        for name in BLOCKS
    ]
    rows = np.hstack(columns)
    rotated = np.stack(
        [
            np.hstack([np.roll(block, -root, axis=1) for block in np.hsplit(rows, len(columns))])
            for root in range(12)
        ],
        axis=1,
    )
    return np.concatenate([rotated, np.ones((len(rows), 12, 1))], axis=2)


def root_log_probs(blocks: dict[str, Audio], steps_per_beat: int, weights: Audio) -> Audio:
    """Cell-wise log probabilities of the twelve chord roots."""
    logits = root_features(blocks, steps_per_beat) @ np.asarray(weights)
    return np.asarray(logits - logsumexp(logits, axis=1, keepdims=True))
