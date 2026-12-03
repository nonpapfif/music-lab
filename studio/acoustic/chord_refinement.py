"""Experimental note-evidence decoder. The shipped harmony route is unchanged."""

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .chord_estimation import (
    NAMES,
    QUALITIES,
    SYMBOLS,
    ChordSettings,
    apply_chord_path,
    key_prior,
    model_logits,
    normalize,
    rotated_features,
    template_scores,
    viterbi,
)
from .features import Audio

Record = dict[str, Any]


@dataclass(frozen=True)
class NoteSettings:
    base: ChordSettings = field(default_factory=ChordSettings)
    model_weight: float = 0.0
    note_model: bool = False
    note_blend: float = 0.0
    bass_blend: float = 0.0
    bar_discount: float = 1.0
    beat_discount: float = 1.0
    bar_pool: float = 0.0
    recurrence: float = 0.0
    regional_key: bool = False
    seventh_mass: float = 0.0
    seventh_cells: float = 0.6
    slash: bool = False
    extensions: tuple[str, ...] = ()
    extension_mass: float | None = None
    extension_cells: float | None = None


def note_model_features(chroma: Audio, bass: Audio, notes: Audio, note_bass: Audio) -> Audio:
    spectral = rotated_features(chroma, bass)
    return np.concatenate((spectral[..., :-1], rotated_features(notes, note_bass)), axis=-1)


def bar_slices(source: Record) -> list[slice]:
    bars = []
    start = 0
    for bar in source["timeline"]:
        stop = start + len(bar["cell_starts"])
        bars.append(slice(start, stop))
        start = stop
    return bars


def switch_costs(source: Record, config: NoteSettings) -> Audio:
    costs = np.full(sum(len(b["cell_starts"]) for b in source["timeline"]), config.base.switch_cost)
    steps = source["steps_per_beat"]
    for bar in bar_slices(source):
        costs[bar.start : bar.stop : steps] *= config.beat_discount
        costs[bar.start] = config.base.switch_cost * config.bar_discount
    return costs


def pool_scores(scores: Audio, chroma: Audio, source: Record, config: NoteSettings) -> Audio:
    result = scores.copy()
    bars = bar_slices(source)
    if config.bar_pool:
        for bar in bars:
            result[bar] += config.bar_pool * scores[bar].mean(axis=0)
    if config.recurrence:
        for size in sorted({bar.stop - bar.start for bar in bars}):
            peers = [bar for bar in bars if bar.stop - bar.start == size]
            patterns = np.stack([chroma[bar].ravel() for bar in peers])
            patterns /= np.maximum(np.linalg.norm(patterns, axis=1, keepdims=True), 1e-12)
            similarity = patterns @ patterns.T
            np.fill_diagonal(similarity, 0)
            weights = np.where(similarity > 0.6, similarity, 0)
            pooled = np.einsum(
                "ij,jks->iks", normalize(weights), np.stack([scores[bar] for bar in peers])
            )
            for index, bar in enumerate(peers):
                result[bar] += config.recurrence * pooled[index]
    return result


def blend_evidence(spectral: Audio, notes: Audio, amount: float) -> Audio:
    if not amount:
        return spectral
    return np.where(
        notes.sum(axis=1, keepdims=True) > 0, normalize(spectral + amount * notes), spectral
    )


def decode_with_notes(
    source: Record,
    features: dict[str, Audio],
    config: NoteSettings,
    spectral_logits: Audio | None = None,
    note_logits: Audio | None = None,
) -> NDArray[np.int64]:
    chroma, bass, strength = (features[k] for k in ("chroma", "bass", "strength"))
    notes, note_bass = (features[k] for k in ("note_chroma", "note_bass"))
    base = config.base
    blended = blend_evidence(chroma, notes, config.note_blend)
    low = blend_evidence(bass, note_bass, config.bass_blend)
    key = source.get("key_candidate")
    scores = template_scores(
        blended,
        low,
        key,
        bass_weight=base.bass_weight,
        key_weight=base.key_weight,
        seventh_bias=base.seventh_bias,
    )
    if spectral_logits is not None and config.model_weight:
        learned = spectral_logits
        if config.note_model and note_logits is not None:
            learned = np.where(notes.sum(axis=1, keepdims=True) > 0, note_logits, learned)
        scores += config.model_weight * learned
    if config.regional_key:
        regional = {
            bar: region["name"]
            for region in source.get("local_key_candidates", [])
            for bar in range(region["start_bar"], region["end_bar"] + 1)
            if region["name"]
        }
        for bar, cells in zip(source["timeline"], bar_slices(source)):
            if bar["bar"] in regional:
                scores[cells] += base.key_weight * (
                    key_prior(regional[bar["bar"]]) - key_prior(key)
                )
    scores = pool_scores(scores, blended, source, config)
    # Note evidence alone cannot turn an unsupported acoustic segment into a chord.
    supported = (
        (strength >= base.min_strength)
        & ((chroma >= base.min_support).sum(axis=1) >= 3)
        & (chroma.max(axis=1) <= 0.70)
    )
    scores[~supported] = -2.0
    no_chord = np.where(supported, -2.0, 0.0)
    return viterbi(np.column_stack((scores, no_chord)), switch_costs(source, config))


def learned_scores(
    features: dict[str, Audio], weights: Audio, note_weights: Audio
) -> tuple[Audio, Audio]:
    chroma, bass, notes, low = (features[k] for k in ("chroma", "bass", "note_chroma", "note_bass"))
    return (
        model_logits(rotated_features(chroma, bass), weights),
        model_logits(note_model_features(chroma, bass, notes, low), note_weights),
    )


def refine_symbol(
    state: int, notes: Audio, bass: Audio, durations: Audio, steps: int, config: NoteSettings
) -> str:
    root = state % 12
    quality, intervals = QUALITIES[state // 12]
    active = notes.sum(axis=1) > 0
    if not active.any():
        return SYMBOLS[state]
    relative = np.roll(notes, -root, axis=1)
    weights = durations * active
    mass = np.average(relative, axis=0, weights=weights)

    def sustained(pc: int, threshold: float, cells: float = config.seventh_cells) -> bool:
        return bool(
            mass[pc] >= threshold
            and np.average(relative[:, pc] >= threshold / 2, weights=durations) >= cells
        )

    threshold = config.seventh_mass
    # Only refine on sufficiently dense evidence, not isolated passing notes.
    dense = np.average((relative > 0.035).sum(axis=1) >= 3, weights=durations) >= 0.5
    if threshold and dense:
        flat, major = sustained(10, threshold), sustained(11, threshold)
        if (
            quality in ("m", "m7", "dim")
            and sustained(6, threshold)
            and flat
            and mass[7] < threshold / 3
        ):
            quality, intervals = "m7b5", (0, 3, 6, 10)
        elif quality in ("", "7", "maj7"):
            if flat and not major:
                quality, intervals = "7", (0, 4, 7, 10)
            elif major and not flat:
                quality, intervals = "maj7", (0, 4, 7, 11)
            elif max(mass[10], mass[11]) < threshold / 5:
                quality, intervals = "", (0, 4, 7)
        elif quality in ("m", "m7"):
            if flat:
                quality, intervals = "m7", (0, 3, 7, 10)
            elif mass[10] < threshold / 5:
                quality, intervals = "m", (0, 3, 7)
    if dense and config.extensions:
        choices = {
            "": (("6", 9), ("add9", 2)),
            "m": (("m6", 9),),
            "7": (("9", 2),),
            "m7": (("m9", 2),),
            "maj7": (("maj9", 2),),
            "sus4": (("7sus4", 10),),
        }
        extension_mass = (
            config.extension_mass if config.extension_mass is not None else threshold * 1.5
        )
        extension_cells = (
            config.extension_cells if config.extension_cells is not None else config.seventh_cells
        )
        for extension, pc in choices.get(quality, ()):
            if (
                extension in config.extensions
                and extension_mass > 0
                and sustained(pc, extension_mass, extension_cells)
            ):
                quality, intervals = extension, (*intervals, pc)
                break
    result = NAMES[root] + quality
    if config.slash:
        first = bass[:steps]
        present = first.sum(axis=1) > 0
        if len(first) == steps and present.all():
            pc = int(np.argmax(first.mean(axis=0)))
            degree = (pc - root) % 12
            if (
                degree in set(intervals) - {0}
                and degree in {3, 4, 6, 7, 8, 10, 11}
                and np.all(first.argmax(axis=1) == pc)
                and np.min(first[:, pc]) >= 0.65
            ):
                result += "/" + NAMES[pc]
    return result


def apply_refined_path(
    source: Record, path: NDArray[np.int64], features: dict[str, Audio], config: NoteSettings
) -> None:
    apply_chord_path(source, path, features["chroma"])
    if not (config.seventh_mass or config.slash or config.extensions):
        return
    bounds = np.asarray(
        [
            *(t for bar in source["timeline"] for t in bar["cell_starts"]),
            source["timeline"][-1]["end"],
        ]
    )
    offsets = {
        bar["bar"]: cells.start for bar, cells in zip(source["timeline"], bar_slices(source))
    }
    names = {}
    starts = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1, len(path)]
    for start, end in itertools.pairwise(starts):
        state = int(path[start])
        if state >= len(SYMBOLS):
            continue
        symbol = refine_symbol(
            state,
            features["note_chroma"][start:end],
            features["note_bass"][start:end],
            np.diff(bounds)[start:end],
            source["steps_per_beat"],
            config,
        )
        for cell in range(start, end):
            names[cell] = symbol
    for candidate in source["ensemble_chord_candidates"]:
        cell = offsets[candidate["bar"]] + candidate["step"]
        # Leave legacy pickups and matching existing inversions alone.
        if (
            candidate.get("basis")
            != "tuning-corrected spectral chroma and bass with temporal smoothing"
        ):
            continue
        if "/" in candidate["symbol"]:
            continue
        if cell in names and names[cell] != candidate["symbol"]:
            candidate["symbol"] = names[cell]
            candidate["basis"] = "spectral chroma with admitted note evidence"
