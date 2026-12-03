"""Sustain-aware release refinement for explicitly identified synth stems."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage, signal

from .features import RATE, Audio

if TYPE_CHECKING:
    from .note_model import NoteSpan

ENVELOPE_HOP = 256
ENVELOPE_WINDOW = 2048
FFT_SIZE = 8192
# Selected on progression-2 human tuning performances, before the independent
# progression-1 release validation. This is a noise-evidence gate, not a venue classifier.
GUITAR_NOISE_CUTOFF = 0.13775268224714984
# Clean Slakh and noisy GuitarSet tuning data separate the stationary noise floor
# from a broad electric-guitar spectrum. Neither held-out split selected these values.
GUITAR_FLOOR_FLATNESS = 0.8591316307136456
GUITAR_BAND_FLOOR_RATIO = 0.0010292077020507108


def broadband_noise_ratio(power: Audio, local: Audio) -> float:
    """Measure broadband relative power in active, audibly occupied spectral frames."""
    energy = power.sum(axis=0)
    active = energy > max(float(np.max(energy)) * 0.003, 1e-12)
    band = slice(40, 186)
    band_energy = np.sum(power[band], axis=0)
    relative = np.where(
        band_energy >= 0.005 * energy,
        np.sum(np.minimum(power[band], local[band]), axis=0) / np.maximum(band_energy, 1e-12),
        0.0,
    )
    return float(np.median(relative[active])) if active.any() else 0.0


def stationary_band_evidence(power: Audio, stationary: Audio) -> tuple[float, float]:
    band = stationary[40:186]
    flatness = float(np.exp(np.mean(np.log(band + 1e-18))) / max(np.mean(band), 1e-18))
    ratio = float(band.sum() / max(float(power.sum(axis=0).mean()), 1e-12))
    return flatness, ratio


def guitar_release_input(x: Audio) -> Audio | None:
    """Return a clock-preserving noise-floor-suppressed copy only when warranted."""
    if len(x) < 1024:
        return None
    _, _, spec = signal.stft(x, fs=RATE, nperseg=1024, noverlap=768)
    power = np.abs(spec) ** 2
    local = ndimage.median_filter(power, size=(9, 1))
    if broadband_noise_ratio(power, local) <= GUITAR_NOISE_CUTOFF:
        return None
    stationary = ndimage.median_filter(np.quantile(power, 0.20, axis=1), size=9)[:, None]
    flatness, ratio = stationary_band_evidence(power, stationary)
    if flatness <= GUITAR_FLOOR_FLATNESS or ratio <= GUITAR_BAND_FLOOR_RATIO:
        return None
    gain = np.sqrt(np.clip(1 - 1.8 * stationary / np.maximum(power, 1e-12), 0.04, 1))
    _, cleaned = signal.istft(spec * gain, fs=RATE, nperseg=1024, noverlap=768)
    return np.asarray(cleaned[: len(x)])


def match_release_candidates(
    baseline: list[NoteSpan], alternate: list[NoteSpan], weight: float, duration: float
) -> list[NoteSpan]:
    """Match nearby same-pitch attacks one-to-one; preserve the admitted attacks and scores."""
    available: dict[int, list[NoteSpan]] = {}
    for note in alternate:
        available.setdefault(note.pitch, []).append(note)
    following: dict[int, float] = {}
    result = []
    for note in reversed(baseline):
        upper = following.get(note.pitch, duration)
        following[note.pitch] = note.start
        candidates = available.get(note.pitch, [])
        match = min(candidates, key=lambda n: abs(n.start - note.start), default=None)
        if match is not None and abs(match.start - note.start) <= 0.05:
            candidates.remove(match)
            end = (1 - weight) * note.end + weight * match.end
            end = min(upper, max(note.start + min(0.04, note.end - note.start), end))
            result.append(replace(note, end=end))
        else:
            result.append(note)
    return result[::-1]


def pitch_envelopes(x: Audio, pitches: set[int]) -> dict[int, Audio]:
    """Peak magnitude around the fundamental and its first two harmonics.

    Process centered STFT frames in bounded batches so long recordings do not
    allocate a full frequency-by-time spectrogram. The envelope clock is
    independent of the model's slightly different frame spacing.
    """
    if not pitches:
        return {}
    hop, window = ENVELOPE_HOP, ENVELOPE_WINDOW
    padded = np.pad(x, (window // 2, window // 2 + (-len(x) % hop)))
    count = (len(padded) - window) // hop + 1
    frequencies = np.arange(FFT_SIZE // 2 + 1) * RATE / FFT_SIZE
    bands = {}
    envelopes = {pitch: np.empty(count) for pitch in pitches}
    for pitch in pitches:
        fundamental = 440 * 2 ** ((pitch - 69) / 12)
        bands[pitch] = np.flatnonzero(
            np.any(
                [
                    np.abs(frequencies - f) <= max(12.0, 0.035 * f)
                    for f in (fundamental, 2 * fundamental, 3 * fundamental)
                ],
                axis=0,
            )
        )
    for begin in range(0, count, 128):
        end = min(begin + 128, count)
        block = padded[begin * hop : (end - 1) * hop + window]
        _, _, z = signal.stft(
            block,
            fs=RATE,
            nperseg=window,
            noverlap=window - hop,
            nfft=FFT_SIZE,
            boundary=None,
            padded=False,
        )
        magnitude = np.abs(z)
        for pitch, indices in bands.items():
            envelopes[pitch][begin:end] = np.max(magnitude[indices], axis=0)
    return envelopes


def merge_weak_reentries(
    notes: list[NoteSpan], attacks: Audio, frame_seconds: float
) -> list[NoteSpan]:
    """Bridge short interruptions only when the later entry lacks attack evidence."""
    merged: list[NoteSpan] = []
    previous: dict[int, int] = {}
    for note in notes:
        index = previous.get(note.pitch)
        if index is not None:
            prior = merged[index]
            begin = round(note.start / frame_seconds)
            nearby = attacks[max(0, begin - 4) : begin + 6, note.pitch - 21]
            if note.start - prior.end <= 0.12 and len(nearby) and float(np.max(nearby)) < 0.40:
                merged[index] = replace(prior, end=note.end)
                continue
        previous[note.pitch] = len(merged)
        merged.append(note)
    return merged


def track_releases(
    notes: list[NoteSpan],
    activity: Audio,
    envelopes: dict[int, Audio],
    frame_seconds: float,
    duration: float,
) -> list[NoteSpan]:
    """Track the last strong pitch energy, with bounded model-supported extension."""
    following: dict[int, float] = {}
    updated: list[NoteSpan] = []
    step = ENVELOPE_HOP / RATE
    for note in reversed(notes):
        stop = following.get(note.pitch, duration)
        envelope = envelopes[note.pitch]
        begin = round(note.start / step)
        old = round(note.end / step)
        cap = min(len(envelope), round(stop / step), old + round(0.5 / step))
        peak = (
            float(np.max(envelope[begin : min(old + 1, cap)])) if begin < min(old + 1, cap) else 0
        )
        end = note.end
        if peak > 0 and cap > begin:
            indices = np.arange(begin, cap)
            model_indices = np.minimum(
                len(activity) - 1, np.rint(indices * step / frame_seconds).astype(int)
            )
            strong = envelope[begin:cap] >= 0.70 * peak
            supported = (indices < old) | (activity[model_indices, note.pitch - 21] >= 0.15)
            valid = indices[strong & supported]
            if len(valid):
                end = float(valid[-1] + 1) * step
        # Never consume the next same-pitch attack or remove an admitted short note.
        end = min(stop, max(note.start + min(0.1, note.end - note.start), end))
        updated.append(replace(note, end=end))
        following[note.pitch] = note.start
    return updated[::-1]


def refine_synth_releases(
    x: Audio,
    notes: list[NoteSpan],
    activity: Audio,
    attacks: Audio,
    frame_seconds: float,
) -> list[NoteSpan]:
    notes = merge_weak_reentries(notes, attacks, frame_seconds)
    envelopes = pitch_envelopes(x, {n.pitch for n in notes})
    return track_releases(notes, activity, envelopes, frame_seconds, len(x) / RATE)
