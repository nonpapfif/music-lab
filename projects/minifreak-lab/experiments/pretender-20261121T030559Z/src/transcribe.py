"""Extract auditable note candidates and an isolated fit/holdout split from an aligned stem."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import mido
import numpy as np
import pretty_midi
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft, ndimage, signal


RATE = 22_050
HOP = 220
WINDOW = 4096
NFFT = 16_384
NOTES = np.arange(43, 91)
ORDER = np.arange(1, 9)
DT = HOP / RATE
PARTIAL_WEIGHTS = np.array([1.00, .62, .55, .36, .32, .25, .22, .18])
MIN_NOTE_SECONDS = .12
MAX_SIMULTANEOUS = 3
FIT_SPAN = 2.10
FIT_GUARD = .55
REFERENCE_NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def note_name(midi: int) -> str:
    return f"{REFERENCE_NOTES[midi % 12]}{midi // 12 - 1}"


def load_audio(path: Path) -> tuple[np.ndarray, int, int]:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio) or not np.isfinite(audio).all() or audio.shape[1] not in {1, 2}:
        raise ValueError(f"Expected finite mono or stereo audio at {path}")
    length = len(audio)
    if rate != RATE:
        common = math.gcd(rate, RATE)
        audio = signal.resample_poly(audio, RATE // common, rate // common, axis=0)
    return audio, rate, length


def stft(audio: np.ndarray, width: int = WINDOW) -> np.ndarray:
    padded = np.pad(audio, ((width // 2, width // 2), (0, 0)))
    framed = sliding_window_view(padded, width, axis=0)[::HOP]
    taper = signal.windows.hann(width, sym=False).astype(np.float32)
    framed = framed * taper
    return fft.rfft(framed, n=NFFT, axis=-1) / np.sum(taper)


def rms(x: np.ndarray, axis: int | tuple[int, ...]) -> np.ndarray:
    return np.sqrt(np.mean(np.abs(x) ** 2, axis=axis))


def partial_sampling(notes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centers = 440 * (2.0 ** ((notes - 69) / 12))[:, None] * ORDER
    bin_frequencies = fft.rfftfreq(NFFT, 1 / RATE)
    repeated = np.broadcast_to(bin_frequencies, (*centers.shape, len(bin_frequencies)))
    cents = np.abs(1200 * np.log2(np.maximum(repeated, .01) / centers[:, :, None]))
    near = (cents <= 28) | (np.abs(repeated - centers[:, :, None]) <= 1.45)
    lf = np.argmax(near, axis=-1)
    rt = near.shape[-1] - 1 - np.argmax(near[..., ::-1], axis=-1)
    return centers, lf, rt


def pick_partials(
    target: np.ndarray,
    masked: np.ndarray,
    retained: np.ndarray,
    notes: np.ndarray,
    width: int = WINDOW,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    centers, lows, highs = partial_sampling(notes)
    shape = (len(target), len(notes), len(ORDER))
    peaks = np.zeros(shape)
    raw_peaks = np.zeros(shape)
    cent_error = np.zeros(shape)
    retentions = np.ones(shape)
    frames = np.arange(len(target))
    freq_per_bin = RATE / NFFT
    floor_lo = np.interp(centers, [50, 170, 400, 2500, 8000], [14, 23, 36, 145, 340])
    floor_hi = np.maximum(floor_lo * 1.6, 26)
    for note_idx, partial_idx in np.ndindex(centers.shape):
        left = lows[note_idx, partial_idx]
        right = highs[note_idx, partial_idx]
        center = centers[note_idx, partial_idx]
        if left == 0 or center >= .45 * RATE:
            continue
        center_idx = round(center / freq_per_bin)
        backdrop = round(floor_lo[note_idx, partial_idx] / freq_per_bin)
        outer = round(floor_hi[note_idx, partial_idx] / freq_per_bin)
        lo_band = slice(max(center_idx - outer, 1), max(center_idx - backdrop, 2))
        hi_band = slice(center_idx + backdrop, center_idx + outer + 1)
        floor = np.minimum(
            np.median(masked[:, lo_band], axis=-1),
            np.median(masked[:, hi_band], axis=-1),
        )
        peak_bins = left + np.argmax(masked[:, left:right + 1], axis=-1)
        peak_amp = masked[frames, peak_bins]
        log_l = np.log(np.maximum(masked[frames, peak_bins - 1], 1e-12))
        log_c = np.log(np.maximum(peak_amp, 1e-12))
        log_r = np.log(np.maximum(masked[frames, peak_bins + 1], 1e-12))
        curvature = log_l - 2 * log_c + log_r
        offset = .5 * (log_l - log_r) / np.minimum(curvature, -1e-8)
        offset = np.clip(offset, -.5, .5)
        freq = (peak_bins + offset) * freq_per_bin
        pitch_error = 1200 * np.log2(freq / center)
        peak_resolution = 1200 * np.log2(1 + 1.5 * RATE / width / center)
        exclusion = np.maximum(42, np.minimum(110, peak_resolution))
        alignment = np.exp(-.5 * (np.abs(pitch_error) / exclusion) ** 2)
        centered = (peak_amp >= masked[frames, peak_bins - 1]) & (
            peak_amp >= masked[frames, peak_bins + 1]
        )
        peaks[:, note_idx, partial_idx] = np.maximum(peak_amp - 1.45 * floor, 0) * (
            alignment * np.where(centered, 1., .36)
        )
        raw_peaks[:, note_idx, partial_idx] = target[frames, peak_bins]
        cent_error[:, note_idx, partial_idx] = pitch_error
        retentions[:, note_idx, partial_idx] = retained[frames, peak_bins]
    return peaks, raw_peaks, cent_error, retentions


def suppress_correlated(
    target_fft: np.ndarray, side_paths: list[tuple[str, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    base = rms(target_fft, axis=1)
    target_power = base ** 2
    retained = np.ones_like(base)
    measures = {}
    for name, audio in side_paths:
        side_fft = stft(audio)
        if side_fft.shape[1] != target_fft.shape[1]:
            side_fft = np.repeat(side_fft.mean(axis=1, keepdims=True), target_fft.shape[1], axis=1)
        region = (11, 1)
        side_power = rms(side_fft, axis=1) ** 2
        mean_cross = np.mean(target_fft * side_fft.conjugate(), axis=1)
        mean_cross = ndimage.uniform_filter(mean_cross.real, size=region) + 1j * (
            ndimage.uniform_filter(mean_cross.imag, size=region)
        )
        denom = ndimage.uniform_filter(target_power, size=region) * (
            ndimage.uniform_filter(side_power, size=region)
        )
        coherence = np.clip(np.abs(mean_cross) ** 2 / np.maximum(denom, 1e-22), 0, 1)
        side_relative = np.sqrt(side_power / np.maximum(target_power, 1e-16))
        side_reliability = np.clip((side_relative - .55) / 1.7, 0, 1)
        matched = np.clip((coherence - .72) / .26, 0, 1) * side_reliability
        retained = np.minimum(retained, 1 - .80 * matched)
        measures[name] = round(
            float(np.sum(target_power * matched) / max(np.sum(target_power), 1e-20)), 5
        )
    return base * retained, retained, measures


def fundamental_evidence(parts: np.ndarray) -> np.ndarray:
    fundamental = parts[..., 0]
    high_odd = np.max(parts[..., [2, 4, 6]], axis=-1)
    other = np.max(parts[..., 1:], axis=-1)
    strength = np.sqrt(parts) @ PARTIAL_WEIGHTS
    identity = np.maximum(fundamental, 1.35 * high_odd)
    identity_weight = np.clip(identity / np.maximum(.35 * other, 1e-10), 0, 1)
    return strength * identity_weight * (0.64 + 0.36 * np.sqrt(np.clip(
        fundamental / np.maximum(.30 * other, 1e-10), 0, 1
    )))


def suppress_harmonic_duplicates(
    parts: np.ndarray,
    salience: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    fundamentals = 440 * (2.0 ** ((NOTES - 69) / 12))
    partial_freqs = fundamentals[:, None] * ORDER
    interval = np.abs(1200 * np.log2(
        partial_freqs[:, None, :, None] / partial_freqs[None, :, None, :]
    ))
    collision = np.any(interval < 44, axis=-1)
    independent = np.ones((len(parts), len(NOTES)), dtype=np.float32)
    remaining = salience.copy()
    selected = np.zeros_like(salience)
    frames = np.arange(len(salience))
    for voice in range(MAX_SIMULTANEOUS):
        strongest = np.argmax(remaining, axis=1)
        current = remaining[frames, strongest]
        if voice:
            current = np.where(current >= .39 * np.max(selected, axis=1), current, 0)
        selected[frames, strongest] = np.maximum(selected[frames, strongest], current)
        common = collision[:, strongest, :].transpose(1, 0, 2)
        distinctive = np.sum(parts * ~common * PARTIAL_WEIGHTS, axis=-1)
        total = np.sum(parts * PARTIAL_WEIGHTS, axis=-1)
        new_ratio = np.clip(distinctive / np.maximum(total, 1e-10), 0, 1)
        independent = np.where(current[:, None] > 0, independent * new_ratio, independent)
        attenuation = np.sqrt(independent) * (independent >= .23)
        remaining = salience * attenuation
        remaining[frames, strongest] = 0
    return selected, independent


def segments(active: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(active.astype(np.int8), prepend=0, append=0))
    return [(int(i), int(j)) for i, j in edges.reshape(-1, 2)]


def rounded(value: float) -> float:
    return round(float(value), 5)


def dominant_pitch(parts: np.ndarray, cents: np.ndarray) -> float:
    good = np.isfinite(cents) & (np.abs(cents) < 34)
    weights = parts * PARTIAL_WEIGHTS * good
    if np.sum(weights) == 0:
        return 0.
    return float(np.sum(cents * weights) / np.sum(weights))


def event_candidates(
    parts: np.ndarray, cent_error: np.ndarray, retained: np.ndarray, duration: float,
) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray]:
    salience = fundamental_evidence(parts)
    salience = ndimage.median_filter(salience, size=(5, 1))
    selected, _ = suppress_harmonic_duplicates(parts, salience)
    selected = ndimage.maximum_filter1d(selected, size=3, axis=0)
    dynamic_floor = np.maximum(
        .115 * np.quantile(np.max(salience, axis=1), .94),
        .26 * np.max(salience, axis=1),
    )
    guesses = selected > dynamic_floor[:, None]
    events = []
    discarded = 0
    side_rejected = []
    for col, midi_value in enumerate(NOTES):
        midi = int(midi_value)
        track = ndimage.binary_closing(guesses[:, col], structure=np.ones(5))
        track[:2] |= guesses[:2, col]
        track[-2:] |= guesses[-2:, col]
        for start, end in segments(track):
            if (end - start) * DT < MIN_NOTE_SECONDS:
                continue
            mid_start = start + (end - start) // 5
            mid_end = end - (end - start) // 5
            middle = slice(mid_start, mid_end)
            peak = float(np.median(selected[middle, col]))
            if peak <= 0:
                continue
            evidence = parts[middle, col, :]
            bit_power = np.sum(evidence * PARTIAL_WEIGHTS)
            if bit_power <= 1e-9:
                continue
            odd_identity = float(np.sum(evidence[:, [0, 2, 4, 6]]) / np.sum(evidence))
            average_retention = float(
                np.sum(evidence * PARTIAL_WEIGHTS * retained[middle, col]) / bit_power
            )
            fundamental_share = float(np.sum(evidence[:, 0]) / np.sum(evidence))
            alternatives = []
            for other_col in (col - 12, col + 12):
                if not 0 <= other_col < len(NOTES):
                    continue
                ratio = np.median(salience[middle, other_col]) / peak
                if ratio >= .21:
                    alternatives.append({
                        "midi": int(NOTES[other_col]),
                        "name": note_name(int(NOTES[other_col])),
                        "salience_ratio": rounded(ratio),
                    })
            alternate_strength = max((a["salience_ratio"] for a in alternatives), default=0.)
            f0_cents = dominant_pitch(evidence, cent_error[middle, col])
            regularity = float(np.mean(guesses[middle, col]))
            local = peak / max(float(np.median(dynamic_floor[middle])), 1e-10)
            confidence = (
                .20 * np.clip(local / 2, 0, 1)
                + .18 * np.clip((end - start) * DT / .22, 0, 1)
                + .22 * min(odd_identity / .55, 1)
                + .12 * regularity
                + .15 * average_retention
                + .13 * (1 - np.clip((alternate_strength - .38) / .75, 0, 1))
            )
            if average_retention < .36:
                side_rejected.append({
                    "onset_s": rounded(start * DT),
                    "offset_s": rounded(min(duration, end * DT)),
                    "midi": midi,
                    "cross_stem_retention": rounded(average_retention),
                })
                continue
            if confidence < .58 or (fundamental_share < .13 and odd_identity < .29):
                discarded += 1
                continue
            events.append({
                "onset_s": rounded(max(0., (start + 1) * DT)),
                "offset_s": rounded(min(duration, (end - 1) * DT)),
                "midi": midi,
                "note": note_name(midi),
                "f0_hz": rounded(440 * 2 ** ((midi - 69 + f0_cents / 100) / 12)),
                "f0_cents_from_midi": rounded(f0_cents),
                "confidence": rounded(confidence),
                "fundamental_share": rounded(fundamental_share),
                "odd_partial_share": rounded(odd_identity),
                "cross_stem_retention": rounded(average_retention),
                "octave_alternatives": alternatives,
                "salience": rounded(peak),
            })
    events.sort(key=lambda x: (x["onset_s"], x["midi"]))
    salience_reference = (
        max(float(np.quantile([e["salience"] for e in events], .87)), 1e-6) if events else 1
    )
    for index, event in enumerate(events):
        event["id"] = f"n{index + 1:03d}"
        event["velocity"] = int(np.clip(round(
            75 + 15 * np.log2(max(event["salience"] / salience_reference, .40))
        ), 55, 90))
    return events, {
        "insufficient_pitch_evidence_count": discarded,
        "side_associated_candidates_rejected_count": len(side_rejected),
        "side_associated_candidates_rejected": side_rejected,
    }, salience


def refine_timings(events: list[dict[str, Any]], audio: np.ndarray) -> None:
    if not events:
        return
    short_spectrum = rms(stft(audio, 2048), axis=1)
    fft_freq = fft.rfftfreq(NFFT, 1 / RATE)
    partials = np.array([event["f0_hz"] for event in events])[:, None] * ORDER
    frequency_bins = np.minimum(np.searchsorted(fft_freq, partials), len(fft_freq) - 1)
    weights = PARTIAL_WEIGHTS * (partials < .45 * RATE)
    short_evidence = np.sum(np.take(short_spectrum, frequency_bins, axis=1) * weights, axis=-1)
    for index, event in enumerate(events):
        f0 = event["f0_hz"]
        if f0 < 130:
            continue
        track = short_evidence[:, index]
        on = round(event["onset_s"] / DT)
        off = round(event["offset_s"] / DT)
        search = 5
        middle = track[min(on + 2, off - 1):max(off - 1, on + 3)]
        floor = max(float(np.median(middle)), 1e-9)
        if on > search:
            early = max(on - search, 0)
            late = min(on + search + 1, off - 6)
            if late > early:
                envelope = track[early:late]
                strong = np.flatnonzero(envelope >= .48 * floor)
                if len(strong) and envelope[0] < .36 * floor:
                    on = early + int(strong[0])
        if off < len(track) - search:
            early = max(off - search, on + 6)
            late = min(off + search + 1, len(track))
            if late > early:
                envelope = track[early:late]
                low = np.flatnonzero(envelope < .34 * floor)
                if len(low) and envelope[-1] < .30 * floor:
                    off = early + int(low[0])
        if (off - on) * DT >= .08:
            event["onset_s"] = rounded(on * DT)
            event["offset_s"] = rounded(off * DT)
    events.sort(key=lambda x: (x["onset_s"], x["midi"]))
    previous_by_pitch = {}
    for event in events:
        previous = previous_by_pitch.get(event["midi"])
        if previous is not None and previous["offset_s"] > event["onset_s"]:
            midpoint = rounded((previous["offset_s"] + event["onset_s"]) / 2)
            previous["offset_s"] = midpoint
            event["onset_s"] = midpoint
        previous_by_pitch[event["midi"]] = event


def source_tempo(audio: np.ndarray) -> dict[str, Any]:
    mono = np.mean(audio, axis=1)
    _, _, z = signal.stft(
        mono, RATE, nperseg=1024, noverlap=804, boundary=None, padded=False
    )
    mag = np.log1p(np.abs(z) * 450)
    split = np.array_split(mag, 5, axis=0)
    flux = np.mean(
        [np.mean(np.maximum(np.diff(band, axis=1), 0), axis=0) for band in split], axis=0
    )
    flux = flux - ndimage.median_filter(flux, size=41, mode="nearest")
    flux = np.maximum(flux, 0)
    corr = signal.correlate(flux - np.mean(flux), flux - np.mean(flux), mode="full")
    corr = corr[len(flux) - 1:]
    if corr[0] <= 1e-12:
        return {"status": "unresolved", "bpm": None, "candidates": []}
    corr /= corr[0]
    lags = np.arange(round(60 / (190 * DT)), round(60 / (60 * DT)) + 1)
    peaks, _ = signal.find_peaks(corr)
    indices = sorted(set(peaks).intersection(lags), key=lambda i: corr[i], reverse=True)[:4]
    candidates = []
    for lag in indices:
        a, b, c = corr[lag - 1:lag + 2]
        fractional = .5 * (a - c) / min(a - 2 * b + c, -1e-12)
        candidates.append({
            "bpm": round(60 / ((lag + np.clip(fractional, -.5, .5)) * DT), 2),
            "periodicity": rounded(b),
        })
    primary = candidates[0] if candidates else {"bpm": None, "periodicity": 0}
    strong = primary["periodicity"] >= .32
    return {
        "status": "measured_onset_periodicity" if strong else "unresolved",
        "bpm": primary["bpm"] if strong else None,
        "candidates": candidates,
        "method": "multiband positive spectral flux autocorrelation; half/double tempo possible",
    }


def make_windows(events: list[dict[str, Any]], duration: float) -> dict[str, list[dict[str, Any]]]:
    options = []
    for start in np.arange(0, max(0, duration - FIT_SPAN + .001), .15):
        end = start + FIT_SPAN
        included = [
            e for e in events if e["onset_s"] >= start + .06 and e["offset_s"] <= end - .04
        ]
        if len(included) < 2 or len({e["midi"] for e in included}) < 2:
            continue
        touching = [e for e in events if e["onset_s"] < end and e["offset_s"] > start]
        total_s = sum(e["offset_s"] - e["onset_s"] for e in included)
        if total_s < .30:
            continue
        confidence = sum(e["confidence"] for e in included) / len(included)
        clean = sum(e["cross_stem_retention"] for e in included) / len(included)
        quality = confidence + .20 * clean + .15 * min(total_s, 1.5) - (
            .10 * (len(touching) - len(included))
        )
        options.append((quality, start, end, included, touching))
    if not options:
        return {"fit": [], "holdout": []}
    chosen = []
    for goal in ("fit", "holdout", "fit", "holdout"):
        best = None
        best_score = -float("inf")
        used_pitches = {e["midi"] for item in chosen for e in item[4]}
        used_signatures = set()
        for item in chosen:
            used_signatures.add(tuple(e["midi"] for e in item[4]))
        for quality, start, end, items, touching in options:
            if any(start < item[3] + FIT_GUARD and end > item[2] - FIT_GUARD for item in chosen):
                continue
            if tuple(e["midi"] for e in items) in used_signatures:
                continue
            if any({e["id"] for e in touching} & {e["id"] for e in item[5]} for item in chosen):
                continue
            variety = len({e["midi"] for e in items} - used_pitches) / max(len(items), 1)
            score = quality + .15 * variety
            if score > best_score + 1e-9:
                best_score = score
                best = (goal, quality, start, end, items, touching)
        if best is None:
            break
        chosen.append(best)
    counts = {"fit": 0, "holdout": 0}
    result: dict[str, list[dict[str, Any]]] = {"fit": [], "holdout": []}
    for goal, quality, start, end, items, touching in sorted(chosen, key=lambda x: x[2]):
        counts[goal] += 1
        result[goal].append({
            "id": f"{goal}-{counts[goal]}",
            "start_s": rounded(start),
            "end_s": rounded(end),
            "event_ids": [item["id"] for item in items],
            "selection_score": rounded(quality),
            "partial_event_count": len(touching) - len(items),
        })
    return result


def write_midi(
    path: Path, events: list[dict[str, Any]], duration: float, measured_bpm: float | None,
) -> dict[str, Any]:
    tempo = mido.bpm2tempo(measured_bpm or 120)
    midi = mido.MidiFile(type=0, ticks_per_beat=960)
    track = midi.add_track("Synth note candidates")
    track.append(mido.MetaMessage("set_tempo", tempo=tempo))
    ticks_per_second = 960 * 1_000_000 / tempo
    messages = []
    for event in events:
        start = round(event["onset_s"] * ticks_per_second)
        finish = round(event["offset_s"] * ticks_per_second)
        messages += [
            (start, 1, event["midi"], event["velocity"]),
            (finish, 0, event["midi"], 0),
        ]
    prior = 0
    for tick, is_on, note, velocity in sorted(messages):
        kind = "note_on" if is_on else "note_off"
        track.append(mido.Message(kind, channel=0, note=note, velocity=velocity, time=tick - prior))
        prior = tick
    track.append(mido.MetaMessage("end_of_track", time=max(0, round(
        duration * ticks_per_second
    ) - prior)))
    midi.save(path)
    decoded = sorted(
        (n.pitch, n.start, n.end, n.velocity)
        for instrument in pretty_midi.PrettyMIDI(str(path)).instruments
        for n in instrument.notes
    )
    expected = sorted(
        (e["midi"], e["onset_s"], e["offset_s"], e["velocity"]) for e in events
    )
    if len(decoded) != len(expected):
        raise ValueError(f"Independent MIDI parsing found {len(decoded)} instead of {len(expected)}")
    worst_error = 0.
    for got, want in zip(decoded, expected, strict=True):
        if (got[0], got[3]) != (want[0], want[3]):
            raise ValueError(f"Independent MIDI parsing disagrees on note or velocity: {got}, {want}")
        error = max(abs(got[1] - want[1]), abs(got[2] - want[2]))
        worst_error = max(worst_error, error)
    if worst_error > 1 / ticks_per_second:
        raise ValueError(f"Independent MIDI parsing disagrees on timing: {worst_error}")
    return {
        "decoder": "pretty_midi",
        "decoded_event_count": len(decoded),
        "max_timing_error_s": rounded(worst_error),
        "midi_channel_one_based": 1,
        "encoded_tempo_bpm": measured_bpm or 120,
        "tempo_basis": "source onset periodicity" if measured_bpm else "timebase convention",
    }


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def peak_polyphony(events: list[dict[str, Any]]) -> int:
    edges = [(e["onset_s"], 1) for e in events] + [(e["offset_s"], -1) for e in events]
    active = 0
    peak = 0
    for _, change in sorted(edges):
        active += change
        peak = max(active, peak)
    return peak


def clip_alignment(source: np.ndarray, target: np.ndarray) -> dict[str, float | int]:
    mix = source.mean(axis=1)
    stem = target.mean(axis=1)
    stride = 4
    mix = mix[::stride]
    stem = stem[::stride]
    correlation = signal.correlate(mix, stem, mode="full", method="fft")
    midpoint = len(stem) - 1
    max_lag = round(.10 * RATE / stride)
    region = correlation[midpoint - max_lag:midpoint + max_lag + 1]
    best = int(np.argmax(region))
    denom = max(float(np.linalg.norm(mix) * np.linalg.norm(stem)), 1e-9)
    return {
        "peak_correlation": rounded(region[best] / denom),
        "peak_lag_analysis_samples": (best - max_lag) * stride,
        "peak_lag_s": rounded((best - max_lag) * stride / RATE),
    }


def write_split(
    staged: Path, output: Path, name: str, split: str, common: dict[str, Any],
    events: list[dict[str, Any]], windows: list[dict[str, Any]], target_audio: np.ndarray,
) -> None:
    ids = {event_id for window in windows for event_id in window["event_ids"]}
    assets = staged / f"{name}-audio"
    assets.mkdir()
    clip = np.zeros_like(target_audio)
    sr = common["sample_rate"]
    for window in windows:
        first = round(window["start_s"] * sr)
        last = round(window["end_s"] * sr)
        clip[first:last] = target_audio[first:last]
    wav = assets / "target.wav"
    sf.write(wav, clip, sr, subtype="FLOAT")
    split_common = {
        **common,
        "target_wav": str((output / assets.name / wav.name).resolve()),
        "target_sha256": sha256(wav),
    }
    write_json(staged / f"{name}.json", {
        **split_common,
        "split": split,
        "windows": windows,
        "events": [e for e in events if e["id"] in ids],
    })


def publish(staged: Path, output: Path) -> None:
    names = (
        "performance.json", "windows.json", "target.mid", "heldout-audio/target.wav",
        "fit-audio/target.wav", "heldout.json", "fit.json",
    )
    for name in names:
        path = output / name
        path.parent.mkdir(exist_ok=True)
        (staged / name).replace(path)


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    target, orig_rate, orig_length = load_audio(args.target)
    mix, _, _ = load_audio(args.mix)
    if target.shape != mix.shape:
        raise ValueError("Target and source must have equal sample counts and channel counts")
    duration = orig_length / orig_rate
    aligned_sides = []
    file_diagnostics = {}
    for specifier in args.side:
        name, path_text = specifier.split("=", 1)
        path = Path(path_text)
        audio, _, _ = load_audio(path)
        if len(audio) != len(target):
            raise ValueError(f"Side stem {path} does not match target length")
        aligned_sides.append((name, audio))
        file_diagnostics[name] = {"file": str(path.resolve()), "sha256": sha256(path)}
    if not aligned_sides:
        aligned_sides.append(("source_minus_target", mix - target))
    target_fft = stft(target)
    magnitudes = rms(target_fft, axis=1)
    masked, retentions, contaminations = suppress_correlated(target_fft, aligned_sides)
    parts, _, cents, retentions = pick_partials(magnitudes, masked, retentions, NOTES)
    events, details, salience = event_candidates(parts, cents, retentions, duration)
    refine_timings(events, target)
    tempo = source_tempo(mix)
    windows = make_windows(events, duration)
    if not windows["fit"] or not windows["holdout"]:
        raise ValueError(
            f"Found {len(events)} note candidates but no disjoint fit and holdout windows"
        )
    for fit in windows["fit"]:
        for heldout in windows["holdout"]:
            if (
                set(fit["event_ids"]) & set(heldout["event_ids"])
                or (fit["start_s"] < heldout["end_s"] and fit["end_s"] > heldout["start_s"])
            ):
                raise ValueError("Fit and holdout windows overlap")
    common = {
        "schema_version": 1,
        "time_origin": "clip_relative_seconds",
        "source_origin_seconds": args.origin,
        "duration_s": duration,
        "sample_rate": orig_rate,
        "target_wav": str(args.target.resolve()),
        "target_sha256": sha256(args.target),
    }
    diagnostics = {
        **details,
        "status": "automatic_note_candidates",
        "mix_file": str(args.mix.resolve()),
        "mix_sha256": sha256(args.mix),
        "sample_aligned_length": len(target),
        "analysis_rate": RATE,
        "analysis_hop_s": rounded(DT),
        "analysis_window_s": rounded(WINDOW / RATE),
        "target_mix_alignment": clip_alignment(mix, target),
        "target_to_mix_rms_db": rounded(20 * np.log10(max(float(rms(target, (0, 1))), 1e-12)
            / max(float(rms(mix, (0, 1))), 1e-12))),
        "cross_stem_energy_association": contaminations,
        "side_inputs": file_diagnostics,
        "high_salience_midi": [
            int(NOTES[i]) for i in np.argsort(np.sum(salience, axis=0))[-10:][::-1]
        ],
        "event_count": len(events),
        "note_range": [note_name(min(e["midi"] for e in events)),
                       note_name(max(e["midi"] for e in events))] if events else [],
        "peak_candidate_polyphony": peak_polyphony(events),
        "confidence_type": "spectral evidence heuristic, uncalibrated",
        "tempo": tempo,
        "selection_rule": (
            "Select .15-second grid windows of 2.10 seconds using only complete notes, "
            "quality, target retention, active time and pitch diversity. Alternate between "
            "fit and holdout. Require .55 seconds of spacing and distinct note sequences."
        ),
    }
    native_target, native_rate = sf.read(args.target, dtype="float32", always_2d=True)
    if native_rate != orig_rate or len(native_target) != orig_length:
        raise ValueError("The target input changed during analysis")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".transcription-", dir=args.output) as temp:
        staged = Path(temp)
        diagnostics["midi_validation"] = write_midi(
            staged / "target.mid", events, duration, tempo["bpm"]
        )
        performance = {**common, "events": events, "windows": windows, "diagnostics": diagnostics}
        write_json(staged / "performance.json", performance)
        write_json(staged / "windows.json", {**common, "windows": windows})
        for split, chosen in windows.items():
            name = "heldout" if split == "holdout" else split
            write_split(staged, args.output, name, split, common, events, chosen, native_target)
        publish(staged, args.output)
    return performance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--mix", type=Path)
    parser.add_argument("--side", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--origin", type=float, default=209.)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.run_dir:
        root = args.run_dir.resolve()
        args.target = args.target or root / "source/synth209-229.wav"
        args.mix = args.mix or root / "source/mv209-229.flac"
        args.output = args.output or root / "performance"
        if not args.side:
            for name in ("piano", "guitar", "vocals"):
                path = root / f"diagnostic/{name}209-229.wav"
                if path.is_file():
                    args.side.append(f"{name}={path}")
    if args.target is None or args.mix is None or args.output is None:
        parser.error("Use --run-dir or provide --target, --mix and --output")
    result = analyze(args)
    print(json.dumps(result["diagnostics"], indent=2))


if __name__ == "__main__":
    main()
