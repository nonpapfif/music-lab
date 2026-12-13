"""Estimate a beat grid from spectral flux and local onset alignment."""

import math
from itertools import pairwise
from typing import Any

import numpy as np
from scipy import signal

from .clock_features import HOP, RATE, Audio, _onsets
from .meter_map import subdivision_phase, validate_meter_map


def _fractional_lag(ac: Audio, k: int) -> float:
    curvature = ac[k - 1] - 2 * ac[k] + ac[k + 1]
    delta = (ac[k - 1] - ac[k + 1]) / (2 * curvature) if curvature < 0 else 0.0
    return k + float(np.clip(delta, -0.5, 0.5))


def _grid(
    x: Audio, bpm: float | None, meter: int, first_downbeat: float | None
) -> tuple[float, list[float], list[dict[str, float]], str, dict[str, Any]]:
    env = _onsets(x)
    centered = env - env.mean()
    ac = signal.correlate(centered, centered, method="fft", mode="full")[len(env) - 1 :]
    lags = signal.find_peaks(ac)[0]
    peaks = sorted(
        (int(i) for i in lags if 55 <= 60 * RATE / HOP / i <= 300 and ac[i] > 0),
        key=lambda i: -ac[i],
    )
    # A strong half-time pulse can coexist with a faster beat and its eighths.
    # Require both subdivisions to recur before choosing the faster reading.
    selected = peaks[0] if peaks else 0
    if selected and len(x) >= HOP:
        low = signal.sosfilt(signal.butter(3, 220, fs=RATE, output="sos"), x)
        levels = np.sqrt(np.mean(low[: len(low) // HOP * HOP].reshape(-1, HOP) ** 2, axis=1))
        levels -= levels.mean()
        bass_ac = signal.correlate(levels, levels, method="fft")[len(levels) - 1 :]
        bass_ac /= max(float(bass_ac[0]), 1e-12)

        def bass_pulse(lag: int) -> float:
            return float(max(bass_ac[max(1, lag - 1) : lag + 2]))

        double = next((i for i in peaks if abs(2 * i - selected) <= 2), None)
        half = next((i for i in peaks if abs(i - 2 * selected) <= 2), None)
        quarter = round(selected / 4)
        if (
            half
            and bass_pulse(half) > max(0.4, 1.65 * bass_pulse(selected))
            and ac[half] >= 0.82 * ac[selected]
        ):
            selected = half
        elif (
            double
            and ac[double] >= 0.72 * ac[selected]
            and max(ac[max(1, quarter - 1) : quarter + 2]) >= 0.52 * ac[selected]
            and (
                bass_pulse(double) > bass_pulse(selected)
                or (bass_pulse(double) > 0.60 and bass_pulse(quarter) < 0.55 * bass_pulse(double))
            )
        ):
            selected = double
    ranked = [selected, *(i for i in peaks if i != selected)] if selected else []
    candidates = []
    steady = False
    for lag in ranked[:5]:
        lag_estimate = _fractional_lag(ac, lag)
        if lag == selected:
            # Longer repeated intervals improve the period estimate and distinguish
            # a stable clock from a performance requiring local beat tracking.
            for multiple in (8, 16, 32, 64):
                center = lag_estimate * multiple
                radius = max(2, round(center * 0.008))
                lo, hi = round(center) - radius, round(center) + radius + 1
                if lo < 1 or hi >= min(len(ac) - 1, len(env) // 4):
                    break
                k = lo + int(np.argmax(ac[lo:hi]))
                if ac[k] < max(0.15 * ac[0], 0.42 * ac[lag]) or k in (lo, hi - 1):
                    break
                lag_estimate = _fractional_lag(ac, k) / multiple
                steady = multiple >= 16
        candidates.append(
            {
                "bpm": round(60 * RATE / HOP / lag_estimate, 3),
                "correlation": round(float(ac[lag] / max(ac[0], 1e-12)), 3),
            }
        )
    reliable = bool(candidates and candidates[0]["correlation"] > 0.17)
    tempo = bpm or (candidates[0]["bpm"] if reliable else 120.0)
    spacing = 60 / tempo
    seconds = len(x) / RATE
    downbeat = downbeat_candidate(x, env, spacing, meter, first_downbeat)
    times = [downbeat["seconds"]]
    while times[-1] + spacing < seconds - 0.02:
        prediction = times[-1] + spacing
        if reliable and not steady and bpm is None:
            lo = max(0, int((prediction - spacing * 0.12) * RATE / HOP))
            hi = min(len(env), int((prediction + spacing * 0.12) * RATE / HOP) + 1)
            if hi > lo and np.max(env[lo:hi]) > np.percentile(env[lo:hi], 50) * 1.5:
                observed = (lo + np.argmax(env[lo:hi])) * HOP / RATE
                prediction += 0.65 * (observed - prediction)
                spacing = 0.90 * spacing + 0.10 * (prediction - times[-1])
        if prediction >= seconds - 0.005:
            break
        times.append(float(prediction))
    return (
        tempo,
        times,
        candidates,
        ("user" if bpm else "onset" if reliable else "fallback"),
        downbeat,
    )


def downbeat_candidate(
    x: Audio, flux: Audio, spacing: float, meter: int, override: float | None
) -> dict[str, Any]:
    seconds = len(x) / RATE
    if override is not None and (not np.isfinite(override) or not 0 <= override < seconds):
        raise ValueError("first_downbeat must be a finite source timestamp before the end")
    block = max(1, round(RATE * 0.005))
    frames = np.pad(x, (0, (-len(x)) % block)).reshape(-1, block)
    level = np.sqrt(np.mean(frames**2, axis=1))
    active = np.flatnonzero(level > max(0.0006, 0.015 * float(np.max(level))))
    first = float(active[0] * block / RATE) if len(active) else 0.0
    first = 0.0 if first < 0.03 else first
    anchor = first
    peaks = signal.find_peaks(flux, distance=max(1, round(0.12 * spacing * RATE / HOP)))[0]
    peaks = peaks[
        (peaks * HOP / RATE < first + min(18, spacing * 32)) & (flux[peaks] > np.max(flux) * 0.09)
    ]
    if len(peaks) >= 5:
        # Fold onset times into a beat. A half-beat pickup may precede that phase.
        times = peaks * HOP / RATE + 0.008
        phase = np.mod(times - first, spacing)
        offsets = np.linspace(0, spacing, 96, endpoint=False)
        dist = abs((phase[:, None] - offsets[None, :] + spacing / 2) % spacing - spacing / 2)
        votes = np.sum(
            np.minimum(flux[peaks], np.median(flux[peaks]) * 1.8)[:, None]
            * np.exp(-0.5 * (dist / (spacing * 0.075)) ** 2),
            axis=0,
        )
        delta = float(offsets[int(np.argmax(votes))])
        if min(delta, spacing - delta) > 0.095 * spacing:
            anchor += delta
    times = np.arange(anchor, seconds, spacing)[: meter * 12]
    accent: list[float] = []
    for t in times:
        i = round(t * RATE / HOP)
        flux_slice = flux[max(0, i - 3) : i + 5]
        clip = x[round(t * RATE) : round((t + 0.11) * RATE)]
        if len(clip) < 32 or not len(flux_slice):
            accent.append(0.0)
            continue
        freq = np.fft.rfftfreq(len(clip), 1 / RATE)
        spectrum = abs(np.fft.rfft(clip * np.hanning(len(clip)))) ** 2
        low = np.sqrt(float(np.sum(spectrum[freq < 160]))) / len(clip)
        accent.append(float(np.max(flux_slice)) + 3 * low)
    candidates = [(i, float(np.median(accent[i::meter]))) for i in range(min(meter, len(accent)))]
    ordered = sorted(candidates, key=lambda item: -item[1])
    contrast = (
        (ordered[0][1] - ordered[1][1]) / max(1e-6, ordered[0][1]) if len(ordered) > 1 else 0.0
    )
    reliable = len(accent) >= meter * 3 and contrast >= 0.30
    index = ordered[0][0] if reliable else 0
    chosen = min(anchor + index * spacing, seconds - 1 / RATE)
    opening_attack = False
    if not reliable and first > 0 and len(peaks) >= 5:
        earliest = int(peaks[0])
        attack = earliest * HOP / RATE + 0.008
        if first <= attack <= first + 0.25 * spacing and flux[earliest] >= np.median(flux[peaks]):
            chosen = min(attack, seconds - 1 / RATE)
            opening_attack = True
    return {
        "seconds": float(override if override is not None else chosen),
        "first_activity_seconds": round(first, 5),
        "method": "user"
        if override is not None
        else "repeated_meter_accents"
        if reliable
        else "opening_attack_candidate"
        if opening_attack
        else "onset_phase_candidate"
        if len(active)
        else "silence_default",
        "confidence": 1.0
        if override is not None
        else round(min(0.9, 0.4 + contrast * 0.5), 3)
        if reliable
        else 0.25
        if len(active)
        else 0.0,
        "uncertain": override is None and not reliable,
        "candidates": [
            {"seconds": round(anchor + i * spacing, 5), "median_accent": round(strength, 4)}
            for i, strength in ordered
        ],
    }


def _prefix_grid(start: float, end: float, step: float) -> list[float]:
    points = np.arange(end - step, start + 0.00001, -step)
    return [float(start), *map(float, points[::-1])]


def source_timeline(
    x: Audio,
    beats: list[float],
    tempo: float,
    meter: int,
    info: dict[str, Any],
    steps_per_beat: int = 2,
    meter_map: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    spacing = 60 / tempo
    seconds = len(x) / RATE
    validate_meter_map(meter_map, steps_per_beat)
    mapping = meter_map or {}
    changes = {row["measure"]: row["beats"] for row in mapping.get("changes", [])}
    meter = changes.get(1, meter)
    ratio = mapping.get("swing", 0.5)
    declared_beats = "beat_times" in mapping

    def metadata() -> dict[str, Any]:
        return {
            **({"beats_per_bar": meter} if changes else {}),
            **({"swing": ratio} if ratio > 0.5 else {}),
            **({"beat_clock": "declared"} if declared_beats else {}),
        }

    anchor = beats[0]
    timeline: list[dict[str, Any]] = []
    pickup = info.get("observed_pickup_beats")
    if anchor > 0 and pickup is not None:
        prefix = [0.0, *(float(t) for t in pickup if 0 < t < anchor)]
        # The zero timestamp is a coverage boundary, not an observed beat.
        # Subdivide backwards from the first observed beat so a partial pickup
        # does not stretch a beat to fit the beginning of the recording.
        first = prefix[1] if len(prefix) > 1 else anchor
        cells = _prefix_grid(0, first, spacing / steps_per_beat)
        for start, end in zip(prefix[1:], [*prefix[2:], anchor]):
            cells.append(start)
            cells.extend(
                start + (end - start) * i / steps_per_beat for i in range(1, steps_per_beat)
            )
        # Split long uncovered lead-ins from the downbeat backwards. Every
        # observed pickup contributes exactly one beat of cells, so chunking
        # from the end retains their timestamps and their phase in the last bar.
        limit = meter * steps_per_beat
        if len(cells) <= limit:
            parts = [(cells, prefix)]
        else:
            first_size = len(cells) % limit or limit
            parts = []
            cuts = [0, *range(first_size, len(cells), limit), len(cells)]
            for lo, hi in pairwise(cuts):
                part = cells[lo:hi]
                offset = len(part) % steps_per_beat
                beat_starts = (
                    [part[0], *part[offset::steps_per_beat]] if offset else part[::steps_per_beat]
                )
                parts.append((part, beat_starts))
        for index, (part, beat_starts) in enumerate(parts):
            end = parts[index + 1][0][0] if index + 1 < len(parts) else anchor
            timeline.append(
                {
                    "bar": len(timeline) + 1,
                    "kind": "preroll"
                    if end <= info["first_activity_seconds"] + 0.015
                    else "pickup",
                    "start": part[0],
                    "end": end,
                    "beats": beat_starts,
                    "cell_starts": part,
                }
            )
    elif anchor > 0:
        boundaries = sorted(t for t in np.arange(anchor, 0, -spacing * meter) if t > 0.00001)
        for start, end in zip([0.0, *boundaries[:-1]], boundaries):
            kind = "preroll" if end <= info["first_activity_seconds"] + 0.015 else "pickup"
            cells = _prefix_grid(start, end, spacing / steps_per_beat)
            if ratio > 0.5:
                # Align swung pickup cells backward from the known downbeat.
                cells = [float(start)]
                for beat in reversed(range(1, int(np.ceil((end - start) / spacing)) + 1)):
                    base = end - beat * spacing
                    for j in range(steps_per_beat):
                        t = base + spacing * subdivision_phase(j, steps_per_beat, ratio)
                        if start + 1e-7 < t < end - 1e-7:
                            cells.append(float(t))
            timeline.append(
                {
                    "bar": len(timeline) + 1,
                    "kind": kind,
                    "start": float(start),
                    "end": float(end),
                    "beats": _prefix_grid(start, end, spacing),
                    "cell_starts": cells,
                    **metadata(),
                }
            )
    if pickup is not None:
        # The tracker can stop before the recording ends. Cover the unobserved
        # tail with extrapolated beats using the same final local interval.
        # Never stretch the last musical cell to span an otherwise empty outro.
        final_spacing = beats[-1] - beats[-2] if len(beats) > 1 else spacing
        tail = np.arange(beats[-1] + final_spacing, seconds - 0.02, final_spacing)
        beats = [*beats, *map(float, tail)]
    intervals = np.diff(beats)
    i = 0
    measure = 1
    while i < len(beats):
        meter = changes.get(measure, meter)
        end = beats[i + meter] if i + meter < len(beats) else seconds
        starts: list[float] = []
        local = beats[i : i + meter]
        for j, t in enumerate(local, i):
            if declared_beats and j == len(beats) - 1:
                # The audio endpoint closes the last authored beat, including a ritardando.
                step = seconds - t
            else:
                step = (
                    intervals[j]
                    if j < len(intervals)
                    else intervals[-1]
                    if len(intervals)
                    else spacing
                )
            starts.append(t)
            for subdivision in range(1, steps_per_beat):
                cell = (
                    t + step * subdivision / steps_per_beat
                    if ratio == 0.5
                    else t + step * subdivision_phase(subdivision, steps_per_beat, ratio)
                )
                if cell < end - 1e-7:
                    starts.append(float(cell))
        timeline.append(
            {
                "bar": len(timeline) + 1,
                "kind": "measure",
                "start": local[0],
                "end": end,
                "beats": local,
                "cell_starts": starts,
                **metadata(),
            }
        )
        i += meter
        measure += 1
    if changes and max(changes) >= measure:
        raise ValueError("Meter change lies beyond the recording's last measure")
    return timeline


def recording_grid(
    x: Audio,
    bpm: float | None,
    meter: int,
    first_downbeat: float | None,
    steps: int,
    meter_map: dict[str, Any] | None = None,
) -> tuple[float, list[dict[str, float]], str, dict[str, Any], list[dict[str, Any]]]:
    validate_meter_map(meter_map, steps)
    mapping = meter_map or {}
    initial_meter = next(
        (row["beats"] for row in mapping.get("changes", []) if row["measure"] == 1), meter
    )
    if "beat_times" in mapping:
        beats = mapping["beat_times"]
        seconds = len(x) / RATE
        if beats[-1] >= seconds or (
            first_downbeat is not None and abs(first_downbeat - beats[0]) > 1 / RATE
        ):
            raise ValueError("Meter-map beats must fit audio and agree with first_downbeat")
        median_spacing = float(np.median(np.diff(beats)))
        # Use the terminal local interval as well as the nominal pulse when rejecting
        # obviously truncated maps. A ritardando can be much slower than the median.
        terminal_spacing = max(median_spacing, beats[-1] - beats[-2])
        if seconds - beats[-1] > 2 * terminal_spacing:
            raise ValueError("Meter-map beat_times must cover the recording to its final beat")
        tempo = bpm or float(60 / median_spacing)
        tempo = 300.0 if math.isclose(tempo, 300) else tempo
        if not 4 <= tempo <= 300:
            raise ValueError("Meter-map tempo must be in 4..300 BPM")
        downbeat = downbeat_candidate(x, _onsets(x), 60 / tempo, initial_meter, beats[0])
        candidates: list[dict[str, float]] = []
        clock = "user"
    else:
        tempo, beats, candidates, clock, downbeat = _grid(x, bpm, initial_meter, first_downbeat)
    bars = source_timeline(x, beats, tempo, meter, downbeat, steps, meter_map)
    return tempo, candidates, clock, downbeat, bars
