"""Fit harmonic series to resolved spectral peaks in a short pitched source window."""

import numpy as np
from scipy import signal

from .features import RATE, Audio, _rms


def harmonic_voices(x: Audio, low: int, high: int) -> tuple[list[int], float]:
    if len(x) < RATE * 0.04 or _rms(x) < 0.0006:
        return [], 0.0
    nfft = max(8192, 1 << (len(x) - 1).bit_length())
    magnitude = abs(np.fft.rfft(x * np.hanning(len(x)), nfft))
    indices = signal.find_peaks(magnitude, height=0.035 * max(magnitude))[0]
    if not len(indices):
        return [], 0.0
    indices = indices[np.argsort(-magnitude[indices])[:40]]
    amp = magnitude[indices]
    left, right = magnitude[indices - 1], magnitude[indices + 1]
    offset = np.clip((left - right) / (2 * (left + right - 2 * amp)), -0.5, 0.5)
    hz = (indices + offset) * RATE / nfft
    # Each peak offers several possible fundamentals. A candidate needs either
    # its own fundamental or a series with consecutive odd and even harmonics.
    candidates = (hz[:, None] / np.arange(1, 7)).ravel()
    midi = np.rint(69 + 12 * np.log2(candidates / 440)).astype(int)
    keep = (midi >= low) & (midi <= high)
    if not np.any(keep):
        return [], 0.0
    candidates, midi = candidates[keep], midi[keep]
    ratio = hz[None, :] / candidates[:, None]
    harmonic = np.maximum(1, np.rint(ratio))
    error = abs(hz[None, :] - candidates[:, None] * harmonic)
    tolerance = np.maximum(0.7 * RATE / len(x), hz * 0.018)
    match = (error < tolerance) & (harmonic <= 12)
    weight = np.where(match, (1 - 0.45 * (error / tolerance).clip(0, 1)) / harmonic**0.62, 0)
    # Only one peak may vote for each partial, including in noisy upper bands.
    winner = np.argmax(weight * amp * (harmonic == 1), axis=1)
    fundamental = (weight * amp)[np.arange(len(candidates)), winner] * np.any(
        match & (harmonic == 1), axis=1
    )
    scores = np.zeros(len(candidates))
    count = np.zeros(len(candidates), dtype=int)
    odd = np.zeros(len(candidates), dtype=bool)
    even = np.zeros(len(candidates), dtype=bool)
    for partial in range(1, 13):
        vote = np.max(np.where(harmonic == partial, weight * amp, 0), axis=1)
        scores += vote
        present = vote > 0.045 * max(amp)
        count += present
        if partial % 2:
            odd |= present
        else:
            even |= present
    scores *= (fundamental > 0.075 * max(amp)) | ((count >= 3) & odd & even)

    def confidence(i: int, available: Audio) -> float:
        width = max(1, round(nfft / len(x)))
        bins = np.flatnonzero(match[i] & (available > 0))
        mask = np.zeros(len(magnitude), dtype=bool)
        for k in indices[bins]:
            mask[max(0, k - width) : k + width + 1] = True
        return float(np.sum(magnitude[mask] ** 2) / np.sum(magnitude**2))

    lead = int(np.argmax(scores))
    # A strong even harmonic can win on amplitude. Its lower octave needs
    # independent energy outside that even series to replace it.
    lower = np.flatnonzero(
        (midi == midi[lead] - 12)
        & (fundamental > 0.10 * max(amp))
        & (scores >= 0.73 * scores[lead])
        & np.any(match & (harmonic == 3) & (amp > 0.10 * max(amp)), axis=1)
    )
    if len(lower):
        lead = int(lower[np.argmax(scores[lower])])
    strength = confidence(lead, np.asarray(amp, dtype=np.float64))
    if not scores[lead] or strength < 0.26:
        return [], 0.0
    notes = [int(midi[lead])]
    # Remove the lead's overtones before considering a simultaneous voice.
    residual = amp * ~match[lead]
    support = np.where((harmonic == 1) & match, residual[None, :], 0).max(axis=1)
    secondary = scores * (weight @ residual) / np.maximum(weight @ amp, 1e-12)
    secondary *= (abs(midi - midi[lead]) >= 3) & (support > 0.11 * max(amp))
    secondary *= ((midi - midi[lead]) % 12) != 0
    other = int(np.argmax(secondary))
    if secondary[other] >= 0.25 * scores[lead] and confidence(other, residual) > 0.085:
        notes.append(int(midi[other]))
    return notes, min(0.95, strength)


def vocal_grid(x: Audio, starts: list[float], end: float) -> dict[float, tuple[list[int], float]]:
    """Quantize locally sustained fundamentals. Short pitch scoops need no extra note."""
    hop = round(RATE * 0.022)
    width = round(RATE * 0.054)
    padded = np.pad(x, width // 2)
    frames = [harmonic_voices(padded[i : i + width], 36, 98) for i in range(0, len(x), hop)]
    lead = np.array([n[0] if n else -1 for n, _ in frames])
    # Resolve brief octave flips between equal stable notes, e.g. when a
    # vowel changes formants and the second harmonic briefly dominates.
    for i in range(1, len(lead) - 1):
        if lead[i - 1] < 0 or abs(lead[i] - lead[i - 1]) not in (12, 24):
            continue
        j = i + 1
        while j < min(len(lead), i + 3) and lead[j] == lead[i]:
            j += 1
        if j < len(lead) and lead[j] == lead[i - 1]:
            lead[i:j] = lead[i - 1]
    secondary = np.array([n[1] if len(n) > 1 else -1 for n, _ in frames])
    strength = np.array([s for _, s in frames])
    result: dict[float, tuple[list[int], float]] = {}
    for a, b in zip(starts, [*starts[1:], end]):
        lo = max(0, int(np.ceil(a * RATE / hop)))
        hi = min(len(frames), int(np.ceil(b * RATE / hop)))
        valid = np.arange(lo, hi)
        valid = valid[(lead[valid] >= 0) & (strength[valid] >= 0.33)]
        if not len(valid):
            result[a] = ([], 0.0)
            continue
        # Three neighboring frames carry enough agreement to distinguish a
        # sung tone from an isolated high partial or a pitch in transition.
        votes = np.zeros(128)
        harmony = np.zeros(128)
        for frame in valid:
            i = int(frame)
            region = slice(max(0, i - 2), min(len(frames), i + 3))
            support = int(np.count_nonzero(lead[region] == lead[i]))
            if support >= 3:
                votes[lead[i]] += strength[i] * support
            if secondary[i] >= 0 and np.count_nonzero(secondary[region] == secondary[i]) >= 3:
                harmony[secondary[i]] += strength[i]
        if not np.any(votes):
            result[a] = ([], 0.0)
            continue
        note = int(np.argmax(votes))
        agreeing = valid[lead[valid] == note]
        if len(agreeing) == 1 and hi - lo >= 3 and strength[agreeing[0]] < 0.60:
            result[a] = ([], 0.0)
            continue
        notes = [note]
        harmony[note] = 0
        if max(harmony) >= max(0.65, 0.25 * len(valid)):
            notes.append(int(np.argmax(harmony)))
        result[a] = (notes, float(np.mean(strength[valid[lead[valid] == note]])))
    return result


def spatial_harmonies(
    mid: Audio, side: Audio, lead: dict[float, tuple[list[int], float]], end: float
) -> dict[float, tuple[int, int, float]]:
    """Seek a stable second pitch with different stereo position and changing phase."""
    if _rms(side) < 0.0006:
        return {}
    side_notes = vocal_grid(side, list(lead), end)
    result = {}
    width = 1024
    taper = np.hanning(width)
    for (t, (pitches, lead_score)), stop in zip(lead.items(), [*list(lead)[1:], end]):
        other, score = side_notes[t]
        if not other or score < 0.4:
            continue
        if not pitches or pitches[0] == other[0]:
            # A louder upper voice can mask its lower partner in short frames.
            # Recheck the sustained pitch with the frequency resolution of a full cell.
            pitches, lead_score = harmonic_voices(mid[round(t * RATE) : round(stop * RATE)], 36, 98)
            if lead_score < 0.45:
                continue
        if not pitches or not 3 <= abs(other[0] - pitches[0]) <= 24:
            continue
        left = max(0, round((t - 0.04) * RATE))
        right = min(len(mid), len(side), round((t + 0.16) * RATE))
        if right - left < width * 2:
            continue
        m, s = mid[left:right], side[left:right]
        lch, rch = m + s, m - s
        # A panned copy or single stereo delay can have a different spectrum
        # in the side channel while retaining the same source waveform.
        norm = np.linalg.norm(lch) * np.linalg.norm(rch)
        if norm < 1e-9:
            continue
        lag = int(np.argmax(abs(signal.correlate(lch, rch, method="fft")))) - len(rch) + 1
        aligned_l = lch[max(0, lag) : min(len(lch), len(lch) + lag)]
        aligned_r = rch[max(0, -lag) : min(len(rch), len(rch) - lag)]
        norm = np.linalg.norm(aligned_l) * np.linalg.norm(aligned_r)
        if len(aligned_l) < len(lch) * 0.7 or abs(aligned_l @ aligned_r) > 0.97 * norm:
            continue
        spectra = [
            np.fft.rfft(np.lib.stride_tricks.sliding_window_view(y, width)[::128] * taper)
            for y in (m, s)
        ]
        gains = []
        coherence = 0.0
        for pitch in (pitches[0], other[0]):
            k = round(440 * 2 ** ((pitch - 69) / 12) * width / RATE)
            a, b = (z[:, max(0, k - 1) : k + 2] for z in spectra)
            power_a, power_b = float(np.sum(abs(a) ** 2)), float(np.sum(abs(b) ** 2))
            gains.append(10 * np.log10(max(1e-12, power_b) / max(1e-12, power_a)))
            coherence = abs(np.sum(a * b.conj())) ** 2 / max(1e-12, power_a * power_b)
        if gains[1] >= gains[0] + 2.5 and coherence < 0.85:
            result[t] = pitches[0], other[0], lead_score
    # A full attack can precede stable frame voting by a few frames. Trace
    # a sustained pair back only while both fundamentals have local peaks.
    starts = list(lead)
    stable = dict(result)
    for i in range(1, len(starts) - 1):
        pair = stable.get(starts[i])
        following = stable.get(starts[i + 1])
        if pair is None or following is None or pair[:2] != following[:2]:
            continue
        j = i - 1
        while j >= 0 and starts[i] - starts[j] <= 0.16 and starts[j] not in result:
            t = starts[j]
            observations = [lead[t][0][:1], side_notes[t][0][:1]]
            if not any(n and n[0] in pair[:2] for n in observations):
                break
            sl = slice(round(t * RATE), round(starts[j + 1] * RATE))
            if not all(
                _resolved_fundamental(y[sl], pitch) for y, pitch in zip((mid, side), pair[:2])
            ):
                break
            result[t] = pair
            j -= 1
    return result


def _resolved_fundamental(x: Audio, pitch: int) -> bool:
    if len(x) < RATE * 0.04 or _rms(x) < 0.0006:
        return False
    n = max(8192, 1 << (len(x) - 1).bit_length())
    magnitude = abs(np.fft.rfft(x * np.hanning(len(x)), n))
    hz = np.fft.rfftfreq(n, 1 / RATE)
    f0 = 440 * 2 ** ((pitch - 69) / 12)
    distance = abs(hz - f0)
    width = max(RATE / len(x), f0 * 0.023)
    peak = float(np.max(magnitude[distance < width]))
    floor = float(np.median(magnitude[(distance > 2 * width) & (distance < 4 * width)]))
    return peak >= 0.10 * float(np.max(magnitude)) and peak >= 3 * floor
