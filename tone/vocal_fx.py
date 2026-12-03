"""Measure vocal effects and propose editable Mantra preset starting values."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

RATE = 16000
SCHEMA = 3
EFFECTS = ("reverb", "delay", "doubler", "chorus", "harmony", "tune", "sat", "comp", "eq")
FloatArray = NDArray[np.float64]
HARMONY_CLASSES = tuple((0, i) for i in (-7, -4, -3, 3, 4, 7)) + tuple(
    (1, i) for i in (-4, -2, 2, 4)
)


def harmony_class_name(mode: int, interval: int) -> str:
    return f"harmony_class_{mode}_{interval}"


def read_audio(path: Path, start: float, duration: float) -> FloatArray:
    """Decode a bounded excerpt with its stereo relationship intact."""
    if not math.isfinite(start) or not math.isfinite(duration) or start < 0 or duration <= 0:
        raise ValueError("Expected a nonnegative start and positive duration")
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path),
         "-t", str(duration), "-f", "f32le", "-ac", "2", "-ar", str(RATE), "pipe:1"],
        check=True, capture_output=True,
    )
    return np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 2).T.astype(np.float64)


def db(value: float | FloatArray) -> Any:
    return 10 * np.log10(np.maximum(value, 1e-12))


def windows(x: FloatArray, size: int, hop: int) -> FloatArray:
    if len(x) < size:
        x = np.pad(x, (0, size - len(x)))
    return np.lib.stride_tricks.sliding_window_view(x, size)[::hop]


def quantiles(x: FloatArray, q: tuple[int, ...] = (10, 50, 90)) -> list[float]:
    return [float(v) for v in np.percentile(x, q)] if x.size else [0.0] * len(q)


def correlation(x: FloatArray, y: FloatArray) -> FloatArray:
    nfft = 1 << (2 * len(x) - 1).bit_length()
    a, b = np.fft.rfft(x, nfft), np.fft.rfft(y, nfft)
    power = math.sqrt(float(np.dot(x, x) * np.dot(y, y)))
    return np.asarray(np.fft.irfft(a * np.conj(b), nfft)[:len(x)] / max(power, 1e-12))


def echo_features(left: FloatArray, right: FloatArray) -> dict[str, float]:
    """Exact waveform repetition, with local lag prominence to reject periodic vowels."""
    mid = (left + right) / 2
    side = (left - right) / 2
    low, high = int(0.065 * RATE), int(1.05 * RATE)
    # Pre-emphasized transients preserve echo timing while suppressing sustained notes.
    sources = {
        "mid": np.diff(mid, n=2), "left": np.diff(left, n=2),
        "right": np.diff(right, n=2), "side": np.diff(side, n=2),
    }
    scores: dict[str, FloatArray] = {}
    curves: dict[str, FloatArray] = {}
    result: dict[str, float] = {}
    for name, source in sources.items():
        segments = windows(source, 2 * RATE, RATE)
        energies = np.mean(segments**2, axis=1)
        accepted = segments[energies > max(1e-12, np.max(energies) * 0.01)]
        if len(accepted) == 0:
            corr = np.zeros(2 * RATE)
        else:
            corr = np.mean([correlation(x, x) for x in accepted], axis=0)
        # Score a narrow coherent peak against neighbouring lags, not a broad envelope peak.
        baseline = np.convolve(abs(corr), np.ones(321) / 321, mode="same")
        score = np.maximum(abs(corr) - baseline, 0)
        curves[name], scores[name] = corr, score
        index = low + int(np.argmax(score[low:high]))
        result[f"echo_{name}_ms"] = index / RATE * 1000
        result[f"echo_{name}_score"] = float(score[index])
        result[f"echo_{name}_corr"] = float(corr[index])
    # A stereo repeat can exist in either channel; avoid an unreliable near-silent side.
    best = max(("mid", "left", "right"), key=lambda k: result[f"echo_{k}_score"])
    index = round(result[f"echo_{best}_ms"] * RATE / 1000)
    corr, score = curves[best], scores[best]
    result["echo_ms"] = index / RATE * 1000
    result["echo_score"] = float(score[index])
    result["echo_corr"] = float(corr[index])
    half = index // 2
    result["echo_half"] = float(np.max(score[max(0, half - 8):half + 9]))
    second = score[2 * index - 8:2 * index + 9]
    result["echo_second"] = float(np.max(second)) if len(second) else 0.0
    result["echo_lr_asymmetry"] = abs(float(curves["left"][index] - curves["right"][index]))
    result["echo_side_score"] = float(scores["side"][index])
    result["echo_cross"] = float(max(
        abs(correlation(sources["left"], sources["right"])[index]),
        abs(correlation(sources["right"], sources["left"])[index]),
    ))
    # Analog and tape delays may remove the high-frequency transients used above.
    # Smooth the spectral envelope instead; retained narrow comb spacing reveals a repeat.
    whitened = []
    for channel in (mid, left, right):
        segments = windows(channel, 2 * RATE, RATE)
        energies = np.mean(segments**2, axis=1)
        segments = segments[energies > max(1e-12, np.max(energies) * .01)]
        if len(segments) == 0:
            whitened.append(np.zeros(2 * RATE))
            continue
        spec = abs(np.fft.rfft(segments * np.hanning(2 * RATE), 4 * RATE))**2
        envelope = np.array([np.convolve(s, np.ones(161) / 161, mode="same") for s in spec])
        relative = spec / np.maximum(envelope, np.max(envelope, axis=1, keepdims=True) * .0001)
        relative[:, :300] = 0  # Suppress pitch fundamentals and long low-frequency vowels.
        ac = np.fft.irfft(relative, 4 * RATE)[:, :2 * RATE]
        ac /= np.maximum(ac[:, :1], 1e-12)
        whitened.append(np.mean(ac, axis=0))
    whitened_score = np.max(
        [abs(c) - np.convolve(abs(c), np.ones(321) / 321, mode="same") for c in whitened],
        axis=0,
    )
    k = low + int(np.argmax(whitened_score[low:high]))
    result["echo_whiten_ms"] = k / RATE * 1000
    result["echo_whiten_score"] = float(whitened_score[k])
    result["echo_whiten_agreement_ms"] = abs(result["echo_whiten_ms"] - result["echo_ms"])
    return result


def decay_features(audio: FloatArray) -> dict[str, float]:
    """Fit falling energy after phrase endings, without requiring a known dry signal."""
    hop = RATE // 100
    n = audio.shape[1] // hop * hop
    power = np.mean(audio[:, :n].reshape(2, -1, hop)**2, axis=(0, 2))
    peak = float(np.max(power))
    level = db(power / max(peak, 1e-12))
    slopes, tail_levels, fits, delayed, side_ratios = [], [], [], [], []
    # Independently detect phrase offsets; ignore continuing syllables and overlapping offsets.
    anchors: list[int] = []
    for i in range(12, len(level) - 40):
        if level[i - 10:i].max() < -20 or level[i + 10:i + 20].mean() > -16:
            continue
        if level[i - 10:i].mean() - level[i + 10:i + 20].mean() < 15:
            continue
        if anchors and i - anchors[-1] < 40:
            continue
        anchors.append(i)
    for i in anchors:
        ref = float(np.mean(power[i - 10:i]))
        curve = db(power[i:i + 40] / max(ref, 1e-12))
        # The first 60 ms can include the direct release. Fit only finite decaying frames.
        indices = np.arange(len(curve))
        mask = (indices >= 6) & (curve < -8) & (curve > -65)
        if mask.sum() >= 8:
            x, y = indices[mask] / 100, curve[mask]
            slope, intercept = np.polyfit(x, y, 1)
            error = np.mean((y - (slope * x + intercept))**2)
            if slope < -5:
                slopes.append(float(np.clip(-60 / slope, 0.05, 8)))
                fits.append(float(error))
        tail_levels.append(float(db(np.mean(power[i + 10:i + 30]) / max(ref, 1e-12))))
        delayed.append(float(curve[15] - curve[6]))
        y = audio[:, (i + 10) * hop:(i + 30) * hop]
        side_ratios.append(float(db(np.mean(((y[0] - y[1]) / 2)**2)
                                    / max(np.mean(y**2), 1e-12))))
    active = np.flatnonzero(level > -20)
    end = int(active[-1]) if len(active) else 0
    result = {
        "decay_count": float(len(anchors)), "decay_fit_count": float(len(slopes)),
        "decay_final_gap": (len(level) - end - 1) / 100,
    }
    for name, vals in (("rt60", slopes), ("tail_db", tail_levels),
                       ("tail_fit", fits), ("tail_change", delayed),
                       ("tail_side", side_ratios)):
        for q, value in zip((10, 50, 90), quantiles(np.asarray(vals)), strict=True):
            result[f"{name}_{q}"] = value
    for a, b in ((10, 20), (20, 40), (40, 80), (80, 130)):
        segment = power[end + a:end + b]
        result[f"final_tail_{a}_{b}"] = (
            float(db(np.mean(segment) / max(peak, 1e-12))) if len(segment) else -120.0
        )
    # Estimate the late decay independent of how soft the singer's direct offset was.
    smooth = np.convolve(power, np.ones(5) / 5, mode="same")
    final = db(smooth[end:] / max(peak, 1e-12))
    for lower, upper in ((-50, -23), (-65, -35)):
        mask = (final < upper) & (final > lower)
        t = np.flatnonzero(mask) / 100
        v = final[mask]
        name = f"late_{-upper}_{-lower}"
        result[f"{name}_rt60"] = 0.0
        result[f"{name}_r2"] = 0.0
        result[f"{name}_span"] = float(np.ptp(t)) if len(t) else 0.0
        if len(t) >= 8 and np.ptp(t) >= .08 and np.ptp(v) > 8:
            slope, intercept = np.polyfit(t, v, 1)
            if slope < -5:
                result[f"{name}_rt60"] = float(np.clip(-60 / slope, .05, 8))
                result[f"{name}_r2"] = float(1 - np.sum((v - (slope * t + intercept))**2)
                                             / max(1e-12, np.sum((v - v.mean())**2)))
    side = (audio[0] - audio[1]) / 2
    for a, b in ((0, 15), (15, 40), (40, 80)):
        segment = side[(end + a) * hop:(end + b) * hop]
        result[f"final_side_{a}_{b}"] = (
            float(db(np.mean(segment**2) / max(peak, 1e-12))) if len(segment) else -120.0
        )
    # Pre-delay proxy: measure delayed side-energy attacks relative to direct-energy attacks.
    # This only provides information when the wet signal has a distinct stereo component.
    short = RATE // 200
    block_count = audio.shape[1] // short
    direct = np.mean(((audio[0, :block_count * short] + audio[1, :block_count * short])
                      / 2).reshape(-1, short)**2, axis=1)
    wet = np.mean(side[:block_count * short].reshape(-1, short)**2, axis=1)
    da = np.maximum(np.diff(np.sqrt(direct)), 0)
    wa = np.maximum(np.diff(np.sqrt(wet)), 0)
    onset_corr = correlation(wa, da)[:41]
    pre = int(np.argmax(onset_corr))
    result["side_attack_ms"] = pre * 5.0
    result["side_attack_corr"] = float(onset_corr[pre])
    return result


def pitch_track(frames: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Normalized autocorrelation F0 estimates with parabolic lag interpolation."""
    size = frames.shape[-1]
    centered = frames - frames.mean(axis=-1, keepdims=True)
    spec = np.fft.rfft(centered, 2 * size)
    ac = np.fft.irfft(abs(spec)**2, 2 * size)[:, :size]
    cumulative = np.pad(np.cumsum(centered**2, axis=1), ((0, 0), (1, 0)))
    lags = np.arange(16, 248)
    norm = np.sqrt(np.maximum(cumulative[:, size - lags]
                              * (cumulative[:, size, None] - cumulative[:, lags]), 1e-20))
    corr = ac[:, lags] / norm
    peaks = (corr[:, 1:-1] >= corr[:, :-2]) & (corr[:, 1:-1] >= corr[:, 2:])
    high = np.max(np.where(peaks, corr[:, 1:-1], -1), axis=1)
    good = peaks & (corr[:, 1:-1] >= high[:, None] * 0.91)
    index = np.argmax(good, axis=1) + 1
    ix = np.arange(len(frames))
    center = corr[ix, index]
    before, after = corr[ix, index - 1], corr[ix, index + 1]
    denominator = 2 * (before - 2 * center + after)
    offset = np.divide(before - after, denominator, out=np.zeros_like(center),
                       where=abs(denominator) > 1e-9)
    midi = 69 + 12 * np.log2((RATE / (lags[index] + np.clip(offset, -.5, .5))) / 440)
    return midi, center


def pitch_features(mid: FloatArray, side: FloatArray, left: FloatArray,
                   right: FloatArray) -> dict[str, float]:
    frames = windows(mid, 1024, 320)
    energy = np.mean(frames**2, axis=1)
    midi, confidence = pitch_track(frames)
    active = (energy > np.max(energy) * 0.004) & (confidence > 0.66)
    result = {"pitch_voiced": float(active.mean())}
    cents = abs(midi - np.round(midi)) * 100
    for name, vals in (
        ("pitch", midi[active]), ("cents", cents[active]), ("pitch_quality", confidence[active]),
        ("pitch_motion", abs(np.diff(midi))[active[1:] & active[:-1]]),
    ):
        for q, value in zip((10, 50, 90), quantiles(vals), strict=True):
            result[f"{name}_{q}"] = value
    result["pitch_grid_fraction"] = float((cents[active] < 8).mean()) if active.any() else 0
    sf = windows(side, 1024, 320)
    sm, sc = pitch_track(sf)
    # One panned harmony may dominate the mid. The quieter channel is more likely to contain
    # the unshifted lead, so assess the side track against that channel as well.
    lf, rf = windows(left, 1024, 320), windows(right, 1024, 320)
    lp, lc = pitch_track(lf)
    rp, rc = pitch_track(rf)
    quiet_left = np.mean(lf**2, axis=1) < np.mean(rf**2, axis=1)
    lead = np.where(quiet_left, lp, rp)
    valid = (active & (sc > 0.6) & (np.where(quiet_left, lc, rc) > 0.6)
             & (np.mean(sf**2, axis=1) > energy * 0.001))
    interval = sm[valid] - lead[valid]
    result["harmony_frames"] = float(valid.mean())
    for note in range(-12, 13):
        result[f"interval_{note}"] = (
            float((abs(interval - note) < 0.48).mean()) if len(interval) else 0.0
        )
    for q, value in zip((10, 50, 90), quantiles(interval), strict=True):
        result[f"interval_q{q}"] = value
    best = max((i for i in range(-12, 13) if abs(i) >= 2),
               key=lambda i: result[f"interval_{i}"])
    result["interval_best"] = float(best)
    result["interval_score"] = result[f"interval_{best}"]
    result["interval_near_unison"] = float((abs(interval) < 0.6).mean()) if len(interval) else 0
    result.update(harmony_evidence(lead[valid], interval))
    return result


def harmony_evidence(lead: FloatArray, interval: FloatArray) -> dict[str, float]:
    """Compare constant semitone and moving diatonic hypotheses framewise.

    Folding octave aliases avoids mistaking a fifth for an opposite-direction fourth.
    Unknown major tonic is profiled over all 12 roots; no song key is assumed.
    """
    result: dict[str, float] = {}
    for n in (-7, -6, -4, -3, 3, 4, 6, 7):
        delta = (interval - n + 6) % 12 - 6
        result[f"harm_alias_{n}"] = float((abs(delta) < .48).mean()) if len(delta) else 0
    rounded = np.rint(lead).astype(int)
    result["harm_lead_classes"] = float(len(np.unique(rounded % 12))) if len(lead) else 0
    # A major-scale third or fifth sometimes emits two different semitone intervals.
    # Search a single tonic for the complete phrase, not one key per frame.
    major = np.array([0, 2, 4, 5, 7, 9, 11])
    for steps in (-4, -2, 2, 4):
        fits, variations = [], []
        for tonic in range(12):
            notes = (np.arange(-4, 14)[:, None] * 12 + major + tonic).ravel()
            if not len(rounded):
                fits.append(0.0)
                variations.append(0.0)
                continue
            index = np.argmin(abs(rounded[:, None] - notes[None, :]), axis=1)
            target = notes[np.clip(index + steps, 0, len(notes) - 1)]
            shift = target - notes[index]
            snap_shift = target - rounded
            score = abs((interval-shift+6) % 12 - 6) < .48
            snap_score = abs((interval-snap_shift+6) % 12 - 6) < .48
            if snap_score.mean() > score.mean():
                score, shift = snap_score, snap_shift
            fits.append(float(score.mean()))
            counts = np.unique(shift[score], return_counts=True)[1]
            variations.append(float((counts.sum() - counts.max()) / len(score))
                              if len(counts) else 0.0)
        best = max(range(12), key=lambda i: (fits[i], variations[i]))
        result[f"harm_major_fit_{steps}"] = fits[best]
        result[f"harm_major_change_{steps}"] = variations[best]
    return result


def direct_harmony(f: dict[str, float], variation: float = .12) -> tuple[int, int]:
    """Prefer the simpler chromatic explanation unless a moving interval supports a scale."""
    chromatic = [i for m, i in HARMONY_CLASSES if m == 0]
    best = max(chromatic, key=lambda i: (f[f"harm_alias_{i}"], f[f"interval_{i}"]))
    steps = [-4, -2, 2, 4]
    scale = max(steps, key=lambda i: (f[f"harm_major_fit_{i}"],
                                      f[f"harm_major_change_{i}"],
                                      f[f"interval_{int(np.sign(i) * (7 if abs(i) == 4 else 4))}"]))
    if (f[f"harm_major_change_{scale}"] >= variation
            and f[f"harm_major_fit_{scale}"] > f[f"harm_alias_{best}"] + .04):
        return 1, scale
    return 0, best


def joint_harmony_choice(
    f: dict[str, float], scores: dict[str, float], method: str,
    variation: float, confidence: float,
) -> tuple[int, int]:
    direct = direct_harmony(f, variation)
    forest = max(HARMONY_CLASSES, key=lambda c: scores[harmony_class_name(*c)])
    if method == "direct":
        return direct
    if (method == "hybrid" and direct[0] == 0
            and f[f"harm_alias_{direct[1]}"] >= confidence):
        return direct
    return forest


def features(audio: FloatArray) -> dict[str, float]:
    if audio.ndim != 2 or audio.shape[0] != 2 or audio.shape[1] < RATE:
        raise ValueError("Expected at least one second of stereo or duplicated mono audio")
    if not np.isfinite(audio).all() or np.max(abs(audio)) < 1e-7:
        raise ValueError("Input is silent or nonfinite")
    audio = audio / np.max(abs(audio))
    left, right = audio
    mid, side = (left + right) / 2, (left - right) / 2
    result = {
        "width_db": float(db(np.mean(side**2) / max(np.mean(mid**2), 1e-12))),
        "channel_balance_db": float(db(np.mean(left**2) / max(np.mean(right**2), 1e-12))),
        "channel_corr": float(np.dot(left, right)
                              / max(np.linalg.norm(left) * np.linalg.norm(right), 1e-12)),
    }
    # A cancellation-heavy stereo stem is not necessarily silent.
    analysis_mid = mid if np.mean(mid**2) > 1e-10 else left
    chunks = windows(analysis_mid, 512, 256)
    sides = windows(side, 512, 256)
    energy = np.mean(chunks**2, axis=1)
    active = energy > np.max(energy) * 0.004
    peak = np.max(abs(chunks), axis=1)
    result["crest_db"] = float(db(1 / max(np.mean(audio**2), 1e-12)))
    for name, vals in (
        ("crest", db(peak[active]**2 / np.maximum(energy[active], 1e-12))),
        ("level", db(energy[active])),
        ("width", db(np.mean(sides[active]**2, axis=1) / np.maximum(energy[active], 1e-12))),
    ):
        for q, value in zip((10, 50, 90), quantiles(vals), strict=True):
            result[f"{name}_{q}"] = value
    result["dynamic_range"] = result["level_90"] - result["level_10"]
    result["width_range"] = result["width_90"] - result["width_10"]
    spectrum = abs(np.fft.rfft(chunks[active] * np.hanning(512)))**2
    freqs = np.fft.rfftfreq(512, 1 / RATE)
    total = np.sum(spectrum, axis=1)
    for a, b in ((70, 250), (250, 500), (500, 1000), (1000, 2000),
                 (2000, 4000), (4000, 7500)):
        band = spectrum[:, (freqs >= a) & (freqs < b)].sum(axis=1)
        for q, value in zip((10, 50, 90), quantiles(db(band / np.maximum(total, 1e-12))),
                            strict=True):
            result[f"band_{a}_{b}_{q}"] = value
    result["tilt"] = result["band_4000_7500_50"] - result["band_500_1000_50"]
    result["spectrum_flatness"] = float(np.mean(
        np.exp(np.mean(np.log(spectrum + 1e-12), axis=1))
        / np.maximum(np.mean(spectrum, axis=1), 1e-12)
    ))
    result.update(echo_features(left, right))
    result.update(decay_features(audio))
    result.update(pitch_features(analysis_mid, side, left, right))
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError("Nonfinite signal measurements")
    return result


def signal_estimates(f: dict[str, float]) -> dict[str, float]:
    """Uncalibrated baseline; ambiguous source-only controls have no estimate."""
    delay = f["echo_score"] >= 0.075 and f["echo_corr"] > 0
    reverb = (f["decay_fit_count"] > 0 and f["tail_db_50"] > -40
              and f["rt60_50"] > 0.35 and not delay)
    harmony = f["interval_score"] > 0.5 and f["harmony_frames"] > 0.25
    wide = f["width_db"] > -24 and not (delay or reverb or harmony)
    result = dict.fromkeys(EFFECTS, 0.0)
    result.update(
        delay=float(delay), reverb=float(reverb), harmony=float(harmony), doubler=float(wide),
        delay_ms=f["echo_ms"], delay_feedback=float(np.clip(
            f["echo_second"] / max(f["echo_score"], .001), 0, .95)),
        delay_mix=float(np.clip(abs(f["echo_corr"]), 0, .9)),
        delay_ping=float(f["echo_lr_asymmetry"] > 0.08),
        reverb_rt60=f["rt60_50"], reverb_mix=float(np.clip(10**(f["tail_db_50"] / 20), 0, .8)),
        harmony_interval=f["interval_best"], harmony_above=float(f["interval_best"] > 0),
        harmony_scale=0.0,
    )
    return result


def tree_predict(tree: list[list[float]], x: list[float]) -> float:
    index = 0
    for _ in range(len(tree)):
        feature, threshold, left, right, value = tree[index]
        if feature == -2:
            return value
        index = int(left if x[int(feature)] <= threshold else right)
    raise ValueError("Invalid calibration tree")


def calibrated_estimates(f: dict[str, float], model: dict[str, Any]) -> dict[str, float]:
    """Evaluate plain JSON trees; loading never executes serialized Python code."""
    if model.get("schema") != SCHEMA or model["features"] != sorted(f):
        raise ValueError("Calibration schema or feature mismatch")
    x = [f[name] for name in model["features"]]
    result = {
        name: float(np.mean([tree_predict(tree, x) for tree in trees]))
        for name, trees in model["targets"].items()
    }
    signal = signal_estimates(f)
    for target, method in model.get("target_methods", {}).items():
        if method == "signal":
            result[target] = signal[target]
        elif method == "prior":
            result[target] = model["priors"][target]
    fusion = model.get("echo_fusion")
    direct = result.get("delay_peak_valid", 0)
    whiten = result.get("delay_whiten_valid", 0)
    if fusion == "dual" and whiten > direct and whiten >= .5:
        result["delay_ms"] = f["echo_whiten_ms"]
    elif fusion in ("dual", "fused") and direct >= .5:
        result["delay_ms"] = f["echo_ms"]
    if model.get("harmony_joint_method"):
        mode, interval = joint_harmony_choice(
            f, result, model["harmony_joint_method"],
            model["harmony_variation"], model["harmony_confidence"],
        )
        result["harmony_scale"] = float(mode)
        result["harmony_above"] = float(interval > 0)
        result["harmony_interval"] = float(interval)
        result["harmony_abs"] = float(abs(interval))
    elif "harmony_abs" in result:
        scale = result.get("harmony_scale", 0) >= .5
        candidates = (2, 4) if scale else (3, 4, 7)
        magnitude = min(candidates, key=lambda n: abs(result["harmony_abs"] - n))
        result["harmony_interval"] = float(magnitude if result["harmony_above"] >= .5
                                           else -magnitude)
    return result


def note_value(delay_ms: float, bpm: float | None) -> dict[str, Any] | None:
    if bpm is None:
        return None
    if not math.isfinite(bpm) or bpm <= 0:
        raise ValueError("BPM must be positive")
    candidates = [(f"1/{den}{suffix}", 240000 / (bpm * den) * ratio)
                  for den in (1, 2, 4, 8, 16, 32, 64)
                  for suffix, ratio in (("", 1), ("T", 2/3), ("D", 1.5))]
    name, ms = min(candidates, key=lambda pair: abs(math.log(pair[1] / max(delay_ms, 1))))
    return {"note": name, "note_ms": ms, "relative_error": abs(delay_ms - ms) / ms}


def preset_fields(
    p: dict[str, float], key: int | None = None, thresholds: dict[str, float] | None = None,
    key_mode: str = "major",
) -> dict[str, str]:
    """Translate detected effects to unique or tag-qualified binary-preset fields."""
    def active(name: str) -> bool:
        return p.get(name, 0) >= (thresholds or {}).get(name, .5)

    def put(name: str, value: float, lo: float, hi: float) -> None:
        fields[name] = f"{min(hi, max(lo, value)):.5g}"

    def flag(name: str, value: bool) -> None:
        fields[name] = str(value).lower()

    fields: dict[str, str] = {}
    known_scale = "2" if key_mode == "minor" else "1"
    for name, field in (
        ("reverb", "reverbActive"), ("delay", "delayActive"), ("doubler", "doublerActive"),
        ("chorus", "modulationActive"), ("tune", "tuneActive"), ("sat", "colourActive"),
        ("comp", "compressorActive"), ("eq", "EQActive"),
    ):
        flag(field, active(name))
    flag("postFXParameters.sectionActive", True)
    flag("correctionParameters.sectionActive", True)
    flag("harmonizerParameters.sectionActive", active("harmony"))
    # The candidate excludes these unmeasured color modules; leave output protection intact.
    for field in ("gateActive", "targetEQActive", "deesserActive"):
        flag(field, False)
    if active("reverb"):
        fields.update(reverbType="0", reverbDuckActive="false",
                      reverbLowCutFrequency="20", reverbHighCutFrequency="16000")
        put("reverbDecay", p.get("reverb_decay", 0.35), 0, 1)
        put("reverbAmountMain", p.get("reverb_mix", .25), 0, 1)
        put("reverbPreDelay", p.get("reverb_pre_ms", 20), 1, 200)
    if active("delay"):
        fields.update(delayType="0", delaySync="false", delayDuckActive="false",
                      delayModulation="0", delayDrive="0", delayWidth="100",
                      delayLowCutFrequency="20", delayHighCutFrequency="16000")
        put("delayTime", p.get("delay_ms", 350), 27, 3000)
        put("delayFeedback", p.get("delay_feedback", .3), 0, 1)
        put("delayAmountMain", p.get("delay_mix", .3), 0, 1)
        flag("delayPingPongActive", p.get("delay_ping", 0) >= .5)
    if active("doubler"):
        put("doublerSpread", p.get("doubler_spread", .5) * 100, 0, 100)
        put("doublerLevel", p.get("doubler_db", -8), -40, 12)
    if active("chorus"):
        fields.update(modulationType="0", modulationSync="false", modulationRate="0.712")
        put("modulationDepth", p.get("chorus_depth", .5), 0, 1)
        put("modulationAmountMain", p.get("chorus_mix", .3), 0, 1)
        put("modulationWidth", p.get("chorus_width", .7) * 100, 0, 100)
    if active("harmony"):
        # Only a supplied key warrants a diatonic preset. Otherwise use the measured
        # chromatic candidate, not an invented song key.
        diatonic = key is not None and p.get("harmony_scale", 0) >= .5
        interval = p.get("harmony_interval", 0)
        fields.update({"parameters.scale": known_scale if diatonic else "0", "midiMode": "false",
                       "harmonizerWidth": "1", "harmonizerLevel": ".65", "diLevel": "0"})
        if diatonic:
            assert key is not None
            fields["parameters.key"] = str((key + 3) % 12)
        for pair in range(1, 5):
            for voice in (1, 2):
                flag(f"voicePair{pair}.voice{voice}Active", pair == 1 and voice == 1)
        fields.update({"voicePair1.voicePairLinked": "false",
                       "voicePair1.voice1Octave": "1",
                       "voicePair1.voice1Level": "-9", "voicePair1.voice1Pan": "-0.5"})
        if diatonic:
            put("voicePair1.voice1Interval", round(interval), -7, 7)
        else:
            if p.get("harmony_scale", 0) >= .5:
                interval *= 12 / 7
            put("voicePair1.voice1ChromaticInterval", round(interval), -12, 12)
    if active("tune"):
        fields.update(tuneRetune="true", tuneTolerance="0", tuneHumanize="0")
        if not active("harmony"):
            fields["parameters.scale"] = known_scale if key is not None else "0"
            if key is not None:
                fields["parameters.key"] = str((key + 3) % 12)
        put("tuneSpeed", p.get("tune_strength", .4), 0, 1)
    if active("sat"):
        fields.update(colourFlavour="1", colourMix="1", colourOutput="0")
        put("colourGain", p.get("sat_gain", .3), 0, 1)
    if active("comp"):
        fields.update(compressorType="0", la2aGain=".4", la2aOutput="0", la2aMode="0")
        put("la2aPeakReduction", p.get("comp_amount", .35), 0, 1)
    if active("eq"):
        fields.update(EQGainScale="100", EQOutput="0")
        for band in ("HighPass", "LowPass", "LowShelf", "1", "2", "3", "4"):
            flag(f"EQBand{band}.bandBypassed", True)
        fields["EQBandHighShelf.bandBypassed"] = "false"
        put("EQBandHighShelf.EQFrequency", p.get("eq_shelf_hz", 4420), 20, 20000)
        put("EQBandHighShelf.EQGain", p.get("eq_tilt_db", 0), -24, 24)
    return fields


def analyze(
    audio: FloatArray, model: dict[str, Any] | None = None, bpm: float | None = None,
    key: int | None = None, key_mode: str = "major",
) -> dict[str, Any]:
    measured = features(audio)
    refined = model is not None and model.get("schema") == 4
    base_model = model["base"] if refined and model is not None else model
    predictions = (signal_estimates(measured) if base_model is None
                   else calibrated_estimates(measured, base_model))
    if refined and model is not None:
        from vocal_fx_refinement import head_predict, quantisation

        extra = quantisation(audio)
        evidence = {**measured, **extra, **{f"base_{k}": v for k, v in predictions.items()}}
        for target in ("tune", "tune_strength"):
            if target in model["heads"]:
                predictions[target] = head_predict(evidence, model["heads"][target])
        measured.update(extra)
    thresholds = {} if base_model is None else dict(base_model.get("thresholds", {}))
    if refined and model is not None and "tune" in model["heads"]:
        thresholds["tune"] = model["thresholds"].get("tune", .5)
    decisions = {effect: predictions.get(effect, 0) >= thresholds.get(effect, .5)
                 for effect in EFFECTS}
    methods = dict(base_model.get("target_methods", {})) if base_model else {}
    if base_model and base_model.get("harmony_joint_method"):
        for target in ("harmony_scale", "harmony_above", "harmony_interval", "harmony_abs"):
            methods[target] = f"joint-{base_model['harmony_joint_method']}"
    if refined and model is not None:
        for target in ("tune", "tune_strength"):
            if target in model["heads"]:
                methods[target] = f"measured-calibrated-{model['heads'][target]['method']}"
    return {
        "schema": 4 if refined else SCHEMA,
        "method": "signal-only" if model is None else "calibrated",
        "measurements": measured, "estimates": predictions, "presence": decisions,
        "parameter_methods": methods,
        "delay_note": note_value(predictions.get("delay_ms", 0), bpm)
        if decisions["delay"] else None,
        "mantra_fields": preset_fields(predictions, key, thresholds, key_mode),
        "human_listening": "pending",
        "limitations": [
            "Blind effect settings are not uniquely identifiable from a processed vocal.",
            "Scores are candidate evidence, not probabilities of original processing.",
            "Vocal variation, backing vocals, room sound and separation leaks can mimic FX.",
            "Absent estimates are unmeasured; inactive fields are audition starting choices.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stem", type=Path)
    parser.add_argument("output", type=Path, help="New JSON report")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--bpm", type=float)
    parser.add_argument("--key", type=int, choices=range(12), help="Known song root, C=0")
    parser.add_argument("--key-mode", choices=("major", "minor"), default="major",
                        help="Known Major or Natural Minor scale")
    args = parser.parse_args()
    model = json.loads(args.calibration.read_text()) if args.calibration else None
    audio = read_audio(args.stem, args.start, args.duration)
    if args.key is None and args.key_mode == "minor":
        parser.error("--key-mode minor requires --key")
    result = analyze(audio, model, args.bpm, args.key, args.key_mode)
    with args.stem.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    calibration_hash = None
    if args.calibration:
        with args.calibration.open("rb") as stream:
            calibration_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    result.update(source=str(args.stem.resolve()), source_sha256=source_hash, start=args.start,
                  duration=audio.shape[1] / RATE, bpm=args.bpm, key=args.key,
                  calibration_sha256=calibration_hash,
                  calibration=str(args.calibration.resolve()) if args.calibration else None)
    if result["schema"] == 4 or args.key_mode == "minor":
        result["key_mode"] = args.key_mode if args.key is not None else None
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
