"""Additional blind vocal measurements and portable schema-4 calibration."""

from __future__ import annotations

from typing import Any

import numpy as np

from vocal_fx import HARMONY_CLASSES, RATE, FloatArray, pitch_track, quantiles, windows

BANDS = (100, 160, 250, 400, 630, 1000, 1600, 2000, 2500, 3150, 4000,
         5000, 6300, 7600)
MAJOR = (0, 2, 4, 5, 7, 9, 11)
NATURAL_MINOR = (0, 2, 3, 5, 7, 8, 10)


def spectral_envelope(audio: FloatArray) -> dict[str, float]:
    """Level-independent long-term band energy and within-phrase spectral variation."""
    x = audio.mean(axis=0)
    chunks = windows(x, 1024, 512)
    power = np.mean(chunks**2, axis=1)
    active = power > max(1e-15, float(power.max()) * .004)
    spectrum = abs(np.fft.rfft(chunks[active] * np.hanning(1024)))**2
    freq = np.fft.rfftfreq(1024, 1 / RATE)
    ref = spectrum[:, (freq >= 250) & (freq < 2500)].sum(axis=1)
    result = {}
    for low, high in zip(BANDS[:-1], BANDS[1:], strict=True):
        band = spectrum[:, (freq >= low) & (freq < high)].sum(axis=1)
        norm = np.maximum(ref, 1e-15)
        ratio = 10 * np.log10(np.maximum(band / norm, 1e-10))
        for q, value in zip((10, 50, 90), quantiles(ratio), strict=True):
            result[f"ltas_{low}_{q}"] = value
        result[f"ltas_{low}_mean"] = float(
            10 * np.log10(max(1e-10, float(band.sum()) / max(float(ref.sum()), 1e-15)))
        )
    return result


def quantisation(audio: FloatArray) -> dict[str, float]:
    """Measure near-grid F0 occupancy and dwell at two observation lengths.

    Low-band normalized autocorrelation ignores much of the residual high-frequency
    accompaniment; octave mistakes have the same fractional MIDI pitch.
    """
    mid = audio.mean(axis=0)
    result: dict[str, float] = {}
    for length in (640, 1280):
        midi, active = grid_track(mid, length)
        cents = abs(midi - np.rint(midi)) * 100
        stable = np.zeros(len(midi), dtype=bool)
        stable[1:] = (abs((np.diff(midi) + 6) % 12 - 6) < .18) & active[:-1] & active[1:]
        for name, mask in (("voiced", active), ("stable", stable)):
            observed = cents[mask]
            prefix = f"grid_{length}_{name}"
            result[f"{prefix}_coverage"] = float(mask.mean())
            for q, value in zip((10, 50, 90), quantiles(observed), strict=True):
                result[f"{prefix}_q{q}"] = value
            for radius in (3, 6, 10, 15, 25):
                result[f"{prefix}_within{radius}"] = (
                    float((observed < radius).mean()) if len(observed) else 0.
                )
            result[f"{prefix}_coherence"] = (
                float(abs(np.mean(np.exp(2j * np.pi * midi[mask])))) if len(observed) else 0.
            )
        for radius in (6, 15):
            narrow = (cents < radius) & active
            same = (np.rint(midi[1:]) - np.rint(midi[:-1])) % 12 == 0
            pairs = narrow[:-1] & narrow[1:] & same
            result[f"grid_{length}_dwell{radius}"] = float(
                pairs.sum() / max(1, (active[:-1] & active[1:]).sum())
            )
    return result


def grid_track(mid: FloatArray, length: int) -> tuple[FloatArray, np.ndarray]:
    frames = windows(mid, length, 160)
    power = np.mean(frames**2, axis=1)
    freq = np.fft.rfftfreq(length, 1 / RATE)
    spectrum = np.fft.rfft(frames, axis=1)
    spectrum[:, freq > 2600] = 0
    filtered = np.fft.irfft(spectrum, length, axis=1)
    midi, confidence = pitch_track(filtered)
    active = (power > max(1e-15, float(power.max()) * .004)) & (confidence > .75)
    return midi, active


def interval_histogram(audio: FloatArray) -> FloatArray:
    """Joint lead pitch class and signed side-minus-lead interval histogram."""
    left, right = audio
    mid, side = (left + right) / 2, (left - right) / 2
    frames = [windows(x, 1024, 320) for x in (mid, side, left, right)]
    powers = [np.mean(f**2, axis=1) for f in frames]
    (_, mc), (sm, sc), (lp, lc), (rp, rc) = [pitch_track(f) for f in frames]
    quiet_left = powers[2] < powers[3]
    lead = np.where(quiet_left, lp, rp)
    confidence = np.where(quiet_left, lc, rc)
    delta = sm - lead
    rounded = np.rint(delta).astype(int)
    valid = ((powers[0] > max(1e-15, float(powers[0].max()) * .004))
             & (mc > .66) & (sc > .6) & (confidence > .6)
             & (powers[1] > powers[0] * .001) & (abs(delta - rounded) < .48)
             & (abs(rounded) <= 24))
    hist = np.zeros((12, 49))
    np.add.at(hist, (np.rint(lead[valid]).astype(int) % 12, rounded[valid] + 24), 1)
    return hist / max(1., float(hist.sum()))


def harmony_histogram_scores(
    hist: FloatArray, key: int | None, key_mode: str = "major",
) -> dict[str, float]:
    """Compare interval occupancy per lead degree under fixed and scale hypotheses."""
    classes = np.arange(12)
    intervals = np.arange(-24, 25)
    scale = NATURAL_MINOR if key is not None and key_mode == "minor" else MAJOR
    degree_mass = hist.sum(axis=1)
    # Rare but consistently sung degrees can distinguish a diatonic third/fifth.
    weights = np.minimum(degree_mass / .025, 1.)
    balanced = hist * (weights / np.maximum(degree_mass, 1e-12))[:, None]
    balanced /= max(float(balanced.sum()), 1e-12)
    result: dict[str, float] = {}
    for mode, interval in HARMONY_CLASSES:
        name = f"hist_{mode}_{interval}"
        if mode == 0:
            expected = np.full(12, interval)
            alias = (intervals[None, :] - expected[:, None]) % 12 == 0
            exact = intervals[None, :] == expected[:, None]
            result[name] = float((hist * (.9 * alias + .1 * exact)).sum())
            result[name + "_change"] = 0.
            result[name + "_balanced"] = float((balanced * alias).sum())
            continue
        best_score, best_change, best_balanced = 0., 0., 0.
        for tonic in (range(12) if key is None else (key,)):
            notes = (np.arange(-2, 3)[:, None] * 12 + np.array(scale) + tonic).ravel()
            nearest = np.argmin(abs(classes[:, None] - notes[None, :]), axis=1)
            target = notes[nearest + interval]
            membership = ((classes - tonic) % 12)
            in_scale = np.isin(membership, scale)
            for expected in (target - notes[nearest], target - classes):
                alias = (intervals[None, :] - expected[:, None]) % 12 == 0
                exact = intervals[None, :] == expected[:, None]
                score = float((hist * (.9 * alias + .1 * exact)).sum())
                # Unknown roots need support from sung degrees; do not assert a key.
                if key is None:
                    score *= .85 + .15 * float(hist[in_scale].sum())
                support = (hist * alias).sum(axis=1)
                shifts = np.array([support[expected == n].sum() for n in np.unique(expected)])
                change = float(shifts.sum() - shifts.max())
                if (score, change) > (best_score, best_change):
                    best_score, best_change = score, change
                    best_balanced = float((balanced * alias).sum())
        result[name], result[name + "_change"] = best_score, best_change
        result[name + "_balanced"] = best_balanced
    return result


def harmony_mode_evidence(
    scores: dict[str, float], baseline: dict[str, float],
) -> tuple[dict[str, float], int, int]:
    """Compare the two modes inside the baseline's signed third/fifth family."""
    interval = int(baseline["harmony_interval"])
    direction = 1 if interval > 0 else -1
    fifth = abs(interval) == (4 if baseline["harmony_scale"] else 7)
    steps = direction * (4 if fifth else 2)
    options = (direction * 7,) if fifth else (direction * 3, direction * 4)
    chromatic = max(options, key=lambda n: scores[f"hist_0_{n}"])
    major, fixed = f"hist_1_{steps}", f"hist_0_{chromatic}"
    return ({
        "fit_delta": scores[major] - scores[fixed],
        "balanced_delta": scores[major + "_balanced"] - scores[fixed + "_balanced"],
        "major_fit": scores[major],
        "chromatic_fit": scores[fixed],
        "variation": scores[major + "_change"],
        "base_major": baseline[f"harmony_class_1_{steps}"],
        "base_chromatic": sum(baseline[f"harmony_class_0_{n}"] for n in options),
        "fifth": float(fifth),
    }, chromatic, steps)


def measurements(audio: FloatArray) -> tuple[dict[str, float], FloatArray]:
    return {**spectral_envelope(audio), **quantisation(audio)}, interval_histogram(audio)


def dry_ratio(f: dict[str, float], prior: dict[str, Any]) -> dict[str, float]:
    """Predict the dry LTAS from unboosted lower bands and compare upper-band ratios."""
    low = np.asarray([f[k] for k in prior["inputs"]])
    expected = (low - prior["center"]) @ np.asarray(prior["coefficients"]) + prior["intercept"]
    observed = np.asarray([f[k] for k in prior["outputs"]])
    return {f"ratio_{name}": float(value)
            for name, value in zip(prior["outputs"], observed - expected, strict=True)}


def head_predict(f: dict[str, float], head: dict[str, Any]) -> float:
    """Evaluate a fitted linear head or a portable forest."""
    from vocal_fx import tree_predict

    x = np.array([f[k] for k in head["features"]])
    if "trees" in head:
        value = float(np.mean([tree_predict(tree, x.tolist()) for tree in head["trees"]]))
    else:
        value = float(((x - head["center"]) / head["scale"]) @ head["weights"]
                      + head["intercept"])
    return float(np.clip(value, *head["range"]))


def refine(
    f: dict[str, float], extra: dict[str, float], hist: FloatArray,
    baseline: dict[str, float], model: dict[str, Any], key: int | None,
    key_mode: str = "major",
) -> tuple[dict[str, float], dict[str, float]]:
    ratio = dry_ratio(extra, model["dry_prior"])
    evidence = {**f, **extra, **ratio, **{f"base_{k}": v for k, v in baseline.items()}}
    result = dict(baseline)
    result.setdefault("eq_shelf_hz", 4420.)
    for target, head in model["heads"].items():
        result[target] = head_predict(evidence, head)
    scores = harmony_histogram_scores(hist, key, key_mode)
    policy = model["harmony_known" if key is not None else "harmony_unknown"]
    if "head" in policy:
        mode_features, chromatic, steps = harmony_mode_evidence(scores, baseline)
        score = head_predict(mode_features, policy["head"])
        old_mode = int(baseline["harmony_scale"])
        threshold = policy.get("to_chromatic" if old_mode else "to_scale",
                               policy.get("threshold", .5))
        mode = int(score >= threshold)
        if mode != int(baseline["harmony_scale"]):
            interval = steps if mode else chromatic
            result.update(harmony_scale=float(mode), harmony_interval=float(interval),
                          harmony_above=float(interval > 0), harmony_abs=float(abs(interval)))
    elif policy["enabled"]:
        chromatic = max((i for m, i in HARMONY_CLASSES if not m),
                        key=lambda i: scores[f"hist_0_{i}"])
        scale = max((i for m, i in HARMONY_CLASSES if m),
                    key=lambda i: scores[f"hist_1_{i}"])
        chromatic_score = scores[f"hist_0_{chromatic}"]
        scale_score = scores[f"hist_1_{scale}"]
        change = scores[f"hist_1_{scale}_change"]
        current = f"hist_{int(baseline['harmony_scale'])}_{int(baseline['harmony_interval'])}"
        if (change >= policy["variation"] and scale_score >= policy["support"]
                and scale_score > max(chromatic_score, scores.get(current, 0))
                + policy["margin"]):
            result.update(harmony_scale=1., harmony_interval=float(scale),
                          harmony_above=float(scale > 0), harmony_abs=float(abs(scale)))
    return result, {**extra, **ratio, **scores}
