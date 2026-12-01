"""Benchmark a waveform check for bass activity attributed to accompaniment bleed."""

from pathlib import Path

import numpy as np
import soundfile as sf
from common import Json, average, file_hash, fingerprint, use_project
from scipy.signal import butter, correlate, correlation_lags, sosfiltfilt

PROJECT = use_project("stem-analysis")

from stem_separation.layers import RATE, Audio, measure_layers

SOURCE_FILES = ("stem_separation/layers.py", "stem_separation/attribution.py")
DEFAULT_BASELINE = {"min_waveform_correlation": 0.0}


def sine(hz: float, time: Audio, phase: float) -> Audio:
    return np.sin(2 * np.pi * hz * time + phase)


def fixture(case: Json, folder: Path) -> tuple[dict[str, Path], list[Json], list[int]]:
    rng = np.random.default_rng(case["seed"])
    mode = case["mode"]
    beat = round(case["bar_seconds"] * RATE)
    time = np.arange(beat, dtype=np.float64) / RATE
    attack = np.minimum(1, np.minimum(time, beat / RATE - time) / 0.03)
    bass, true_bass, other, drums = [], [], [], []
    bars = []
    flagged = []
    for index in range(7):
        pitch = float(rng.choice([55.0, 61.74, 65.41, 73.42, 82.41, 98.0, 110.0]))
        phase = rng.uniform(-np.pi, np.pi, 5)
        bed_amplitude = rng.uniform(0.16, 0.26)
        bed = (
            bed_amplitude
            * attack
            * (sine(pitch, time, phase[0]) + 0.25 * sine(2 * pitch, time, phase[1]))
        )
        treble = attack * 0.08 * sine(7 * pitch, time, phase[2])
        real_bass_pitch = pitch if mode == "exact-double" else pitch + rng.uniform(1.8, 5.5)
        amp = 0.75 + 0.24 * sine(rng.uniform(1.3, 3.6), time, phase[3])
        actual = 0.06 * attack * amp * sine(real_bass_pitch, time, phase[4])
        percussion = 0.003 * rng.normal(size=len(time)) * np.exp(-28 * time)
        if index in (1, 2, 3) and mode in ("direct-bleed", "filtered-bleed"):
            flagged.append(index + 1)
            actual = np.zeros_like(time)
            estimate = bed * 0.35
            if mode == "filtered-bleed":
                filters = butter(2, 150, fs=RATE, output="sos")
                delay = round(case["lag_ms"] * RATE / 1000)
                estimate = np.pad(sosfiltfilt(filters, estimate)[:-delay], (delay, 0))
        elif index in (1, 2, 3) and mode in ("drifting-double", "exact-double", "hybrid"):
            estimate = actual + (0.045 * bed if mode == "hybrid" else 0)
        else:
            # Independently prominent bass with upper partials should remain resolvable.
            actual = (
                0.13
                * attack
                * (sine(1.41 * pitch, time, phase[4]) + 0.27 * sine(5 * pitch, time, phase[1]))
            )
            estimate = actual
        bass.append(estimate)
        true_bass.append(actual)
        other.append(bed + treble)
        drums.append(percussion)
        bars.append(
            {"bar": index + 1, "start": index * beat / RATE, "end": (index + 1) * beat / RATE}
        )
    signals = {
        "bass": np.concatenate(bass),
        "true-bass": np.concatenate(true_bass),
        "other": np.concatenate(other),
        "drums": np.concatenate(drums),
    }
    paths = {name: folder / f"{name}.wav" for name in (*signals, "mix")}
    mix = signals["other"] + signals["drums"] + signals["true-bass"]
    for name, audio in {**signals, "mix": mix}.items():
        sf.write(paths[name], audio, RATE, subtype="FLOAT")
    return paths, bars, flagged


def waveform_similarity(bass: Audio, accompaniment: Audio) -> float:
    filters = butter(2, (35, 250), btype="bandpass", fs=RATE, output="sos")
    a, b = sosfiltfilt(filters, bass), sosfiltfilt(filters, accompaniment)
    peak_lag = round(0.003 * RATE)
    lags = correlation_lags(len(a), len(b))
    nearby = np.abs(lags) <= peak_lag
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator <= 1e-12:
        return 0.0
    return float(np.max(np.abs(correlate(a, b, method="fft")[nearby])) / denominator)


def observe(paths: dict[str, Path], bars: list[Json], settings: Json) -> tuple[list[int], Json]:
    if set(settings) != {"min_waveform_correlation"}:
        raise ValueError("Unsupported bass attribution preset")
    minimum = settings["min_waveform_correlation"]
    if not 0 <= minimum <= 1:
        raise ValueError("Waveform correlation floor is outside 0–1")
    b, o = (sf.read(paths[name], dtype="float64")[0] for name in ("bass", "other"))
    mapped = measure_layers(
        paths["mix"],
        {name: paths[name] for name in ("bass", "other", "drums")},
        {"bars": bars},
    )
    (bass,) = [layer for layer in mapped["layers"] if layer["layer_id"] == "bass"]
    assessed = {}
    flagged = set()
    for bar in bass["regions"]:
        if "possible_accompaniment" not in bar:
            continue
        window = slice(round(bar["start_seconds"] * RATE), round(bar["end_seconds"] * RATE))
        similarity = waveform_similarity(b[window], o[window])
        assessed[str(bar["bar"])] = similarity
        if minimum == 0 or similarity >= minimum:
            flagged.add(bar["bar"])
    return sorted(bar for bar in flagged if bar - 1 in flagged or bar + 1 in flagged), assessed


def score(expected: list[int], predicted: list[int], bars: list[Json], observations: Json) -> Json:
    reference, output = set(expected), set(predicted)
    quiet = {bar["bar"] for bar in bars} - reference
    bleed_recall = len(reference & output) / len(reference) if reference else None
    genuine_specificity = len(quiet - output) / len(quiet)
    return {
        "score": average(
            [genuine_specificity] if bleed_recall is None else [bleed_recall, genuine_specificity]
        ),
        "metrics": {"bleed_recall": bleed_recall, "genuine_bass_specificity": genuine_specificity},
        "flagged_bars": predicted,
        "waveform_similarity_by_baseline_flagged_bar": observations,
    }


def run(case: Json, baseline: Json, candidate: Json, folder: Path) -> Json:
    paths, bars, expected = fixture(case, folder)
    observed = []
    for settings in (baseline, baseline, candidate):
        predicted, similarities = observe(paths, bars, settings)
        observed.append(score(expected, predicted, bars, similarities))
    incumbent, replay, tested = observed
    return {
        "case": case,
        "input_sha256": fingerprint({name: file_hash(path) for name, path in paths.items()}),
        "labels": {"known_only_accompaniment_bars": expected, "case_bar_count": len(bars)},
        "baseline": incumbent,
        "baseline_repeat": replay,
        "candidate": tested,
    }
