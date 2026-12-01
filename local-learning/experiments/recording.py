"""Measure recording-grid error on generated rhythms with known source offsets."""

from pathlib import Path

import numpy as np
import soundfile as sf
from common import Json, file_hash, match_times, use_project
from scipy import signal

PROJECT = use_project("recording-timeline")

from recording_timeline.audio import decode_reference
from recording_timeline.bundle import prepare
from recording_timeline.features import RATE

SOURCE_RATE = 44100
TOLERANCE = 0.070
SOURCE_FILES = (
    "recording_timeline/audio.py",
    "recording_timeline/bundle.py",
    "recording_timeline/clock_features.py",
    "recording_timeline/features.py",
    "recording_timeline/file_identity.py",
    "recording_timeline/legacy_audio.py",
    "recording_timeline/recording_manifest.py",
    "recording_timeline/rhythm.py",
    "recording_timeline/section_features.py",
    "recording_timeline/sections.py",
)


def rhythm(case: Json, folder: Path) -> tuple[list[float], Path]:
    rng = np.random.default_rng(case["seed"])
    meter = case["meter"]
    interval = 60 / case["bpm"]
    beat_count = meter * 8
    spacing = np.full(beat_count, interval)
    if case["mode"] == "drift":
        # Four bars drift toward a second tempo, followed by a reset to the opening tempo.
        drift = rng.choice([-1, 1]) * rng.uniform(0.15, 0.24)
        spacing *= (
            1
            + drift
            * np.r_[np.linspace(0, 1, beat_count // 2), np.zeros(beat_count // 2)]
        )
    first = rng.uniform(0.34, 0.48)
    beats = first + np.r_[0.0, np.cumsum(spacing[:-1])]
    duration = float(beats[-1] + 0.59 * spacing[-1])
    trim_samples = case["trim_samples"]
    audio = rng.normal(0, 0.00004, round(duration * SOURCE_RATE) + trim_samples)
    pulse_t = np.arange(round(0.073 * SOURCE_RATE)) / SOURCE_RATE
    hat_t = np.arange(round(0.031 * SOURCE_RATE)) / SOURCE_RATE
    for i, (beat, step) in enumerate(zip(beats, spacing, strict=True)):
        accent = 1 if i % meter == 0 else rng.uniform(0.43, 0.70)
        kick = np.sin(2 * np.pi * (65 * pulse_t + 0.2 * (1 - np.exp(-70 * pulse_t))))
        texture = rng.normal(0, 1, len(pulse_t))
        idx = trim_samples + round(float(beat) * SOURCE_RATE)
        attack = accent * (0.34 * kick + 0.13 * texture) * np.exp(-55 * pulse_t)
        audio[idx : idx + len(attack)] += attack
        j = idx + round(step / 2 * SOURCE_RATE)
        if j + len(hat_t) < len(audio):
            audio[j : j + len(hat_t)] += rng.normal(0, 0.04, len(hat_t)) * np.exp(
                -90 * hat_t
            )
    if case["mode"] == "pickup":
        idx = trim_samples + round((first - interval / 2) * SOURCE_RATE)
        audio[idx : idx + len(hat_t)] += rng.normal(0, 0.06, len(hat_t)) * np.exp(
            -90 * hat_t
        )
    path = folder / "rhythm.wav"
    sf.write(path, audio, SOURCE_RATE, subtype="PCM_24")
    return list(map(float, beats)), path


def grid(manifest: Json) -> tuple[list[float], list[float]]:
    bars = [bar for bar in manifest["timeline"]["bars"] if bar["kind"] == "measure"]
    return [t for bar in bars for t in bar["beats"]], [bar["start"] for bar in bars]


def refine_grid(samples: np.ndarray, initial: list[float], preset: Json) -> list[float]:
    """Follow strong nearby bass attacks while bounding beat-interval changes."""
    from scipy.ndimage import uniform_filter1d

    low = signal.sosfilt(signal.butter(3, 140, fs=RATE, output="sos"), samples)
    step = max(1, round(RATE * 0.004))
    power = np.maximum(uniform_filter1d(low**2, size=step * 3), 0)[::step]
    onset = np.maximum(np.diff(np.sqrt(power), prepend=0), 0)
    peaks, _ = signal.find_peaks(
        onset,
        height=max(float(np.max(onset)) * 0.20, 0.0003),
        distance=round(0.12 * RATE / step),
    )
    attack_times = peaks * step / RATE
    if len(initial) < 5 or len(attack_times) < 5:
        return initial

    spacing = float(np.median(np.diff(initial[:8])))
    # Repeating kick evidence can identify a likely octave error in the autocorrelation.
    low_period = float(np.median(np.diff(attack_times[: min(10, len(attack_times))])))
    if 0.29 <= low_period <= 1.08 and 0.44 <= low_period / spacing <= 2.45:
        spacing = low_period
    first_index = int(np.argmin(abs(attack_times - initial[0])))
    if abs(attack_times[first_index] - initial[0]) > 0.30 * spacing:
        return initial
    times = [float(attack_times[first_index])]
    for attack in attack_times[first_index + 1 :]:
        elapsed = float(attack - times[-1])
        if elapsed < spacing * (1 - preset["radius"]):
            continue
        while elapsed > spacing * (1 + preset["radius"]):
            times.append(times[-1] + spacing)
            elapsed = float(attack - times[-1])
        if elapsed >= spacing * (1 - preset["radius"]):
            times.append(float(attack))
            spacing += preset["smoothing"] * (elapsed - spacing)
    return times


def score(
    truth: list[float],
    meter: int,
    beats: list[float],
    bars: list[float],
    clock_error: int,
) -> Json:
    def measure(expected: list[float], predicted: list[float]) -> Json:
        pairs = match_times(expected, predicted, TOLERANCE)
        errors = [abs(expected[a] - predicted[b]) * 1000 for a, b in pairs]
        return {
            "count": len(pairs),
            "misses": len(expected) - len(pairs),
            "extras": len(predicted) - len(pairs),
            "f1": 2 * len(pairs) / (len(expected) + len(predicted)),
            "mae_ms": float(np.mean(errors)) if errors else None,
        }

    beat = measure(truth, beats)
    downbeat = measure(truth[::meter], bars)
    return {
        "score": 0.65 * beat["f1"] + 0.35 * downbeat["f1"],
        "metrics": {
            "beat_f1": beat["f1"],
            "downbeat_f1": downbeat["f1"],
            "clock": float(clock_error == 0),
        },
        "beats": beat,
        "downbeats": downbeat,
        "offset_error_samples": clock_error,
        "beat_positions": beats,
        "downbeat_positions": bars,
    }


DEFAULT_BASELINE = {"method": "current-grid"}


def selected_grid(
    settings: Json,
    samples: np.ndarray,
    beats: list[float],
    bars: list[float],
    meter: int,
) -> tuple[list[float], list[float]]:
    if settings == DEFAULT_BASELINE:
        return beats, bars
    if (
        set(settings) != {"method", "radius", "smoothing"}
        or settings["method"] != "bass-attack-following"
        or not 0.12 <= settings["radius"] <= 0.45
        or not 0 < settings["smoothing"] <= 1
    ):
        raise ValueError("Unsupported recording-grid preset")
    refined = refine_grid(samples, beats, settings)
    return refined, refined[::meter]


def run(case: Json, baseline: Json, candidate: Json, folder: Path) -> Json:
    truth, path = rhythm(case, folder)
    offset = case["trim_samples"] / SOURCE_RATE
    rows = []
    prepared = []
    original_audio, _ = sf.read(path)
    for label in ("baseline", "baseline-replay"):
        manifest = prepare(
            folder / label,
            title="Generated rhythm",
            original=path,
            start=offset,
            meter=case["meter"],
        )
        beats, bars = grid(manifest)
        sample_path = folder / label / "audio.flac"
        samples = decode_reference(sample_path)
        # Verify the declared source offset against the corresponding decoded samples.
        source_start = round(offset * SOURCE_RATE)
        audio, _ = sf.read(sample_path, always_2d=True)
        span = min(len(audio), len(original_audio) - source_start, 2 * SOURCE_RATE)
        expected = original_audio[source_start : source_start + span]
        actual = audio[:span, 0]
        if np.max(abs(expected * (10 ** (-4 / 20)) * (2**-0.5) - actual)) > 2e-5:
            raise ValueError(
                "Declared trim offset does not match the prepared audio samples"
            )
        prepared.append((samples, beats, bars))
        beats, bars = selected_grid(baseline, samples, beats, bars, case["meter"])
        clock_error = (
            round(manifest["source"]["trim_offset_seconds"] * SOURCE_RATE)
            - case["trim_samples"]
        )
        scores = score(truth, case["meter"], beats, bars, clock_error)
        rows.append(
            scores
            | {
                "audio_sha256": manifest["audio"]["sha256"],
                "timeline_revision": manifest["timeline_revision"],
            }
        )
    samples, beats, bars = prepared[0]
    revised, downbeats = selected_grid(candidate, samples, beats, bars, case["meter"])
    result = score(
        truth,
        case["meter"],
        revised,
        downbeats,
        rows[0]["offset_error_samples"],
    )
    deliberately_wrong = [time + TOLERANCE * 2 for time in truth]
    wrong = score(
        truth,
        case["meter"],
        deliberately_wrong,
        deliberately_wrong[:: case["meter"]],
        1,
    )
    if wrong["score"] >= 0.5 or wrong["metrics"]["clock"] != 0:
        raise ValueError(
            "Recording evaluator accepted deliberately shifted beats or offset"
        )
    return {
        "case": case,
        "input_sha256": file_hash(path),
        "labels": {
            "beats": truth,
            "downbeats": truth[:: case["meter"]],
            "trim_samples": case["trim_samples"],
        },
        "baseline": rows[0],
        "baseline_repeat": rows[1],
        "candidate": result,
        "negative_control_score": wrong["score"],
    }
