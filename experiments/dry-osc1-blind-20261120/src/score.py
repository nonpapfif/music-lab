"""Score a sealed dry OSC1 estimate against an immutable target."""

import argparse
import hashlib
import hmac
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dry_host import (
    KNOB_KEYS,
    NOTES,
    SAMPLE_RATE,
    Audio,
    DryHost,
    read_wav,
    sha256,
    validate_patch,
    write_bytes,
    write_json,
    write_wav,
)
from exam import PRESET_FILE, TRUTH_SCHEMA

KNOB_TOLERANCE = 0.05
MIN_ACOUSTIC_TOLERANCE = 0.05
REPEAT_TOLERANCE_MARGIN = 0.02
REFERENCE_REPEATS = 3
MUTE_RATIO = 8.0
ABSOLUTE_RMS_FLOOR = 1e-7
SPECTRAL_NFFT = 4096
SPECTRAL_HOP = 1024
ENVELOPE_HOP = 2400
LISTEN_GAP = 0.65

Audio64 = NDArray[np.float64]


def require_digest(actual: str, expected: str, label: str) -> None:
    if not isinstance(expected, str) or not hmac.compare_digest(actual, expected):
        raise ValueError(f"{label} hash mismatch")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tone_region(audio: Audio) -> Audio:
    _, start, end = NOTES[0]
    return audio[:, round(start * SAMPLE_RATE) : round(end * SAMPLE_RATE)]


def rms(audio: Audio | Audio64) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def magnitude_distribution(audio: Audio) -> Audio64 | None:
    region = tone_region(audio)
    frames = np.lib.stride_tricks.sliding_window_view(region, SPECTRAL_NFFT, axis=1)
    frames = frames[:, ::SPECTRAL_HOP, :]
    spectrum = np.fft.rfft(frames * np.hanning(SPECTRAL_NFFT))
    power = np.mean(abs(spectrum) ** 2, axis=(0, 1))
    power[0] = 0.0
    total = float(np.sum(power))
    return power / total if total > 0 else None


def hellinger(reference: Audio64 | None, sample: Audio64 | None) -> float | None:
    if reference is None or sample is None:
        return None
    return float(np.linalg.norm(np.sqrt(reference) - np.sqrt(sample)) / math.sqrt(2))


def envelope(audio: Audio) -> Audio64:
    region = tone_region(audio)
    segments = region.reshape(2, -1, ENVELOPE_HOP)
    return np.sqrt(np.mean(np.square(segments, dtype=np.float64), axis=(0, 2)))


def audio_comparison(reference: Audio, candidate: Audio) -> dict[str, float | None]:
    ref_power, cand_power = (
        magnitude_distribution(reference),
        magnitude_distribution(candidate),
    )
    frequencies = np.fft.rfftfreq(SPECTRAL_NFFT, 1 / SAMPLE_RATE)
    ref_level, cand_level = rms(tone_region(reference)), rms(tone_region(candidate))
    ref_env, cand_env = envelope(reference), envelope(candidate)
    eps = np.finfo(float).tiny
    return {
        "spectral_hellinger": hellinger(ref_power, cand_power),
        "reference_rms": ref_level,
        "candidate_rms": cand_level,
        "candidate_relative_rms_db": 20
        * math.log10(max(cand_level, eps) / max(ref_level, eps)),
        "reference_spectral_centroid_hz": (
            float(ref_power @ frequencies) if ref_power is not None else None
        ),
        "candidate_spectral_centroid_hz": (
            float(cand_power @ frequencies) if cand_power is not None else None
        ),
        "level_matched_rms_envelope_mae": (
            float(np.mean(abs(ref_env / ref_level - cand_env / cand_level)))
            if ref_level > 0 and cand_level > 0
            else None
        ),
        "waveform_rmse_raw_phase_sensitive": rms(reference - candidate),
        "reference_peak_abs": float(np.max(np.abs(reference))),
        "candidate_peak_abs": float(np.max(np.abs(candidate))),
    }


def write_listening_audio(
    out: Path, reference: Audio, candidate: Audio, muted_rms_floor: float
) -> dict[str, Any]:
    ref_rms, cand_rms = rms(tone_region(reference)), rms(tone_region(candidate))
    inaudible = min(ref_rms, cand_rms) < muted_rms_floor
    if inaudible:
        scales = (1.0, 1.0)
    else:
        scales = (0.08 / ref_rms, 0.08 / cand_rms)
    peak = max(
        float(np.max(np.abs(audio))) * gain
        for audio, gain in zip((reference, candidate), scales, strict=True)
    )
    headroom = min(1.0, 0.95 / peak) if peak else 1.0
    ref_gain, cand_gain = (gain * headroom for gain in scales)
    ref_playback = (reference * ref_gain).astype(np.float32)
    cand_playback = (candidate * cand_gain).astype(np.float32)
    label = "shared-gain" if inaudible else "level-matched"
    write_wav(out / f"reference-{label}.wav", ref_playback)
    write_wav(out / f"candidate-{label}.wav", cand_playback)
    gap = np.zeros((2, round(LISTEN_GAP * SAMPLE_RATE)), dtype=np.float32)
    write_wav(
        out / "listen.wav", np.concatenate((ref_playback, gap, cand_playback), axis=1)
    )
    return {
        "status": "shared_gain_due_to_near_muted_audio" if inaudible else "rms_matched",
        "reference_gain": ref_gain,
        "candidate_gain": cand_gain,
        "in_listen_wav": ["reference", f"{LISTEN_GAP}s silence", "candidate"],
        "human_listening_assessed": False,
    }


def run(
    candidate: Path,
    candidate_sha256: str,
    freeze: Path,
    truth: Path,
    reference: Path,
    out: Path,
) -> dict[str, Any]:
    if out.exists():
        raise FileExistsError("Score output directory must be new")
    candidate_blob = candidate.read_bytes()
    require_digest(sha256_bytes(candidate_blob), candidate_sha256, "Sealed candidate")
    candidate_data = json.loads(candidate_blob)
    candidate_engine = candidate_data["engine"]
    candidate_knobs = validate_patch(candidate_engine, candidate_data["knobs"])

    truth_blob = truth.read_bytes()
    truth_data = json.loads(truth_blob)
    if truth_data["schema"] != TRUTH_SCHEMA:
        raise ValueError("Invalid exam truth schema")
    require_digest(sha256(freeze), truth_data["freeze_sha256"], "Freeze")
    reference_blob = reference.read_bytes()
    require_digest(
        sha256_bytes(reference_blob), truth_data["reference_sha256"], "Anonymous WAV"
    )
    preset = (truth.parent / PRESET_FILE).read_bytes()
    require_digest(
        sha256_bytes(preset), truth_data["preset_sha256"], "Reference preset"
    )

    host = DryHost()
    if host.configuration() != truth_data["render_configuration"]:
        raise ValueError("Render configuration changed between exam and score")
    reference_engine = truth_data["engine"]
    reference_knobs = validate_patch(reference_engine, truth_data["knobs"])
    ref_audio = read_wav(reference)
    require_digest(
        sha256(reference), truth_data["reference_sha256"], "Decoded anonymous WAV"
    )
    repeated = []
    for _ in range(REFERENCE_REPEATS):
        ref_repeat, ref_readback = host.render_fresh(
            reference_engine, reference_knobs, preset
        )
        if ref_readback != truth_data["vst_state_readback"]:
            raise RuntimeError("Reference preset changed on plugin reload")
        repeated.append(ref_repeat)

    candidate_preset = host.preset_bytes(candidate_engine, candidate_knobs)
    cand_audio, cand_readback = host.render_fresh(
        candidate_engine, candidate_knobs, candidate_preset
    )
    muted_rms = rms(tone_region(host.render_silence_control()))
    muted_floor = max(ABSOLUTE_RMS_FLOOR, MUTE_RATIO * muted_rms)
    acoustic = audio_comparison(ref_audio, cand_audio)
    repeats = [audio_comparison(ref_audio, sample) for sample in repeated]
    repeat_distances = [
        distance
        for take in repeats
        if (distance := take["spectral_hellinger"]) is not None
    ]
    worst_repeat = max(repeat_distances) if repeat_distances else None
    tolerance = (
        max(MIN_ACOUSTIC_TOLERANCE, worst_repeat + REPEAT_TOLERANCE_MARGIN)
        if worst_repeat is not None
        else None
    )
    distance = acoustic["spectral_hellinger"]
    if rms(tone_region(ref_audio)) < muted_floor:
        acoustic_status = "indeterminate_near_muted_reference"
    elif rms(tone_region(cand_audio)) < muted_floor:
        acoustic_status = "candidate_near_muted"
    elif (
        distance is None
        or tolerance is None
        or len(repeat_distances) != REFERENCE_REPEATS
    ):
        acoustic_status = "indeterminate_missing_spectrum"
    elif distance <= tolerance:
        acoustic_status = "within_spectral_tolerance"
    else:
        acoustic_status = "outside_spectral_tolerance"

    exact_engine = candidate_engine == reference_engine
    knob_results = []
    for index, key in enumerate(KNOB_KEYS):
        expected = truth_data["vst_state_readback"][key]
        observed = cand_readback[key]
        error = abs(expected - observed)
        knob_results.append(
            {
                "state_key": key,
                "reference_label": host.labels[reference_engine][index],
                "candidate_label": host.labels[candidate_engine][index],
                "reference_drawn": reference_knobs[index],
                "candidate_requested": candidate_knobs[index],
                "reference_vst_value": expected,
                "candidate_vst_value": observed,
                "absolute_error": error,
                "within_tolerance": error <= KNOB_TOLERANCE if exact_engine else None,
            }
        )

    out.mkdir()
    write_bytes(out / "candidate.vstpreset", candidate_preset)
    write_bytes(out / "reference-raw.wav", reference_blob)
    write_wav(out / "candidate-raw.wav", cand_audio)
    for index, sample in enumerate(repeated):
        stem = "reference-repeat" if index == 0 else f"reference-repeat-{index + 1}"
        write_wav(out / f"{stem}-raw.wav", sample)
    listening = write_listening_audio(out, ref_audio, cand_audio, muted_floor)
    result = {
        "schema": "dry-osc1-blind-score/v1",
        "candidate_sha256": candidate_sha256,
        "freeze_sha256": truth_data["freeze_sha256"],
        "truth_sha256": sha256_bytes(truth_blob),
        "reference_sha256": truth_data["reference_sha256"],
        "reference_preset_sha256": sha256_bytes(preset),
        "candidate_preset_sha256": sha256_bytes(candidate_preset),
        "reference_engine": reference_engine,
        "candidate_engine": candidate_engine,
        "engine_exact_match": exact_engine,
        "knob_absolute_tolerance": KNOB_TOLERANCE,
        "knob_results": knob_results,
        "all_parameters_within_tolerance": (
            exact_engine and all(row["within_tolerance"] for row in knob_results)
        ),
        "acoustic_measurement": {
            "status": acoustic_status,
            "candidate_vs_reference": acoustic,
            "fresh_same_preset_repeats_vs_reference": repeats,
            "same_preset_worst_spectral_hellinger": worst_repeat,
            "minimum_spectral_hellinger_tolerance": MIN_ACOUSTIC_TOLERANCE,
            "margin_above_worst_observed_repeat": REPEAT_TOLERANCE_MARGIN,
            "spectral_hellinger_tolerance": tolerance,
            "spectral_window_samples": SPECTRAL_NFFT,
            "spectral_hop_samples": SPECTRAL_HOP,
            "region": "note-on to note-off; mean Hann-windowed power, DC excluded",
            "muted_control_rms": muted_rms,
            "near_muted_rms_threshold": muted_floor,
            "limitations": (
                "Repeat spread is an observed range from three fresh loads. "
                "A similar spectrum at one pitch does not uniquely identify oscillator settings. "
                "No listening judgement or hearing threshold is inferred."
            ),
        },
        "listening_audio": listening,
        "render_configuration": truth_data["render_configuration"],
        "output_sha256": {path.name: sha256(path) for path in sorted(out.iterdir())},
    }
    write_json(out / "score.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--candidate-sha256", required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(**vars(args))
    print(
        json.dumps(
            {
                "engine_exact_match": result["engine_exact_match"],
                "all_parameters_within_tolerance": result[
                    "all_parameters_within_tolerance"
                ],
                "acoustic_status": result["acoustic_measurement"]["status"],
            }
        )
    )


if __name__ == "__main__":
    main()
