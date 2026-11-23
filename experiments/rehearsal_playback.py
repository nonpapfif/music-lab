"""Benchmark fixed-delay alignment of playback returns made from real recordings."""

import argparse
import hashlib
import math
import platform
from copy import deepcopy
from pathlib import Path

import numpy as np
import scipy
import soundfile as sf
from common import (
    Json,
    average,
    canonical,
    file_hash,
    fingerprint,
    load,
    paired_metrics,
)
from rehearsal import PROJECT, apply_gate, review
from rehearsal_review import Audio
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, correlate, resample_poly, sosfiltfilt

HERE = Path(__file__).resolve().parent
SPEC = HERE / "specs/rehearsal-playback-v1.json"
RATE = 22050
NOMINAL = 2 * RATE
PASSAGE = 8 * RATE
KNOWN = ("gain", "polarity-bandlimit", "bandlimit-bleed")
NEGATIVE = ("silence", "unrelated", "shared-envelope")


def source_revisions() -> dict[str, str]:
    return {
        str(path): file_hash(path)
        for path in (
            Path(__file__),
            HERE / "common.py",
            HERE / "rehearsal.py",
            PROJECT / "rehearsal_review.py",
        )
    }


def runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "soundfile": sf.__version__,
    }


def source_audio(source: Json) -> Audio:
    path = Path(source["path"])
    if file_hash(path) != source["sha256"]:
        raise ValueError(f"Source digest mismatch: {source['group']}")
    with sf.SoundFile(path) as stream:
        rate = stream.samplerate
        stream.seek(round((source["start_seconds"] - 1) * rate))
        audio = stream.read(10 * rate, dtype="float64", always_2d=True)
    if len(audio) != 10 * rate or not np.isfinite(audio).all():
        raise ValueError(f"Unusable passage: {source['group']}")
    factor = math.gcd(rate, RATE)
    return resample_poly(audio, RATE // factor, rate // factor, axis=0)


def fixture(reference: Audio, decoy: Audio, case: Json) -> tuple[Audio, Audio, int | None]:
    mode = case["mode"]
    shift = case["insertion_samples"]
    known = shift if mode in KNOWN else None
    if mode == "silence":
        signal = np.zeros_like(reference)
    elif mode == "unrelated":
        signal = decoy
    elif mode == "shared-envelope":
        width = round(RATE * 0.016)
        power_ref = uniform_filter1d(np.mean(reference**2, axis=1), width)
        power_decoy = uniform_filter1d(np.mean(decoy**2, axis=1), width)
        floor = max(1e-10, float(np.mean(power_decoy)) * 0.005)
        scale = np.sqrt(np.maximum(power_ref, 0) / np.maximum(power_decoy, floor))
        signal = decoy * scale[:, None]
    else:
        signal = reference * case["gain"]
        if case["band_hz"]:
            band = butter(2, case["band_hz"], fs=RATE, btype="bandpass", output="sos")
            signal = sosfiltfilt(band, signal, axis=0)
        if case["bleed_db"] is not None:
            relative_rms = float(np.sqrt(np.mean(signal**2) / np.mean(decoy**2)))
            signal = signal + 10 ** (case["bleed_db"] / 20) * relative_rms * decoy
    take = np.zeros((len(signal) + NOMINAL, signal.shape[1]), dtype=np.float64)
    take[RATE + shift : RATE + shift + len(signal)] = signal
    return reference[RATE : RATE + PASSAGE], take, known


def waveform_offset(
    reference: Audio, take: Audio, center: int, settings: Json
) -> tuple[int | None, Json]:
    # Keep the same reference samples for every lag. Remove DC per overlapping window.
    radius = round(settings["waveform_search_ms"] * RATE / 1000)
    exclusion = max(1, round(settings["waveform_separation_ms"] * RATE / 1000))
    if center - radius < 0 or center + radius + len(reference) > len(take):
        return None, {"reason": "insufficient_overlap"}
    ref = reference.mean(axis=1)
    ref = ref - np.mean(ref)
    excerpt = take[center - radius : center + radius + len(ref)].mean(axis=1)
    prefix = np.r_[0.0, np.cumsum(excerpt)]
    prefix_sq = np.r_[0.0, np.cumsum(excerpt**2)]
    totals = prefix[len(ref) :] - prefix[: -len(ref)]
    energies = prefix_sq[len(ref) :] - prefix_sq[: -len(ref)] - totals**2 / len(ref)
    scales = np.sqrt(np.maximum(energies, 0) * float(ref @ ref))
    dots = correlate(excerpt, ref, mode="valid", method="fft")
    scores = np.divide(np.abs(dots), scales, out=np.zeros_like(dots), where=scales > 1e-12)
    np.clip(scores, 0.0, 1.0, out=scores)
    peak = int(np.argmax(scores))
    competitors = np.abs(np.arange(len(scores)) - peak) >= exclusion
    margin = float(scores[peak] - np.max(scores[competitors]))
    evidence = {
        "correlation": float(scores[peak]),
        "polarity": int(np.sign(dots[peak])),
        "margin": margin,
        "shift_from_onset_samples": peak - radius,
    }
    if (
        peak in (0, len(scores) - 1)
        or scores[peak] < settings["waveform_correlation_floor"]
        or margin < settings["waveform_margin"]
    ):
        return None, evidence
    return center + peak - radius, evidence


def refine(reference: Audio, take: Audio, onset: Json | None, settings: Json) -> Json | None:
    if onset is None:
        return None
    center = NOMINAL + round(onset["applied_delay_ms"] * RATE / 1000)
    offset, evidence = waveform_offset(reference, take, center, settings)
    if offset is None:
        return {"waveform_evidence": evidence}
    result = deepcopy(onset)
    change_ms = (offset - center) * 1000 / RATE
    result["method"] = "broadband-onset-with-waveform-alignment-v1"
    result["applied_delay_ms"] = (offset - NOMINAL) * 1000 / RATE
    errors = []
    for row in result["windows"]:
        if row["residual_ms"] is not None:
            row["residual_ms"] -= change_ms
            errors.append(abs(row["residual_ms"]))
    if errors:
        result["median_absolute_residual_ms"] = float(np.median(errors))
        result["p90_absolute_residual_ms"] = float(np.percentile(errors, 90))
    return dict(result, waveform_evidence=evidence)


def score(expected: int | None, result: Json | None) -> Json:
    delay = result.get("applied_delay_ms") if result is not None else None
    accepted = delay is not None
    error = (
        abs(round(delay * RATE / 1000) - expected)
        if delay is not None and expected is not None
        else None
    )
    correct = error is not None and error <= 0.030 * RATE
    precise = error is not None and error <= 0.001 * RATE
    withheld = not accepted and expected is None
    no_false_acceptance = not (
        (expected is None and accepted) or (error is not None and not correct)
    )
    local_errors = (
        [
            abs(delay + row["residual_ms"] - expected * 1000 / RATE)
            for row in result["windows"]
            if row["residual_ms"] is not None
        ]
        if delay is not None and expected is not None and result is not None
        else []
    )
    # Known offsets are constant across the two windows. Missing windows earn no quality.
    window_quality = round(sum(max(0, 1 - error / 30) for error in local_errors) / 2, 12)
    return {
        "accepted": accepted,
        "absolute_delay_error_samples": error,
        "absolute_delay_error_ms": error * 1000 / RATE if error is not None else None,
        "correctly_aligned": correct,
        "false_acceptance": not no_false_acceptance,
        "p90_local_error_ms": float(np.percentile(local_errors, 90)) if local_errors else None,
        "metrics": {
            "correct_positive_coverage": float(correct) if expected is not None else None,
            "no_false_acceptance": float(no_false_acceptance),
            "sub_ms_coverage": float(precise) if expected is not None else None,
            "window_quality": window_quality if expected is not None else None,
        },
        "score": (
            0.50 * float(correct) + 0.30 * float(precise) + 0.20 * window_quality
            if expected is not None
            else float(withheld)
        ),
        "analysis": result,
    }


def measure(source: Json, decoy: Json, audio: dict[str, Audio], case: Json, request: Json) -> Json:
    reference, take, expected = fixture(audio[source["group"]], audio[decoy["group"]], case)
    settings = request["baseline"]
    baseline = apply_gate(review(reference, take, RATE, NOMINAL), settings)
    replay = apply_gate(review(reference, take, RATE, NOMINAL), settings)
    candidate = refine(reference, take, baseline, request["candidate"])
    control = score(expected, {"applied_delay_ms": 9999, "windows": []})
    if control["score"] or not control["false_acceptance"]:
        raise ValueError("A deliberately wrong alignment passed the scoring control")
    return {
        "mode": case["mode"],
        "source_group": source["group"],
        "decoy_group": decoy["group"]
        if case["mode"] in ("unrelated", "shared-envelope", "bandlimit-bleed")
        else None,
        "labels": {
            "known_signed_delay_samples": expected,
            "rate": RATE,
            "nominal_take_sample": NOMINAL,
            "reference_sha256": hashlib.sha256(reference.tobytes()).hexdigest(),
            "take_sha256": hashlib.sha256(take.tobytes()).hexdigest(),
        },
        "baseline": score(expected, baseline),
        "baseline_repeat": score(expected, replay),
        "candidate": score(expected, candidate),
    }


def aggregate(rows: list[Json], field: str) -> Json:
    metrics = paired_metrics(rows, field)
    for mode in (*KNOWN, *NEGATIVE):
        mode_rows = [row for row in rows if row["mode"] == mode]
        metrics.update(
            {
                f"group.{mode}.{name}": value
                for name, value in paired_metrics(mode_rows, field).items()
            }
        )
    retained = [
        float(row[field]["correctly_aligned"])
        for row in rows
        if row["baseline"]["correctly_aligned"]
    ]
    if not retained:
        raise ValueError("There are no correctly aligned incumbent cases in this fold")
    metrics["retained_incumbent_correct_positives"] = average(retained)
    return metrics


def evaluate(request: Json, split: str) -> Json:
    data = request["input"]
    evaluation = request["evaluation"]
    if file_hash(SPEC) != data["case_manifest_sha256"]:
        raise ValueError("Unexpected rehearsal source manifest")
    spec = load(SPEC)
    revisions = source_revisions()
    runtime = runtime_versions()
    if revisions != data["source_sha256"] or runtime != data["runtime"]:
        raise ValueError("Unexpected rehearsal evaluator runtime or source revision")
    if evaluation["evaluator_id"] != f"rehearsal-playback-{fingerprint([revisions, runtime])}":
        raise ValueError("Unexpected rehearsal evaluator ID")
    artifact_path = Path(data["incumbent_artifact"])
    if (
        file_hash(artifact_path) != data["incumbent_sha256"]
        or load(artifact_path)["candidate"] != request["baseline"]
        or request["baseline"]["correlation_floor"] != request["candidate"]["correlation_floor"]
    ):
        raise ValueError("Unexpected incumbent benchmark preset")
    development = evaluation["development_groups"]
    holdout = evaluation["holdout_groups"]
    if (
        development != [row["group"] for row in spec["development"]]
        or holdout != [row["group"] for row in spec["holdout"]]
        or set(development) & set(holdout)
        or evaluation["holdout_id"] != f"recorded-playback-v1-{fingerprint(holdout)}"
    ):
        raise ValueError("Unexpected or overlapping rehearsal folds")
    source_hashes = [row["sha256"] for name in ("development", "holdout") for row in spec[name]]
    if len(source_hashes) != len(set(source_hashes)):
        raise ValueError("Duplicate audio in rehearsal source manifest")
    sources = spec[split]
    audio = {source["group"]: source_audio(source) for source in sources}
    rows = [
        measure(source, sources[(index + 1) % len(sources)], audio, case, request)
        for index, source in enumerate(sources)
        for case in spec["cases"]
    ]
    if any(row["baseline"] != row["baseline_repeat"] for row in rows):
        raise ValueError("The incumbent playback result was not repeatable")
    report: Json = {"outcome": "evaluated", "artifact": "benchmark.json"}
    for field in ("baseline", "candidate"):
        report[f"{field}_score"] = average([row[field]["score"] for row in rows])
        report[f"{field}_metrics"] = aggregate(rows, field)
        delay_errors = [
            row[field]["absolute_delay_error_ms"]
            for row in rows
            if row[field]["absolute_delay_error_ms"] is not None
        ]
        report[f"{field}_median_delay_error_ms"] = (
            float(np.median(delay_errors)) if delay_errors else None
        )
        report[f"{field}_p90_delay_error_ms"] = (
            float(np.percentile(delay_errors, 90)) if delay_errors else None
        )
    with Path(report["artifact"]).open("xb") as stream:
        stream.write(
            canonical(
                {
                    "schema": "local-benchmark-preset/v1",
                    **{
                        key: request[key]
                        for key in (
                            "project",
                            "benchmark",
                            "candidate",
                            "baseline",
                            "input",
                            "evaluation",
                        )
                    },
                    "split": split,
                    "source_groups": sources,
                    "cases": rows,
                    **report,
                }
            )
            + b"\n"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--develop", action="store_true")
    args = parser.parse_args()
    report = evaluate(load(args.request), "development" if args.develop else "holdout")
    print(canonical(report).decode())


if __name__ == "__main__":
    main()
