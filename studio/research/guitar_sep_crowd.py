"""Crowd-noise post-filter for the SW guitar stem (round 3 candidate family 2).

The crowd model is learned from validation ``crowd.wav`` only. It stores spectral and
phase-free modulation statistics, never a waveform or a time-aligned envelope.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage, signal

from research.guitar_sep_live import (
    BASELINE_TOLERANCE_DB,
    METRICS,
    TUNING,
    Case,
    Estimator,
    cases,
)
from research.live_round2 import SW_ID, SW_TARGETS, delivered, score
from research.separation_benchmark import RATE, Audio, dump, read_audio
from stem_separation.runtime import file_sha256

Array = NDArray[np.float64]
NPERSEG = 2048
HOP = 512
EPS = 1e-12
BAND_HZ = (250.0, 3400.0)
SMOOTH_SECONDS = 0.06
MINIMUM_SECONDS = 1.5
LEVEL_SECONDS = 1.0
ESTIMATORS = ("mixture-minimum", "remainder-minimum", "mixture-prior")
STRENGTHS = (0.5, 1.0, 2.0, 4.0)
FLOORS = (0.71, 0.5)
DEFAULT_ROOT = Path("/Volumes/external/music/experiments/accuracy-20261203/separation-sdr")
DEFAULT_OUTPUT = Path("/Volumes/external/music/experiments/accuracy-20261203/guitar-sep-live")


@dataclass(frozen=True)
class CrowdProfile:
    """Crowd spectrum learned from validation crowd renders."""

    frequencies: Array
    shape: Array
    ratio: Array
    log_std_db: Array
    envelope_std_db: float
    modulation_hz: float
    tracks: tuple[str, ...]

    def save(self, path: Path) -> None:
        with path.open("wb") as handle:
            np.savez(
                handle,
                frequencies=self.frequencies,
                shape=self.shape,
                ratio=self.ratio,
                log_std_db=self.log_std_db,
                envelope_std_db=np.float64(self.envelope_std_db),
                modulation_hz=np.float64(self.modulation_hz),
                tracks=np.array(self.tracks),
            )

    @classmethod
    def load(cls, path: Path) -> CrowdProfile:
        with np.load(path, allow_pickle=False) as data:
            return cls(
                frequencies=np.asarray(data["frequencies"], dtype=np.float64),
                shape=np.asarray(data["shape"], dtype=np.float64),
                ratio=np.asarray(data["ratio"], dtype=np.float64),
                log_std_db=np.asarray(data["log_std_db"], dtype=np.float64),
                envelope_std_db=float(data["envelope_std_db"]),
                modulation_hz=float(data["modulation_hz"]),
                tracks=tuple(str(name) for name in data["tracks"]),
            )


def stft(data: Audio) -> NDArray[np.complex128]:
    """Channel-first STFT with shape (channels, bins, frames)."""
    return np.asarray(signal.stft(data.T, nperseg=NPERSEG, noverlap=NPERSEG - HOP)[2])


def istft(spectrum: NDArray[np.complex128], frames: int) -> Audio:
    data = np.asarray(signal.istft(spectrum, nperseg=NPERSEG, noverlap=NPERSEG - HOP)[1]).T
    data = data[:frames]
    return np.pad(data, ((0, frames - len(data)), (0, 0))).astype(np.float64)


def power(spectrum: NDArray[np.complex128]) -> Array:
    return np.asarray(np.mean(np.abs(spectrum) ** 2, axis=0), dtype=np.float64)


def frequencies() -> Array:
    return np.fft.rfftfreq(NPERSEG, 1 / RATE)


def band() -> NDArray[np.bool_]:
    freq = frequencies()
    return (freq >= BAND_HZ[0]) & (freq <= BAND_HZ[1])


def frames_for(seconds: float) -> int:
    return max(1, round(seconds * RATE / HOP))


def smooth_time(values: Array, seconds: float) -> Array:
    return np.asarray(
        ndimage.uniform_filter1d(values, frames_for(seconds), axis=-1, mode="nearest")
    )


def learn_profile(
    crowds: Sequence[Audio], mixtures: Sequence[Audio], tracks: Sequence[str]
) -> CrowdProfile:
    """Average per-track normalized crowd spectra and crowd-to-mixture power ratios."""
    if not crowds or len(crowds) != len(mixtures) or len(crowds) != len(tracks):
        raise ValueError("Profile needs one crowd and one mixture per track")
    inside = band()
    shapes, ratios, spreads, envelopes, centroids = [], [], [], [], []
    for crowd, mixture in zip(crowds, mixtures, strict=True):
        crowd_power, mixture_power = power(stft(crowd)), power(stft(mixture))
        mean = crowd_power.mean(axis=1)
        if not np.any(mean[inside] > 0):
            raise ValueError("Crowd render is silent in the crowd band")
        shapes.append(mean / mean[inside].sum())
        ratios.append(np.log(np.maximum(mean, EPS) / np.maximum(mixture_power.mean(axis=1), EPS)))
        spreads.append(np.std(10 * np.log10(crowd_power + EPS), axis=1))
        envelope = crowd_power[inside].sum(axis=0)
        envelopes.append(float(np.std(10 * np.log10(envelope + EPS))))
        spectrum = np.abs(np.fft.rfft(envelope - envelope.mean())) ** 2
        rate = np.fft.rfftfreq(len(envelope), HOP / RATE)
        keep = (rate >= 0.1) & (rate <= 20.0)
        centroids.append(float(np.sum(rate[keep] * spectrum[keep]) / np.sum(spectrum[keep])))
    shape = np.mean(shapes, axis=0)
    return CrowdProfile(
        frequencies=frequencies(),
        shape=shape / shape[inside].sum(),
        ratio=np.exp(np.mean(ratios, axis=0)),
        log_std_db=np.mean(spreads, axis=0),
        envelope_std_db=float(np.mean(envelopes)),
        modulation_hz=float(np.mean(centroids)),
        tracks=tuple(tracks),
    )


def crowd_power(estimator: str, profile: CrowdProfile, mixture: Array, observed: Array) -> Array:
    """Per-bin, per-frame crowd power in the mixture."""
    if estimator == "mixture-prior":
        return profile.ratio[:, None] * smooth_time(mixture, LEVEL_SECONDS)
    # Minimum statistics: the crowd bed sets the floor of the observed power between notes.
    floor = ndimage.minimum_filter1d(
        smooth_time(observed, SMOOTH_SECONDS), frames_for(MINIMUM_SECONDS), axis=-1, mode="nearest"
    )
    inside = band() & (profile.shape > 0)
    level = np.median(floor[inside] / profile.shape[inside, None], axis=0)
    return profile.shape[:, None] * smooth_time(level, LEVEL_SECONDS)[None, :]


def suppress_crowd(
    guitar_estimate: Audio,
    mixture: Audio,
    profile: CrowdProfile,
    *,
    strength: float,
    floor: float,
    estimator: str = "mixture-minimum",
    remainder: Audio | None = None,
) -> Audio:
    """Apply a smoothed crowd Wiener gain to a separated guitar stem.

    Under a shared soft mask the stem keeps the mixture's crowd-to-total ratio, so the gain
    is computed from the mixture and applied to the stem. ``remainder`` (mixture minus the
    separated stems) is the crowd observation for ``remainder-minimum``.
    """
    if estimator not in ESTIMATORS:
        raise ValueError(f"Unknown crowd estimator: {estimator}")
    if (estimator == "remainder-minimum") != (remainder is not None):
        raise ValueError("A remainder is required only for remainder-minimum")
    if strength < 0 or not 0 < floor <= 1:
        raise ValueError("Invalid crowd suppression strength or floor")
    if guitar_estimate.shape != mixture.shape or (
        remainder is not None and remainder.shape != mixture.shape
    ):
        raise ValueError("Crowd suppression inputs differ in shape")
    if len(profile.shape) != NPERSEG // 2 + 1:
        raise ValueError("Crowd profile uses a different STFT size")
    guitar = stft(guitar_estimate)
    mixture_power = power(stft(mixture))
    observed = mixture_power if remainder is None else power(stft(remainder))
    noise = crowd_power(estimator, profile, mixture_power, observed)
    total = np.maximum(smooth_time(mixture_power, SMOOTH_SECONDS), EPS)
    gain = np.clip(1 - strength * noise / total, floor, 1.0)
    gain = ndimage.uniform_filter(gain, size=(3, 3), mode="nearest")
    return istft(guitar * gain[None], len(guitar_estimate))


def crowd_estimator(setting: dict[str, Any], profile: CrowdProfile) -> Estimator:
    """Adapter for research.guitar_sep_live.score_case."""

    def run(case: Case, mixture: Audio, sw: dict[str, Audio], mega: dict[str, Audio]) -> Audio:
        del case, mega
        remainder = None
        if setting["estimator"] == "remainder-minimum":
            remainder = mixture - sw["guitar"] - sw["piano"] - sw["other"]
        return suppress_crowd(
            sw["guitar"],
            mixture,
            profile,
            strength=setting["strength"],
            floor=setting["floor"],
            estimator=setting["estimator"],
            remainder=remainder,
        )

    return run


def grid() -> list[dict[str, Any]]:
    return [
        {
            "name": f"{estimator}-s{strength:g}-f{floor:g}",
            "estimator": estimator,
            "strength": strength,
            "floor": floor,
        }
        for estimator in ESTIMATORS
        for strength in STRENGTHS
        for floor in FLOORS
    ]


def crowd_leak(reference: Audio, crowd: Audio, mixture: Audio, guitar: Audio) -> dict[str, float]:
    """How much of the SW guitar error is coherent with the added crowd (diagnostic)."""
    ref, noise, mix, est = stft(reference), stft(crowd), stft(mixture), stft(guitar)
    error = est - ref
    error_energy = float(np.sum(np.abs(error) ** 2))
    # Per-bin least squares of the error onto the crowd in one-second blocks.
    block = frames_for(1.0)
    coherent = 0.0
    for start in range(0, noise.shape[-1], block):
        part, err = noise[..., start : start + block], error[..., start : start + block]
        cross = np.sum(err * np.conj(part), axis=-1)
        coherent += float(
            np.sum(np.abs(cross) ** 2 / np.maximum(np.sum(np.abs(part) ** 2, -1), EPS))
        )
    mask = np.clip(np.abs(est) / np.maximum(np.abs(mix), EPS), 0, 1)
    flat_error = (guitar - reference).ravel()
    return {
        "crowd_to_reference_db": float(10 * np.log10(np.sum(crowd**2) / np.sum(reference**2))),
        "coherent_crowd_share_of_error": coherent / error_energy,
        "chance_share_of_error": float(1 / block),
        "masked_crowd_to_error_db": float(
            10 * np.log10(np.sum(np.abs(mask * noise) ** 2) / error_energy)
        ),
        "error_crowd_correlation": float(
            np.dot(flat_error, crowd.ravel()) / np.linalg.norm(flat_error) / np.linalg.norm(crowd)
        ),
    }


def validation_cases(root: Path) -> list[Case]:
    result = cases(root, TUNING)
    if any((case.cohort, case.split) != ("round2", "validation") for case in result):
        raise ValueError("Crowd tuning must use the round2 validation split only")
    return result


def read_crowd(case: Case) -> tuple[Audio, Audio]:
    if case.split != "validation":
        raise ValueError("crowd.wav is read only on validation tracks")
    frames = case.frames
    return read_audio(case.rendered / "crowd.wav", frames), read_audio(case.mixture, frames)


def git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def learn(root: Path, output: Path) -> None:
    selected = validation_cases(root)
    pairs = [read_crowd(case) for case in selected]
    profile = learn_profile(
        [crowd for crowd, _ in pairs], [mix for _, mix in pairs], [c.track for c in selected]
    )
    path = output / "crowd-profile.npz"
    profile.save(path)
    dump(
        output / "crowd-profile.provenance.json",
        {
            "profile": path.name,
            "profile_sha256": file_sha256(path),
            "created_utc": datetime.now(UTC).isoformat(),
            "code": "studio/research/guitar_sep_crowd.py",
            "code_sha256": file_sha256(Path(__file__)),
            "git_commit": git_commit(),
            "split": "round2/validation",
            "stft": {"nperseg": NPERSEG, "hop": HOP, "window": "hann", "rate": RATE},
            "band_hz": list(BAND_HZ),
            "inputs": {
                case.track: {
                    "crowd_sha256": file_sha256(case.rendered / "crowd.wav"),
                    "mixture_sha256": file_sha256(case.mixture),
                }
                for case in selected
            },
            "stored": "mean spectral shape, crowd/mixture ratio, log-power spread, "
            "phase-free envelope statistics; no waveform or time-aligned envelope",
            "envelope_std_db": profile.envelope_std_db,
            "modulation_centroid_hz": profile.modulation_hz,
        },
    )


def metrics(values: dict[str, Any]) -> dict[str, float]:
    return {metric: float(values[metric]) for metric in METRICS}


def score_track(job: tuple[Case, dict[str, CrowdProfile], list[dict[str, Any]]]) -> dict[str, Any]:
    """Baseline, leak diagnostic and every grid setting under every profile for one track."""
    case, profiles, settings = job
    frames = case.frames
    mixture = read_audio(case.mixture, frames)
    reference = read_audio(case.rendered / "guitar.wav", frames)
    sw = {stem: read_audio(case.runs / SW_ID / f"{stem}.wav", frames) for stem in SW_TARGETS}
    baseline = metrics(score(reference, delivered(sw["guitar"])))
    stored = case.baseline_scores()
    for metric in METRICS:
        if abs(baseline[metric] - stored[metric]) > BASELINE_TOLERANCE_DB:
            raise ValueError(f"Baseline differs from round 2 receipt: {case.track} {metric}")
    crowd, _ = read_crowd(case)
    deltas: dict[str, dict[str, dict[str, float]]] = {}
    for label, profile in profiles.items():
        deltas[label] = {}
        for setting in settings:
            estimate = crowd_estimator(setting, profile)(case, mixture, sw, {})
            trial = metrics(score(reference, delivered(estimate)))
            deltas[label][setting["name"]] = {m: trial[m] - baseline[m] for m in METRICS}
    return {
        "track": case.track,
        "codec": case.codec,
        "synth_active": case.synth_active,
        "baseline": baseline,
        "leak": crowd_leak(reference, crowd, mixture, sw["guitar"]),
        "deltas": deltas,
    }


def summary(values: dict[str, dict[str, float]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for metric in METRICS:
        series = np.array([row[metric] for row in values.values()])
        result[metric] = {"mean": float(series.mean()), "median": float(np.median(series))}
    result["objective"] = (result["sdr_db"]["mean"] + result["si_sdr_db"]["mean"]) / 2
    result["eligible"] = result["sdr_db"]["mean"] >= 0 and result["si_sdr_db"]["mean"] >= 0
    return result


def select(summaries: dict[str, dict[str, Any]]) -> str | None:
    """FROZEN.md rule: both mean deltas >= 0, then the highest mean of their average."""
    eligible = [name for name, row in summaries.items() if row["eligible"]]
    return max(eligible, key=lambda name: summaries[name]["objective"]) if eligible else None


def sweep(root: Path, output: Path, workers: int) -> None:
    selected_cases = validation_cases(root)
    settings = grid()
    profile_path = output / "crowd-profile.npz"
    full = CrowdProfile.load(profile_path)
    if sorted(full.tracks) != sorted(case.track for case in selected_cases):
        raise ValueError("Crowd profile was not learned from the validation tracks")
    dump(output / "crowd-grid.json", {"written_before_scoring": True, "settings": settings})
    pairs = {case.track: read_crowd(case) for case in selected_cases}
    profiles = {"all": full}
    for held in pairs:
        rest = [name for name in pairs if name != held]
        profiles[f"without-{held}"] = learn_profile(
            [pairs[name][0] for name in rest], [pairs[name][1] for name in rest], rest
        )
    jobs = [(case, profiles, settings) for case in selected_cases]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = {row["track"]: row for row in pool.map(score_track, jobs)}
    names = [setting["name"] for setting in settings]
    summaries = {
        name: summary({track: row["deltas"]["all"][name] for track, row in rows.items()})
        for name in names
    }
    choice = select(summaries)
    folds: dict[str, dict[str, Any]] = {}
    for held in rows:
        label = f"without-{held}"
        train = {
            name: summary({t: row["deltas"][label][name] for t, row in rows.items() if t != held})
            for name in names
        }
        fold_choice = select(train)
        folds[held] = {
            "selected": fold_choice,
            "held_out_delta": rows[held]["deltas"][label][fold_choice] if fold_choice else None,
        }
    chosen = [fold["held_out_delta"] for fold in folds.values() if fold["held_out_delta"]]
    loto = {
        "profile": "re-learned without the held-out track",
        "folds": folds,
        "agreement_with_full_selection": sum(f["selected"] == choice for f in folds.values()),
        "held_out_mean": {m: float(np.mean([d[m] for d in chosen])) for m in METRICS}
        if chosen
        else None,
    }
    dump(
        output / "validation-crowd.json",
        {
            "family": "crowd-suppression",
            "split": "round2/validation",
            "profile_sha256": file_sha256(profile_path),
            "code_sha256": file_sha256(Path(__file__)),
            "git_commit": git_commit(),
            "settings": settings,
            "tracks": {
                track: {k: row[k] for k in ("codec", "synth_active", "baseline", "leak")}
                | {"deltas": row["deltas"]["all"]}
                for track, row in rows.items()
            },
            "summaries": summaries,
            "selected": choice,
            "leave_one_track_out": loto,
        },
    )
    selection_path = output / "selected-crowd.json"
    setting = next((s for s in settings if s["name"] == choice), None)
    dump(
        selection_path,
        {
            "family": "crowd-suppression",
            "rule": "validation mean dSDR >= 0 and mean dSI-SDR >= 0; max mean of their average",
            "selected": setting,
            "eligible": setting is not None,
            "validation_summary": summaries[choice] if choice else None,
            "profile": str(profile_path),
            "profile_sha256": file_sha256(profile_path),
            "code_sha256": file_sha256(Path(__file__)),
            "git_commit": git_commit(),
            "note": None if setting else "No eligible setting; family 2 is not tested.",
        },
    )
    digest = hashlib.sha256(selection_path.read_bytes()).hexdigest()
    (output / "selected-crowd.sha256").write_text(f"{digest}  {selection_path.name}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("learn", "sweep"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.command == "learn":
        learn(args.root, args.output)
    else:
        sweep(args.root, args.output, args.workers)


if __name__ == "__main__":
    main()
