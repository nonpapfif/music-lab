"""Array-only measurements for the finite MiniFreak tone protocol."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

Audio = NDArray[np.floating[Any]]


def _value(value: float | None, status: str = "ok") -> dict[str, float | str | None]:
    return {"value": value, "status": status}


def _centroid(audio: Audio, power: Audio, rate: int, settings: dict[str, Any]) -> dict[str, Any]:
    frame = round(rate * settings["centroid_frame_seconds"])
    hop = round(rate * settings["centroid_hop_seconds"])
    rms = np.sqrt(np.lib.stride_tricks.sliding_window_view(power, frame)[::hop].mean(axis=-1))
    threshold = max(
        settings["centroid_min_frame_rms"],
        float(rms.max()) * settings["centroid_peak_rms_fraction"],
    )
    frames = np.lib.stride_tricks.sliding_window_view(audio, frame, axis=-1)[:, ::hop, :]
    spectrum = np.fft.rfft(frames[:, rms >= threshold] * np.hanning(frame), axis=-1)
    spectral_power = np.square(np.abs(spectrum)).sum(axis=0)
    total = spectral_power.sum(axis=-1)
    valid = total > 0
    count = int(np.count_nonzero(valid))
    result = _value(None, "undefined_insufficient_signal")
    if count:
        bins = np.fft.rfftfreq(frame, d=1 / rate)
        centroids = (spectral_power[valid] @ bins) / total[valid]
        result = _value(float(np.median(centroids)))
    return {
        **result,
        "valid_frames": count,
        "analyzed_frames": len(rms),
        "active_frame_rms_threshold": threshold,
    }


def measure(audio: Audio, protocol: dict[str, Any]) -> dict[str, Any]:
    """Measure channel power independently; timestamps are relative to note events."""
    rate = protocol["sample_rate"]
    start, stop = (round(rate * protocol[k]) for k in ("note_on_seconds", "note_off_seconds"))
    window = protocol["measurement"]
    gain = protocol["playback_gain"]
    if audio.ndim == 1:
        audio = audio[np.newaxis, :]
    if audio.ndim != 2 or not audio.shape[0]:
        raise ValueError("Expected a mono vector or a channels-by-samples array")
    if audio.shape[1] != round(rate * protocol["duration_seconds"]):
        raise ValueError("Audio length does not match the frozen protocol")
    if not np.isfinite(audio).all():
        return {"status": "nonfinite", "metrics": {}}
    peak = float(np.max(np.abs(audio)))
    power = np.mean(np.square(audio, dtype=np.float64), axis=0)
    result: dict[str, Any] = {
        "status": "ok",
        "raw_peak": peak,
        "raw_rms": float(np.sqrt(power.mean())),
        "raw_over_one": peak > 1,
        "preview_clips": peak * gain >= 1,
        "metrics": {},
    }
    if peak < window["silence_peak"]:
        result["status"] = "silence"
        return result
    if result["preview_clips"]:
        result["status"] = "preview_clip"

    centroid = _centroid(audio[:, start:stop], power[start:stop], rate, window)

    hop = round(rate * window["rms_window_seconds"])
    attack_rms = np.sqrt(power[start:stop].reshape(-1, hop).mean(axis=1))
    max_rms = float(attack_rms.max())
    undefined = _value(None, "undefined_insufficient_signal")
    onset = attack = release = tail = undefined
    if max_rms >= window["silence_peak"]:
        low, high = window["attack_relative_rms"]
        first_low = int(np.flatnonzero(attack_rms >= low * max_rms)[0])
        first_high = int(np.flatnonzero(attack_rms >= high * max_rms)[0])
        onset = _value(first_low * hop / rate)
        attack = _value((first_high - first_low) * hop / rate)
        pre = round(rate * window["release_reference_seconds"])
        reference = float(np.sqrt(power[stop - pre : stop].mean()))
        if reference >= max(
            window["silence_peak"], max_rms * window["release_reference_min_fraction"]
        ):
            post = np.sqrt(power[stop:].reshape(-1, hop).mean(axis=1))
            threshold = reference * 10 ** (-window["release_drop_db"] / 20)
            above = np.flatnonzero(post > threshold)
            last = int(above[-1]) + 1 if len(above) else 0
            release = (
                _value(last * hop / rate) if last < len(post) else _value(None, "right_censored")
            )
        i, j = (round(rate * t) for t in window["late_tail_window_seconds"])
        tail = _value(float(power[i:j].mean() / power[start:stop].mean()))
    result["metrics"] = {
        "centroid_hz": centroid,
        "onset_delay_seconds": onset,
        "attack_10_90_seconds": attack,
        "release_to_minus_20db_seconds": release,
        "late_tail_relative_energy": tail,
    }
    return result
