"""Offline guitar stem measurements and render-trained effect candidates.

The inverse problem is non-unique: these are audible characteristics, not recovered presets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pedalboard.io import AudioFile

Audio = NDArray[np.float32]
SR = 24000
VERSION = 2
CLASSES = (
    "gain", "drive", "eq", "cab", "compression", "modulation", "delay",
    "reverb", "wah", "pitch",
)
NUMERIC = {
    "eq_tilt_db": ("eq", ("dark", "flat", "bright")),
    "low_cut_hz": ("cab", ("dark", "open", "bright")),
    "high_cut_hz": ("cab", ("dark", "open", "bright")),
    "comp_ratio": ("compression", ("on",)),
    "mod_rate_hz": ("modulation", ("chorus", "phaser", "flanger", "tremolo", "vibrato", "rotary")),
    "delay_ms": ("delay", ("on",)),
    "delay_feedback": ("delay", ("on",)),
    "delay_mix": ("delay", ("on",)),
    "reverb_decay_s": ("reverb", ("room", "hall")),
    "wah_rate_hz": ("wah", ("on",)),
    "pitch_semitones": ("pitch", ("up", "down")),
}


def read_audio(path: Path, start: float = 0, duration: float = 12) -> Audio:
    with AudioFile(str(path)).resampled_to(SR) as audio:
        audio.seek(round(start * SR))
        data = audio.read(round(duration * SR))
    return np.asarray(data, dtype=np.float32)


def _db(x: Any) -> Any:
    return 10 * np.log10(np.maximum(x, 1e-12))


def features(audio: Audio) -> tuple[list[float], dict[str, Any]]:
    """Level-independent broadband, spectral, dynamic, periodicity and stereo features."""
    if audio.ndim != 2 or not 1 <= audio.shape[0] <= 2:
        raise ValueError("Expected mono or stereo audio (channels first)")
    if audio.shape[1] < SR or not np.isfinite(audio).all():
        raise ValueError("Need at least one second of finite audio")
    energy = float(np.mean(audio ** 2))
    if energy < 1e-10:
        raise ValueError("Signal too quiet to analyze")
    x = audio.mean(axis=0)
    if np.mean(x ** 2) < energy * .01:
        x = audio[0]
    x = x / max(float(np.sqrt(np.mean(x ** 2))), 1e-8)
    width = float(np.mean((audio[0] - audio[-1]) ** 2) / (4 * energy))
    out: list[float] = [width]
    n = 1024
    hop = 240
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    powers = np.abs(np.fft.rfft(frames * np.hanning(n), axis=1)) ** 2
    rms = np.mean(frames ** 2, axis=1)
    active = rms > max(float(rms.max()) * .001, 1e-7)
    if not active.any():
        raise ValueError("No active audio frames")
    levels = _db(rms + 1e-12)
    freq = np.fft.rfftfreq(n, 1 / SR)
    spectrum = powers[active].mean(axis=0)
    total = float(spectrum.sum())
    if not total > 0:
        raise ValueError("Windowed spectrum has no energy")
    spectrum /= total
    centroid = float(np.sum(freq * spectrum))
    abs_x = np.abs(x)
    crest = float(20 * np.log10(np.quantile(abs_x, .999) + 1e-10))
    dynamics = float(np.percentile(levels[active], 90) - np.percentile(levels[active], 10))
    out += [crest, dynamics, float(np.mean(x ** 4)), float(np.mean(np.diff(np.sign(x)) != 0)),
            centroid / 1000, float(np.mean(abs_x > 2)), float(np.mean(abs_x < .1))]
    bands = [0, 80, 140, 250, 400, 650, 1000, 1600, 2500, 4000, 6000, 8500, 12001]
    tracks = [levels]
    for low, high in zip(bands[:-1], bands[1:], strict=True):
        band = powers[:, (freq >= low) & (freq < high)].sum(axis=1)
        normalized = _db(band / (powers.sum(axis=1) + 1e-12))
        out += [float(np.median(normalized[active])), float(np.std(normalized[active])),
                float(np.mean(np.abs(np.diff(normalized[active])))) if active.sum() > 1 else 0.]
        tracks.append(normalized)
    # Modulation peaks in envelope and spectral band ratios; natural articulation is a confounder.
    modulation_frequencies = np.fft.rfftfreq(len(levels), hop / SR)
    modulation_band = (modulation_frequencies >= .25) & (modulation_frequencies <= 10)
    strongest_rate = 0.
    strongest_ratio = 0.
    for track in tracks:
        track = (track - np.mean(track)) * np.hanning(len(track))
        power = np.abs(np.fft.rfft(track)) ** 2
        selection = power[modulation_band]
        rates = modulation_frequencies[modulation_band]
        rate = float(rates[np.argmax(selection)])
        ratio = float(selection.max() / max(float(selection.sum()), 1e-8))
        out += [rate, ratio]
        for lo, hi in [(.25, 1), (1, 2), (2, 4), (4, 7), (7, 10.1)]:
            out.append(float(selection[(rates >= lo) & (rates < hi)].sum()
                             / max(float(selection.sum()), 1e-8)))
        if ratio > strongest_ratio:
            strongest_rate, strongest_ratio = rate, ratio
    # Short-lag and long-lag recurrence on whitened audio: echo copies survive spectral tilt.
    diff = np.diff(x)
    size = 1 << (2 * len(diff) - 1).bit_length()
    corr = np.fft.irfft(np.abs(np.fft.rfft(diff, size)) ** 2)
    corr /= max(float(corr[0]), 1e-12)
    for lo, hi in [(1, 5), (5, 15), (15, 40), (40, 80), (80, 160),
                   (160, 320), (320, 640), (640, 1000)]:
        low = round(lo * SR / 1000)
        segment = corr[low:round(hi * SR / 1000)]
        out += [float(np.max(segment)), float(low + np.argmax(segment)) / SR,
                float(np.mean(segment ** 2))]
    lags = corr[round(.07 * SR):round(1 * SR)]
    lag = int(np.argmax(lags)) + round(.07 * SR)
    echo = float(corr[lag])
    echo2 = float(corr[2 * lag])
    # Decay and echo-tail evidence: level distribution plus consecutive silent frames.
    out += [echo, lag / SR, echo2, float(np.mean(~active)), float(np.std(levels)),
            float(np.quantile(levels, .05)), float(np.quantile(levels, .20))]
    freqs = np.cumsum(spectrum)
    rolloff = [float(freq[np.searchsorted(freqs, q)]) for q in (.05, .5, .95)]
    out += [v / 1000 for v in rolloff]
    tilt = float(_db(spectrum[(freq >= 2000) & (freq < 6000)].sum())
                 - _db(spectrum[(freq >= 200) & (freq < 1000)].sum()))
    out.append(tilt)
    return out, {
        "crest_db": crest, "dynamics_db": dynamics, "centroid_hz": centroid,
        "energy_percentile_hz": rolloff, "spectral_tilt_db": tilt,
        "spectral_envelope_db": [float(_db(spectrum[(freq >= lo) & (freq < hi)].sum()))
                                 for lo, hi in zip(bands[:-1], bands[1:], strict=True)],
        "spectral_band_edges_hz": bands, "side_energy_fraction": width,
        "echo_lag_ms": lag * 1000 / SR, "echo_correlation": echo,
        "echo_second_correlation": echo2, "modulation_peak_hz": strongest_rate,
        "modulation_peak_fraction": strongest_ratio,
        "inactive_frame_fraction": float(np.mean(~active)),
    }


def rules(m: dict[str, Any]) -> dict[str, Any]:
    """Fixed, deliberately conservative signal-only baseline (no trained data)."""
    crest = m["crest_db"]
    gain = "clean" if crest > 15 else "edge" if crest > 12 else "crunch" if crest > 9 else "high"
    tilt = m["spectral_tilt_db"]
    width = m["side_energy_fraction"]
    delay = m["echo_correlation"] > .16
    mod = m["modulation_peak_fraction"] > .4
    low, _, high = m["energy_percentile_hz"]
    return {
        "gain": gain, "drive": "none" if gain == "clean" else "overdrive",
        "eq": "bright" if tilt > -4 else "dark" if tilt < -18 else "flat",
        "cab": "dark" if high < 2500 else "bright" if high > 6000 else "open",
        "compression": "on" if m["dynamics_db"] < 10 else "none",
        "modulation": ("chorus" if width > .02 else "tremolo") if mod else "none",
        "delay": "on" if delay else "none", "reverb": "none",
        "wah": "none", "pitch": "none",
        "eq_tilt_db": tilt, "low_cut_hz": low, "high_cut_hz": high,
        "comp_ratio": 4., "mod_rate_hz": m["modulation_peak_hz"],
        "delay_ms": m["echo_lag_ms"], "delay_feedback": max(0., m["echo_second_correlation"]),
        "delay_mix": max(0., m["echo_correlation"]), "reverb_decay_s": 1.5,
        "wah_rate_hz": m["modulation_peak_hz"], "pitch_semitones": 0.,
    }


def _head_prediction(name: str, head: dict[str, Any], x: np.ndarray,
                     rbf: np.ndarray | None, distance: np.ndarray,
                     signal_rules: dict[str, Any] | None) -> tuple[str, float | None]:
    method = head["method"]
    if method == "rules":
        if signal_rules is None:
            raise ValueError("Signal measurements required by this model")
        if name.startswith("presence_"):
            return ("none" if signal_rules[name.removeprefix("presence_")] == "none" else "on",
                    None)
        return str(signal_rules[name]), None
    if method == "constant":
        return str(head["value"]), None
    if method in {"ridge", "rbf_ridge"}:
        if method == "rbf_ridge" and rbf is None:
            raise ValueError("Missing model projection")
        vector = rbf if method == "rbf_ridge" else x
        values = np.r_[1., vector] @ np.asarray(head["weights"])
        index = int(np.argmax(values))
        return str(head["classes"][index]), float(np.sort(values)[-1] - np.sort(values)[-2])
    if method != "knn":
        raise ValueError(f"Unknown classifier: {method}")
    labels = np.asarray(head["labels"])
    neighbors = np.argsort(distance)[:head["k"]]
    votes = np.bincount(labels[neighbors], minlength=len(head["classes"]))
    index = int(np.argmax(votes))
    return str(head["classes"][index]), float(votes[index] / len(neighbors))


def predict(vector: list[float], model: dict[str, Any],
            measurements: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, float]]:
    """Predict independent heads or a presence/subtype pair; no device state is read."""
    if model.get("version") not in (1, VERSION) or len(vector) != len(model["mean"]):
        raise ValueError("Incompatible guitar effect model")
    x = np.clip((np.asarray(vector) - model["mean"]) / model["scale"], -8, 8)
    training = np.asarray(model["features"])
    distance = np.mean((training - x) ** 2, axis=1) if training.size else np.empty(0)
    projection = model.get("rbf")
    rbf = None
    if projection is not None:
        matrix = np.asarray(projection["matrix"])
        rbf = np.sqrt(2 / matrix.shape[1]) * np.cos(x @ matrix + projection["phase"])
    signal_rules = rules(measurements) if measurements is not None else None
    result: dict[str, Any] = {}
    scores: dict[str, float] = {}
    for name, head in model["heads"].items():
        result[name], score = _head_prediction(name, head, x, rbf, distance, signal_rules)
        if score is not None:
            scores[name] = score
    # Round-2 models separate plugin switch presence from uncertain subtype.
    # A false presence gate cannot leak an active subtype into a QC candidate.
    for name, head in model.get("active_heads", {}).items():
        if result[f"presence_{name}"] == "none":
            result[name] = "none"
        else:
            result[name], score = _head_prediction(name, head, x, rbf, distance, signal_rules)
            if score is not None:
                scores[name] = score
    for name, head in model["numeric"].items():
        if head["method"] == "rules":
            if signal_rules is None:
                raise ValueError("Signal measurements required by this model")
            value = signal_rules[name]
        elif head["method"] == "octave_class":
            value = {"up": 12., "down": -12., "none": 0.}[result["pitch"]]
        elif head["method"] in {"ridge", "rbf_ridge"}:
            if head["method"] == "rbf_ridge" and rbf is None:
                raise ValueError("Missing model projection")
            representation = rbf if head["method"] == "rbf_ridge" else x
            value = float(np.r_[1., representation] @ np.asarray(head["weights"]))
        elif head["method"] == "constant":
            value = head["value"]
        else:
            idx = np.asarray(head["indices"])
            neighbors = np.argsort(distance[idx])[:head["k"]]
            value = float(np.mean(np.asarray(head["values"])[neighbors]))
        result[name] = float(np.clip(value, head["min"], head["max"]))
    return result, scores


def candidate(prediction: dict[str, Any], measurements: dict[str, Any]) -> dict[str, Any]:
    from quad_cortex.qc_catalog import load_catalog
    from quad_cortex.qc_recipes import guitar_chains

    native = {row["name"] for row in load_catalog()
              if row["kind"] == "device" and not row["required_plugin"]}
    gain = {"clean": "clean", "edge": "light", "crunch": "medium", "high": "heavy"}
    chain = guitar_chains(
        "Listening candidate",
        {"gain": gain[prediction["gain"]], "brightness": prediction["eq"]},
        .1, measurements["dynamics_db"], None,
    )[0]
    chain["status"] = "pending_user_listening"
    chain["basis"] = "Effect family and subtype candidates, not exact original gear or settings."
    if "presence_reverb" in prediction:
        chain["basis"] += " Active reverb subtype is inferred from controlled synthetic data."
    extras: list[dict[str, Any]] = []

    def add(block: str, settings: dict[str, Any], *, front: bool = False) -> None:
        if block not in native:
            return
        row = {"name": block, "starting_values": settings,
               "placement": "before_amp" if front else "after_cab"}
        if front:
            extras.insert(0, row)
        else:
            extras.append(row)

    if prediction["pitch"] != "none":
        add("Poly Octaver", {"Octave": 1 if prediction["pitch"] == "up" else -1,
                             "Mix (%)": 35}, front=True)
    if prediction["wah"] != "none":
        add("Auto Wah", {"Sweep rate target (Hz)": round(prediction["wah_rate_hz"], 2)},
            front=True)
    if prediction["compression"] == "on":
        add("VCA Comp", {"Ratio target": round(prediction["comp_ratio"], 1),
                         "Gain reduction target (dB)": "3–6"}, front=True)
    drive = prediction["drive"]
    if drive != "none":
        add({"overdrive": "Green 808", "distortion": "Rodent Drive", "fuzz": "Fuzz Pi"}[drive],
            {"Gain (0–10)": 3, "Tone (0–10)": 5, "Level": "unity by ear"}, front=True)
    add("Low-High Cut", {"Low Cut (Hz)": round(prediction["low_cut_hz"]),
                         "High Cut (Hz)": round(prediction["high_cut_hz"])})
    mod = prediction["modulation"]
    if mod != "none":
        add({"chorus": "Vintage Chorus", "phaser": "Phaser", "flanger": "Digital Flanger",
             "tremolo": "Tremolo", "vibrato": "Vibrato", "rotary": "Rotary"}[mod],
            {"Rate target (Hz)": round(prediction["mod_rate_hz"], 2), "Depth (%)": 50,
             "Mix (%)": 35})
    # Additional candidate settings are deliberately separate from native automation payload.
    if prediction["delay"] == "on":
        add("Digital Delay", {"Time (ms)": round(prediction["delay_ms"]),
                              "Feedback (%)": round(100 * prediction["delay_feedback"]),
                              "Mix (%)": round(100 * prediction["delay_mix"])})
    if prediction["reverb"] != "none":
        add(prediction["reverb"].title(), {"Decay (s)": round(prediction["reverb_decay_s"], 2),
                                          "Mix (%)": 12})
    chain["additional_effect_candidates"] = extras
    chain["notes"] = ["Role substitutions, not recovered pedal settings.",
                      "Adjust gain and EQ by ear.",
                      "Level-match and compare bypass with the same phrase.",
                      "Check summed mono and use the user's Telecaster pickup by ear.",
                      "No device control. Parameter ranges are not verified."]
    return chain


def delay_note(ms: float, bpm: float) -> str | None:
    """Nearest supported note if within 0.08 beats of a supplied tempo."""
    durations = {
        "half": 2., "dotted quarter": 1.5, "quarter": 1., "dotted eighth": .75,
        "triplet quarter": 2/3, "eighth": .5, "triplet eighth": 1/3,
        "sixteenth": .25,
    }
    beat = ms * bpm / 60000
    nearest = min(durations, key=lambda k: abs(durations[k] - beat))
    return nearest if abs(durations[nearest] - beat) < .08 else None


def analyze(path: Path, start: float, duration: float, model: dict[str, Any] | None = None,
            bpm: float | None = None) -> dict[str, Any]:
    if not 1 <= duration <= 60 or start < 0 or (bpm is not None and not 0 < bpm < np.inf):
        raise ValueError("Use positive BPM, nonnegative start and duration of 1–60 seconds")
    audio = read_audio(path, start, duration)
    vector, measured = features(audio)
    estimates, scores = (
        predict(vector, model, measured) if model is not None else (rules(measured), {})
    )
    nominal_gain = None
    if model is not None and "detail" in model:
        from guitar_fx_detail import detail_features, evaluate_detail

        extra, detailed = detail_features(audio)
        measured.update(detailed)
        estimates = evaluate_detail(vector, extra, measured, estimates, model["detail"])
        if "modulation_detail" in model:
            from guitar_fx_detail import modulation_features, predict_modulation_rate

            mod_vector, direct = modulation_features(audio)
            measured["detail_modulation_phase_rate_candidates_hz"] = direct
            estimates["mod_rate_hz"] = predict_modulation_rate(
                vector, extra, mod_vector.tolist(), direct, model["modulation_detail"],
                estimates["mod_rate_hz"])
        if "real_family_detail" in model:
            from guitar_fx_real import FAMILIES, adapted_families

            estimates, gate, routed = adapted_families(
                vector, extra, estimates, model["real_family_detail"])
            measured["real_family_route_score"] = gate
            measured["real_family_route_active"] = routed
            if routed:
                for family in FAMILIES:
                    scores.pop(family, None)
                    scores.pop(f"presence_{family}", None)
        nominal_gain = estimates.pop("amp_gain_fraction", None)
        # Original classifier margins no longer apply to overridden heads.
        for name in model["detail"]["heads"]:
            scores.pop(name, None)
            if name.startswith("active_"):
                scores.pop(name.removeprefix("active_"), None)
    if bpm and estimates["delay"] == "on":
        estimates["delay_note_candidate"] = delay_note(estimates["delay_ms"], bpm)
    # A numeric effect parameter without an active family is not an estimate.
    for key, (family, states) in NUMERIC.items():
        if estimates[family] not in states:
            estimates[key] = None
    record = {"source": str(path), "start_s": start, "duration_s": audio.shape[1] / SR,
              "known_bpm": bpm, "measurements": measured, "estimates": estimates, "scores": scores,
              "quad_cortex": candidate(estimates, measured)}
    if nominal_gain is not None:
        record["nominal_amp_gain_fraction_candidate"] = nominal_gain
        record["nominal_amp_gain_warning"] = (
            "Fitted on AU knob coordinates, not a physical or transferable Quad Cortex gain."
        )
    if model is not None and model.get("window_seconds"):
        trained_window = float(model["window_seconds"])
        record["model_window_seconds"] = trained_window
        if abs(audio.shape[1] / SR - trained_window) > .5:
            record["window_warning"] = "Analysis window differs from the fitted-model benchmark."
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", type=Path, help="Locally fitted JSON; omit for signal rules")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float, help="Defaults to model window or 12 seconds")
    parser.add_argument("--bpm", type=float, help="Known recording tempo (not inferred)")
    args = parser.parse_args()
    model = json.loads(args.model.read_text()) if args.model else None
    duration = (args.duration if args.duration is not None else
                float(model.get("window_seconds", 12)) if model else 12.)
    record = analyze(args.audio, args.start, duration, model, args.bpm)
    record["model"] = str(args.model) if args.model else None
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
