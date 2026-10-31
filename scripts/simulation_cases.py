from __future__ import annotations

import io
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

from scripts.prepare_research_data import OPEN_PITCHES
from scripts.research_model import HOP, ROOT, SAMPLES, SR, Bank, load_bank

Case = dict[str, Any]
Notes = list[dict[str, Any]]


def event(
    start: float,
    duration: float,
    pitch: float,
    position: tuple[int, int] | None = None,
    gain: float = 1.0,
    curve: str | None = None,
    harmonics: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    return {
        "start_seconds": start,
        "end_seconds": start + duration,
        "midi_pitch": pitch,
        "kind": "performed",
        "position": position,
        "gain": gain,
        "curve": curve,
        "harmonics": harmonics,
    }


def contour(time: NDArray[np.float64], curve: str | None) -> NDArray[np.float64]:
    if curve == "bend":
        return np.minimum(np.maximum(time - 0.15, 0) / 0.5, 1) * 2
    if curve == "slide":
        return np.minimum(np.maximum(time - 0.1, 0) / 0.65, 1) * 7
    if curve == "vibrato":
        return 0.35 * np.sin(2 * np.pi * 5 * time)
    return np.zeros_like(time)


def render(events: Notes, bank: Bank, duration: float = 2.0) -> NDArray[np.float32]:
    audio = np.zeros(round(duration * SR), dtype=np.float32)
    for n in events:
        left = max(0, round(n["start_seconds"] * SR))
        right = min(len(audio), round(n["end_seconds"] * SR))
        length = right - left
        if length <= 0:
            continue
        if n.get("position") is not None:
            wave = bank[tuple(n["position"])][:length].copy()
            if len(wave) != length:
                raise ValueError("A source-bank event exceeds the recorded one-second asset")
        else:
            time = np.arange(length) / SR
            frequency = 440 * 2 ** ((n["midi_pitch"] + contour(time, n.get("curve")) - 69) / 12)
            phase = np.cumsum(2 * np.pi * frequency / SR)
            wave = np.zeros(length, dtype=np.float64)
            for harmonic in n.get("harmonics") or tuple(range(1, 9)):
                if float(frequency.max()) * harmonic < SR * 0.45:
                    wave += np.sin(phase * harmonic) / harmonic**1.3
            wave *= np.exp(-time / 1.5)
            wave = (wave / max(float(np.max(np.abs(wave))), 1e-8)).astype(np.float32)
        fade = min(66, max(1, length // 4))
        wave[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        wave[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        if n.get("palm_mute"):
            wave *= np.exp(-np.arange(length) / SR / 0.02).astype(np.float32)
        audio[left:right] += wave * n.get("gain", 1.0)
    return audio


def colored_noise(rng: np.random.Generator, kind: str, size: int) -> NDArray[np.float32]:
    wave = rng.normal(size=size)
    if kind in ("pink", "brown"):
        spectrum = np.fft.rfft(wave)
        frequency = np.maximum(np.fft.rfftfreq(size, 1 / SR), 20)
        spectrum /= frequency ** (0.5 if kind == "pink" else 1)
        wave = np.fft.irfft(spectrum, n=size)
    elif kind == "bandpass":
        wave = sosfilt(butter(2, (700, 2200), btype="bandpass", fs=SR, output="sos"), wave)
    elif kind == "hum":
        time = np.arange(size) / SR
        wave = np.sum([np.sin(2 * np.pi * 60.1 * h * time) / h for h in range(1, 7)], axis=0)
    elif kind == "clicks":
        wave *= 0.001
        for position in rng.integers(100, size - 100, size=8):
            wave[position : position + 30] += np.hanning(30) * rng.choice((-1, 1))
    elif kind == "dc":
        wave = np.ones(size)
    elif kind == "silence":
        return np.zeros(size, dtype=np.float32)
    elif kind != "white":
        raise ValueError(f"Unknown noise kind: {kind}")
    return (wave / max(float(np.sqrt(np.mean(wave * wave))), 1e-12)).astype(np.float32)


def process(
    audio: NDArray[np.float32], notes: Notes, params: dict[str, Any], rng: np.random.Generator
) -> tuple[NDArray[np.float32], Notes]:
    notes = [{**n} for n in notes]
    duration = len(audio) / SR
    mode = params.get("drive")
    drive_gain = params.get("drive_gain", 8.0)
    if mode == "tanh":
        audio = np.tanh(drive_gain * audio).astype(np.float32)
    elif mode == "hard":
        audio = np.clip(drive_gain * audio, -0.7, 0.7).astype(np.float32)
    elif mode == "asymmetric":
        audio = np.where(
            audio >= 0, np.tanh(drive_gain * audio), 0.4 * np.tanh(drive_gain * audio)
        ).astype(np.float32)
    if params.get("amp_eq"):
        audio = sosfilt(butter(2, (80, 4800), btype="bandpass", fs=SR, output="sos"), audio).astype(
            np.float32
        )
    if "shift" in params:
        shifted = librosa.effects.pitch_shift(audio, sr=SR, n_steps=params["shift"])
        dry_mix = params.get("dry_mix", 1.0)
        audio = (dry_mix * audio + params.get("shift_mix", 0.45) * shifted).astype(np.float32)
        notes.extend(
            {
                **n,
                "midi_pitch": n["midi_pitch"] + params["shift"],
                "kind": "effect_pitch",
                "gain": n.get("gain", 1) * params.get("shift_mix", 0.45),
            }
            for n in notes.copy()
        )
    if "delay" in params:
        original = audio.copy()
        original_notes = notes.copy()
        for repeat in range(1, params.get("repeats", 2) + 1):
            shift = round(params["delay"] * repeat * SR)
            if shift >= len(audio):
                continue
            audio[shift:] += params.get("echo_gain", 0.4) ** repeat * original[:-shift]
            notes.extend(
                {
                    **n,
                    "start_seconds": n["start_seconds"] + shift / SR,
                    "end_seconds": min(n["end_seconds"] + shift / SR, duration),
                    "kind": "effect_repeat",
                    "gain": n.get("gain", 1) * params.get("echo_gain", 0.4) ** repeat,
                }
                for n in original_notes
                if n["start_seconds"] + shift / SR < duration
            )
    if params.get("reverb"):
        impulse = np.zeros(round(0.6 * SR), dtype=np.float32)
        impulse[0] = 1
        time = np.arange(len(impulse)) / SR
        impulse += (rng.normal(size=len(impulse)) * np.exp(-time * 12) * 0.015).astype(np.float32)
        audio = fftconvolve(audio, impulse)[: len(audio)].astype(np.float32)
    if params.get("chorus"):
        time = np.arange(len(audio)) / SR
        positions = np.arange(len(audio)) - SR * (0.012 + 0.003 * np.sin(2 * np.pi * 0.8 * time))
        audio = (
            audio + 0.4 * np.interp(positions, np.arange(len(audio)), audio, left=0, right=0)
        ).astype(np.float32)
    if "detune" in params:
        audio = librosa.effects.pitch_shift(audio, sr=SR, n_steps=params["detune"] / 100)
        notes = [{**n, "midi_pitch": n["midi_pitch"] + params["detune"] / 100} for n in notes]
    audio = (audio * 10 ** (params.get("gain_db", 0) / 20)).astype(np.float32)
    if "snr" in params:
        noise = colored_noise(rng, params.get("noise_kind", "white"), len(audio))
        audio += noise * float(np.sqrt(np.mean(audio * audio))) * 10 ** (-params["snr"] / 20)
    return audio, notes


def build_cases() -> list[Case]:
    bank = load_bank(ROOT / "data/continuous-v1/validation_p2.npz")
    cases: list[Case] = []

    def add(
        group: str,
        name: str,
        events: Notes,
        params: dict[str, Any] | None = None,
        flags: tuple[str, ...] = (),
    ) -> None:
        params = params or {}
        rng = np.random.default_rng(20261031 + len(cases))
        audio = render(events, bank)
        audio *= 0.65 / max(float(np.max(np.abs(audio))), 1)
        audio, notes = process(audio, events, params, rng)
        for n in notes:
            n["end_seconds"] = min(n["end_seconds"], 2.0)
        unique = {
            (n["start_seconds"], n["end_seconds"], n["midi_pitch"], n["kind"]): n for n in notes
        }
        case: Case = {
            "id": f"{len(cases):04d}-{name}",
            "group": group,
            "audio": audio,
            "notes": list(unique.values()),
            "physical_events": events,
            "params": params,
            "flags": list(flags),
        }
        if any(n.get("curve") for n in events):
            time = np.arange(SAMPLES // HOP + 1) * HOP / SR
            n = events[0]
            case["curve_midi"] = n["midi_pitch"] + contour(time - n["start_seconds"], n["curve"])
            case["curve_active"] = (time >= n["start_seconds"]) & (time < n["end_seconds"])
        cases.append(case)

    for string, fret in bank:
        pitch = OPEN_PITCHES[string] + fret
        add("bank_single", f"string{string}-fret{fret}", [event(0.25, 0.55, pitch, (string, fret))])
    for pitch in (36, 40, 45, 50, 55, 59, 64, 69, 74, 79, 84, 88, 96, 100):
        for harmonics, name in ((None, "full"), ((2, 3, 4, 5, 6, 7, 8), "missing-fundamental")):
            add(
                "analytic_pitch",
                f"pitch{pitch}-{name}",
                [event(0.25, 0.65, pitch, harmonics=harmonics)],
            )
    for duration in (0.02, 0.03, 0.05, 0.08, 0.15, 0.3, 0.65, 0.9, 1.4):
        for pitch in (40, 64, 79):
            add(
                "duration",
                f"duration{duration}-pitch{pitch}",
                [event(0.2, duration, pitch)],
                flags=("resolution_limited",) if duration <= 0.03 else (),
            )
    for start in (0.0, 0.005, 0.015, 0.995, 1.6, 1.85):
        add(
            "boundary",
            f"start{start}",
            [event(start, min(0.4, 2 - start), 64)],
            flags=("right_censored",) if start >= 1.6 else (),
        )
    for interval in (0.04, 0.06, 0.08, 0.12, 0.2, 0.3):
        for gap in (0.0, 0.015, 0.04):
            for change in (0, 1):
                positions = [(2, i % 3) if change else (2, 0) for i in range(5)]
                events = [
                    event(
                        0.15 + i * interval,
                        max(0.015, interval - gap),
                        OPEN_PITCHES[p[0]] + p[1],
                        p,
                        gain=1 if i % 2 == 0 else 0.3,
                    )
                    for i, p in enumerate(positions)
                ]
                add(
                    "reattack" if not change else "fast_phrase",
                    f"repeat{interval}-gap{gap}-change{change}",
                    events,
                )
    shapes = [
        [(6, 0), (5, 2), (4, 2)],
        [(6, 0), (5, 2), (4, 2), (3, 1), (2, 0), (1, 0)],
        [(5, 3), (4, 2), (3, 0), (2, 1), (1, 0)],
        [(5, 0), (4, 2), (3, 2), (2, 1), (1, 0)],
        [(4, 0), (3, 2), (2, 3), (1, 3)],
        [(5, 3), (4, 2), (3, 0), (2, 3), (1, 3)],
        [(5, 2), (4, 3), (3, 4), (2, 3)],
        [(6, 3), (5, 2), (4, 3), (3, 0), (2, 0), (1, 1)],
    ]
    for shape_index, shape in enumerate(shapes):
        if not all(p in bank for p in shape):
            continue
        for direction in (0, 1):
            positions = shape if direction == 0 else shape[::-1]
            for spacing in (0, 0.002, 0.005, 0.01, 0.02, 0.035):
                notes = [
                    event(
                        0.25 + i * spacing,
                        0.6,
                        OPEN_PITCHES[s] + f,
                        (s, f),
                        gain=0.3 if i == 2 else 1,
                    )
                    for i, (s, f) in enumerate(positions)
                ]
                for drive in (False, True):
                    add(
                        "strum_drive" if drive else "strum_clean",
                        f"shape{shape_index}-dir{direction}-spacing{spacing}-drive{drive}",
                        notes,
                        {"drive": "tanh", "drive_gain": 15} if drive else {},
                    )
    base = [event(0.25, 0.55, 52, (4, 2))]
    chord = [
        event(0.25 + i * 0.01, 0.55, OPEN_PITCHES[s] + f, (s, f))
        for i, (s, f) in enumerate(shapes[1])
    ]
    for gain_db in (0, -12, -24, -36, -48, -60):
        for snr in (-5, 0, 10, 20, 40):
            for source, events in (("single", base), ("strum", chord)):
                add(
                    "gain_snr",
                    f"{source}-gain{gain_db}-snr{snr}",
                    events,
                    {"gain_db": gain_db, "snr": snr, "noise_kind": "pink"},
                )
    for gain in (1, 3, 8, 15, 30):
        for mode in ("tanh", "hard", "asymmetric"):
            for source, events in (("single", base), ("strum", chord)):
                add(
                    "nonlinear",
                    f"{source}-{mode}-gain{gain}",
                    events,
                    {"drive": mode, "drive_gain": gain, "amp_eq": True},
                )
    for pair in ((40, 45), (40, 47), (40, 52), (55, 59), (60, 61), (64, 65)):
        for dyad_mode in (None, "tanh", "hard"):
            add(
                "dyads",
                f"dyad{pair[0]}-{pair[1]}-{dyad_mode}",
                [event(0.25, 0.65, pitch) for pitch in pair],
                {"drive": dyad_mode, "drive_gain": 15},
            )
    for pitch in (40, 52, 64):
        for duration in (0.04, 0.08, 0.15):
            for gain_db in (0, -24):
                muted = event(0.25, duration, pitch)
                muted["palm_mute"] = True
                add("palm_mute", f"mute{pitch}-{duration}-{gain_db}", [muted], {"gain_db": gain_db})
    for source, events in (("single", base), ("strum", chord)):
        for snr in (0, 10, 20):
            add(
                "transient_over_note",
                f"{source}-click-snr{snr}",
                events,
                {"noise_kind": "clicks", "snr": snr},
            )
    for direction in (1, -1):
        for gain_db in (0, -36):
            pitches = [64, 64 + direction * 2, 64 + direction * 4]
            events = [event(0.25 + i * 0.3, 0.3, pitch) for i, pitch in enumerate(pitches)]
            add("legato", f"legato{direction}-{gain_db}", events)
            left, right = round(0.25 * SR), round(1.15 * SR)
            time = np.arange(right - left) / SR
            index = np.minimum((time / 0.3).astype(int), 2)
            frequency = 440 * 2 ** ((np.array(pitches)[index] - 69) / 12)
            phase = np.cumsum(2 * np.pi * frequency / SR)
            wave = sum(np.sin(phase * h) / h**1.3 for h in range(1, 7))
            wave *= 0.4 * 10 ** (gain_db / 20) / max(float(np.max(np.abs(wave))), 1e-8)
            cases[-1]["audio"] = np.zeros(SAMPLES, dtype=np.float32)
            cases[-1]["audio"][left:right] = wave.astype(np.float32)
    for delay in (0.06, 0.125, 0.2, 0.3, 0.45, 0.6):
        for echo_gain in (0.2, 0.4, 0.7):
            for source, events in (("single", base), ("strum", chord)):
                add(
                    "delay",
                    f"{source}-delay{delay}-mix{echo_gain}",
                    events,
                    {"delay": delay, "echo_gain": echo_gain, "repeats": 3},
                )
    for shift in (-12, 7, 12):
        for mix in (0.2, 0.45, 0.8):
            for source, events in (("single", base), ("strum", chord)):
                add(
                    "harmonizer",
                    f"{source}-shift{shift}-mix{mix}",
                    events,
                    {"shift": shift, "shift_mix": mix},
                )
                add(
                    "effects_chain",
                    f"{source}-shift{shift}-mix{mix}-delay-drive",
                    events,
                    {
                        "drive": "tanh",
                        "drive_gain": 10,
                        "shift": shift,
                        "shift_mix": mix,
                        "delay": 0.3,
                    },
                )
    for cents in (-45, -25, 25, 45):
        add("detune", f"detune{cents}", base, {"detune": cents}, flags=("fractional_pitch",))
    for mode in ("reverb", "chorus"):
        for source, events in (("single", base), ("strum", chord)):
            add(
                "unseen_effect",
                f"{source}-{mode}",
                events,
                {mode: True},
                flags=("effect_origins_unscored",),
            )
    for curve in ("bend", "slide", "vibrato"):
        for pitch in (52, 64):
            add(
                "continuous_pitch",
                f"{curve}-pitch{pitch}",
                [event(0.2, 1.4, pitch, curve=curve)],
                flags=("continuous_pitch_unimplemented",),
            )
    add(
        "unison",
        "same-pitch-two-strings",
        [event(0.25, 0.55, 64, (1, 0)), event(0.25, 0.55, 64, (2, 5))],
        flags=("string_multiplicity_unimplemented",),
    )
    for index, (kind, gain_db) in enumerate(
        (k, g)
        for k in ("silence", "white", "pink", "brown", "bandpass", "hum", "clicks", "dc")
        for g in (-90, -60, -40, -20)
    ):
        add("noise", f"noise-{kind}-{gain_db}", [])
        cases[-1]["audio"] = colored_noise(
            np.random.default_rng(73100 + index), kind, SAMPLES
        ) * 10 ** (gain_db / 20)
        cases[-1]["params"] = {"noise_kind": kind, "gain_db": gain_db}
    for noise_type in ("pink", "bandpass"):
        add(
            "muted_noise",
            f"unpitched-scrape-{noise_type}",
            [],
            flags=("unpitched_events_unimplemented",),
        )
        wave = colored_noise(np.random.default_rng(73104), noise_type, SAMPLES)
        gate = np.zeros(SAMPLES, dtype=np.float32)
        for start in (0.2, 0.6, 1.0):
            left = round(start * SR)
            gate[left : left + 1000] = np.hanning(1000) * 0.1
        cases[-1]["audio"] = wave * gate
    add("stereo", "mono-control", base)
    original = cases[-1]["audio"]
    for name, pair in (
        ("identical", (original, original)),
        ("opposite", (original, -original)),
        ("left-only-power-matched", (np.sqrt(2) * original, np.zeros_like(original))),
    ):
        add("stereo", name, base)
        cases[-1]["audio"] = np.column_stack(pair).astype(np.float32)
    add("formats", "encoding-control", base)
    original = cases[-1]["audio"]
    for subtype in ("PCM_16", "PCM_24"):
        buffer = io.BytesIO()
        sf.write(buffer, original, SR, format="WAV", subtype=subtype)
        buffer.seek(0)
        decoded, _ = sf.read(buffer, dtype="float32")
        add("formats", subtype.lower(), base)
        cases[-1]["audio"] = decoded
    for rate in (44100, 48000):
        add("formats", f"resample-{rate}", base)
        high = resample_poly(original, rate, SR)
        cases[-1]["audio"] = resample_poly(high, SR, rate)[:SAMPLES].astype(np.float32)
    add(
        "ambiguity",
        "echo-or-repicking-a",
        [event(0.2, 0.18, 52, (4, 2))],
        {"delay": 0.3},
        flags=("nonidentifiable_origin",),
    )
    echo = cases[-1]
    add("ambiguity", "echo-or-repicking-b", base, flags=("nonidentifiable_origin",))
    cases[-1]["audio"] = echo["audio"].copy()
    cases[-1]["notes"] = [{**n, "kind": "performed"} for n in echo["notes"]]
    cases[-1]["physical_events"] = cases[-1]["notes"]
    add("ambiguity", "fullwet-octave-a", [event(0.25, 0.55, 52)], flags=("nonidentifiable_origin",))
    shifted = cases[-1]
    shifted["notes"] = [event(0.25, 0.55, 40), {**event(0.25, 0.55, 52), "kind": "effect_pitch"}]
    shifted["physical_events"] = [event(0.25, 0.55, 40)]
    shifted["params"] = {"ideal_analytic_fullwet_shift": 12}
    add("ambiguity", "fullwet-octave-b", [event(0.25, 0.55, 52)], flags=("nonidentifiable_origin",))
    cases[-1]["audio"] = shifted["audio"].copy()
    for pitch in (24, 112):
        add(
            "range",
            f"outside-range-{pitch}",
            [event(0.25, 0.55, pitch)],
            flags=("outside_discrete_range",),
        )
    return cases
