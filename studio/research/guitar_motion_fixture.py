"""Deterministic, exact-clock artificial guitar pitch-motion and attack fixture."""

import argparse
import json
from pathlib import Path
from typing import Any

import mido
import numpy as np
import soundfile as sf

RATE = 48000
TICKS = 480
BEND_RANGE = 4


def fixture(output: Path, seed: int, *, varied: bool = False) -> None:
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    refs: list[dict[str, Any]] = []
    midi = mido.MidiFile(ticks_per_beat=TICKS)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500000))
    bend_range = 8 if varied else BEND_RANGE
    for ctl, val in ((101, 0), (100, 0), (6, bend_range), (38, 0)):
        track.append(mido.Message("control_change", control=ctl, value=val))
    audio = []
    absolute_tick = 0
    clock = 0
    kinds = [
        "normal",
        "bend_half",
        "bend_full",
        "bend_release",
        "slide_up",
        "slide_down",
        "hammer_on",
        "pull_off",
        "vibrato",
    ]
    if varied:
        kinds.append("bend_pre")
    for repetition in range(6):
        for kind in kinds:
            pitch = int(rng.integers(52, 77))
            dur = 1.5 if kind == "vibrato" else 1.0
            start = absolute_tick / (TICKS * 2)
            t = np.arange(round(dur * RATE)) / RATE
            change = float(rng.uniform(0.13, 0.3)) if varied else 0.25
            step = 2 if kind in ("slide_up", "hammer_on") else -2
            motion: np.ndarray = np.zeros(len(t))
            if kind in ("bend_half", "bend_full", "bend_release", "slide_up", "slide_down"):
                amount = 1 if kind == "bend_half" else -2 if kind == "slide_down" else 2
                ramp_time = 0.22 if kind.startswith("bend") else 0.085
                if varied and kind.startswith("slide"):
                    amount = (1 if kind == "slide_up" else -1) * int(rng.integers(1, 8))
                    motion = np.sign(amount) * np.clip(
                        np.floor((t - change) / rng.uniform(0.02, 0.04)), 0, abs(amount)
                    )
                else:
                    ramp_time = float(rng.uniform(0.07, 0.4)) if varied else ramp_time
                    motion = amount * np.clip((t - change) / ramp_time, 0, 1)
                if kind == "bend_release":
                    motion *= np.clip((0.8 - t) / 0.24, 0, 1)
            elif kind == "bend_pre":
                motion = 2 * np.clip((0.65 - t) / 0.25, 0, 1)
            elif kind in ("hammer_on", "pull_off"):
                motion = float(step) * (t >= change)
            elif kind == "vibrato":
                depth = float(rng.uniform(0.08, 0.45)) if varied else 0.20
                rate = float(rng.uniform(3, 9)) if varied else 5.5
                motion = depth * np.sin(2 * np.pi * rate * np.maximum(t - 0.18, 0)) * (t >= 0.18)
            f = 440 * 2 ** ((pitch + motion - 69) / 12)
            phase = 2 * np.pi * np.cumsum(f) / RATE
            env = np.exp(-2.5 * t) * np.minimum(t / 0.006, 1)
            # Harmonic plucked-string surrogate, not sampled or human guitar DI.
            wave = sum((1 / k**1.2) * np.sin(k * phase) * np.exp(-0.8 * k * t) for k in range(1, 9))
            wave = 0.15 * env * wave
            wave += 0.018 * rng.normal(size=len(t)) * np.exp(-80 * t)
            audio.append(np.r_[wave, np.zeros(RATE // 2)])
            track.append(
                mido.Message("note_on", note=pitch, velocity=90, time=absolute_tick - clock)
            )
            clock = absolute_tick
            if kind in ("hammer_on", "pull_off"):
                tick = absolute_tick + round(change * TICKS * 2)
                track.append(mido.Message("note_off", note=pitch, velocity=0, time=tick - clock))
                track.append(mido.Message("note_on", note=pitch + step, velocity=60, time=0))
                clock = tick
                refs.append({"pitch": pitch, "start": start, "end": start + change, "kinds": []})
                refs.append(
                    {
                        "pitch": pitch + step,
                        "start": start + change,
                        "end": start + dur,
                        "kinds": [kind],
                        "from_pitch": pitch,
                    }
                )
                pitch += step
            else:
                label = (
                    "bend"
                    if kind.startswith("bend")
                    else "slide"
                    if kind.startswith("slide")
                    else kind
                )
                refs.append(
                    {
                        "pitch": pitch,
                        "start": start,
                        "end": start + dur,
                        "kinds": [] if kind == "normal" else [label],
                        "exact": kind,
                    }
                )
                # MIDI pitch-wheel values and waveform share the exact time/pitch schedule.
                for i in range(0, len(t), RATE // 100):
                    tick = absolute_tick + round(i / RATE * TICKS * 2)
                    val = int(np.clip(round(motion[i] / bend_range * 8192), -8192, 8191))
                    if val or i > 0 and motion[i - RATE // 100] != 0:
                        track.append(mido.Message("pitchwheel", pitch=val, time=tick - clock))
                        clock = tick
            end_tick = absolute_tick + round(dur * TICKS * 2)
            track.append(mido.Message("note_off", note=pitch, velocity=0, time=end_tick - clock))
            track.append(mido.Message("pitchwheel", pitch=0, time=0))
            clock = end_tick
            absolute_tick = end_tick + TICKS
    x = np.concatenate(audio)
    sf.write(output / "di.wav", x, RATE, subtype="FLOAT")
    midi.save(output / "fixture.mid")
    (output / "references.json").write_text(json.dumps(refs, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--varied", action="store_true")
    args = parser.parse_args()
    fixture(args.output, args.seed, varied=args.varied)
