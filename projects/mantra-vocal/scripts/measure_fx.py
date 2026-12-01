"""Measure individual Mantra AU controls against fixed synthetic audio and MIDI."""

import argparse
import csv
import json
import math
import re
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np
from scipy.io import wavfile
from scipy.signal import welch

RATE = 48000
BLOCK = 512
REPEATS = 3
KNOBS = (0.1, 0.5, 0.9)
SWITCH = (0, 1)
METRICS = (
    "rms_db",
    "side_db",
    "tail_db",
    "centroid_hz",
    "pitch_peak_hz",
    "first_echo_ms",
    "repeat_peak_ms",
    "late_decay_db",
    "right_minus_left_db",
)
BYPASS: dict[str, int | float] = {
    name + " Active": 0
    for name in (
        "Tune",
        "Gate",
        "Sculpt",
        "De-esser",
        "EQ",
        "Compressor",
        "Saturation",
        "Delay",
        "Reverb",
        "Modulation",
        "Doubler",
        "Limiter",
    )
}
BYPASS.update(
    {
        "Input Gain": 0.5,
        "Output Gain": 0.5,
        "Correction Section Active": 1,
        "Post FX Section Active": 1,
        "Harmonies Section Active": 0,
    }
)


def settings_matrix():
    groups = []

    def sweep(mode, base, control, values=KNOBS, midi=False):
        groups.append((mode, {**BYPASS, **base}, control, tuple(values), midi))

    harm = {
        "Harmonies Section Active": 1,
        "Harmonies MIDI Mode": 0,
        "Scale": 0,
        "Harmonies DI Mute": 1,
        "Harmonies Level": 0.85,
        "Harmonies Width": 0.8,
        "Harmonies Pitch Randomization": 0,
        "Harmonies Time Randomization": 0,
        "Harmonies Low Cut": 0,
        "Harmonies High Cut": 1,
        "Link Voice Pair 1": 0,
    }
    for pair in range(1, 5):
        for side in ("L", "R"):
            harm[f"Voice {pair} {side} Active"] = int(pair == 1)
    for side, pan in (("L", 0.15), ("R", 0.85)):
        voice = f"Voice 1 {side} "
        harm.update(
            {
                voice + "Level": 0.75,
                voice + "Pan": pan,
                voice + "Octave": 1,
                voice + "Semitones": 2 / 3,
                voice + "Offset": 0.5,
            }
        )
    for name in (
        "Level",
        "Width",
        "Pitch Randomization",
        "Time Randomization",
        "Low Cut",
        "High Cut",
    ):
        sweep("Harmony", harm, "Harmonies " + name)
    sweep("Harmony", harm, "Harmonies DI Mute", SWITCH)
    sweep("Harmony", {**harm, "Harmonies DI Mute": 0}, "Harmonies DI Level")
    sweep("Harmony", harm, "Harmonies Voice Solo Index", (0, 1, 2))
    for name, values in (
        ("Active", SWITCH),
        ("Level", KNOBS),
        ("Pan", KNOBS),
        ("Semitones", (0, 0.5, 1)),
        ("Octave", (0, 1, 2)),
        ("Offset", KNOBS),
    ):
        sweep("One voice", {**harm, "Voice 1 R Active": 0}, "Voice 1 L " + name, values)
    sweep("Pair", harm, "Link Voice Pair 1", SWITCH)
    diatonic = {**harm, "Scale": 1, "Voice 1 R Active": 0, "Voice 1 L Interval": 9 / 14}
    sweep("Diatonic", diatonic, "Voice 1 L Interval", (5 / 14, 0.5, 9 / 14))
    sweep("Diatonic", diatonic, "Scale", range(6))
    sweep("Diatonic", diatonic, "Key Root Note", (0, 3, 7))
    sweep("Diatonic", diatonic, "Harmonies Scale Snap", SWITCH)
    sweep(
        "Custom",
        {**diatonic, "Scale": 5},
        "Voice 1 L Custom Scale Steps",
        (0.4, 0.5, 0.6),
    )
    midi = {**harm, "Harmonies MIDI Mode": 1, "Harmonies MIDI Unison Mode": 0}
    for pair in range(1, 5):
        for side in ("L", "R"):
            midi[f"Voice {pair} {side} Active"] = 1
    sweep("MIDI", midi, "Harmonies MIDI Mode", SWITCH, True)
    sweep("MIDI", midi, "Harmonies MIDI Hold Mode", SWITCH, True)
    sweep("MIDI", midi, "Harmonies MIDI Unison Mode", SWITCH, True)
    unison = {**midi, "Harmonies MIDI Unison Mode": 1}
    sweep("MIDI unison", unison, "Harmonies MIDI Unison Voices", (0, 1, 2), True)
    sweep(
        "MIDI unison",
        {**unison, "Harmonies MIDI Unison Voices": 2},
        "Harmonies MIDI Unison Spread Amount",
        KNOBS,
        True,
    )

    for index, mode in enumerate(("Analog", "Circular", "Tape", "Dual")):
        d = {
            "Delay Active": 1,
            "Delay Type": index,
            "Delay Sync": 0,
            "Delay Sync Right": 0,
            "Delay Time": 0.31,
            "Delay Time Right": 0.40,
            "Delay Amount Main": 0.65,
            "Delay Feedback": 0.50,
            "Delay Duck Active": 0,
            "Delay Modulation": 0.25,
            "Delay Low Cut": 0,
            "Delay High Cut": 1,
        }
        for name in (
            "Time",
            "Feedback",
            "Modulation",
            "Low Cut",
            "High Cut",
            "Amount Main",
        ):
            sweep(mode, d, "Delay " + name)
        sweep(mode, {**d, **harm, "Delay Amount Main": 0}, "Delay Amount Harmonies")
        sweep(mode, d, "Delay Sync", SWITCH)
        sweep(mode, {**d, "Delay Sync": 1}, "Delay Sync Note", (7, 12, 15))
        sweep(mode, d, "Delay Duck Active", SWITCH)
        sweep(mode, {**d, "Delay Duck Active": 1}, "Delay Duck Amount")
        if mode in ("Analog", "Tape"):
            for name in ("Drive", "Width"):
                sweep(mode, d, "Delay " + name)
            sweep(mode, d, "Delay Ping Pong", SWITCH)
        if mode == "Circular":
            sweep(mode, d, "Delay Tap Count", (0, 0.4, 1))
            sweep(mode, d, "Delay Diffusion")
        if mode == "Dual":
            sweep(mode, d, "Delay Time Right")
            sweep(mode, d, "Delay Sync Right", SWITCH)
            sweep(
                mode, {**d, "Delay Sync Right": 1}, "Delay Sync Note Right", (7, 12, 15)
            )
    for index, mode in enumerate(("Hall", "Plate", "Ambiance")):
        r = {
            "Reverb Active": 1,
            "Reverb Type": index,
            "Reverb Amount Main": 0.5,
            "Reverb Decay": 0.4,
            "Reverb Pre-Delay": 0.1,
            "Reverb Duck Active": 0,
            "Reverb High Cut": 1,
            "Reverb Low Cut": 0,
        }
        for name in ("Pre-Delay", "Amount Main", "Low Cut", "High Cut"):
            sweep(mode, r, "Reverb " + name)
        sweep(mode, {**r, **harm, "Reverb Amount Main": 0}, "Reverb Amount Harmonies")
        sweep(mode, r, "Reverb Duck Active", SWITCH)
        sweep(mode, {**r, "Reverb Duck Active": 1}, "Reverb Duck Amount")
        if mode == "Ambiance":
            sweep(mode, r, "Reverb Size", SWITCH)
        else:
            sweep(mode, r, "Reverb Decay")
    for index, mode in enumerate(("Chorus", "Flanger", "Phaser")):
        m = {
            "Modulation Active": 1,
            "Modulation Type": index,
            "Modulation Amount Main Vocals": 0.65,
            "Modulation Rate": 0.4,
            "Modulation Depth": 0.6,
            "Modulation Width": 0.8,
            "Modulation Sync": 0,
        }
        for name in ("Rate", "Depth", "Width", "Amount Main Vocals"):
            sweep(mode, m, "Modulation " + name)
        sweep(
            mode,
            {**m, **harm, "Modulation Amount Main Vocals": 0},
            "Modulation Amount Harmonies",
        )
        sweep(mode, m, "Modulation Sync", SWITCH)
        sweep(mode, {**m, "Modulation Sync": 1}, "Modulation Sync Note", (5, 9, 13))
        if mode == "Phaser":
            sweep(mode, m, "Modulation Phaser Manual")
    for key in ("Doubler Spread", "Doubler Level"):
        sweep(
            "Doubler",
            {"Doubler Active": 1, "Doubler Level": 0.70, "Doubler Spread": 0.75},
            key,
        )
    sweep("Dry", {}, "Post FX Section Active", (1,))
    for mode, control, types, base in (
        (
            "Delay types",
            "Delay Type",
            4,
            {
                "Delay Active": 1,
                "Delay Sync": 0,
                "Delay Sync Right": 0,
                "Delay Amount Main": 0.7,
                "Delay Duck Active": 0,
            },
        ),
        (
            "Reverb types",
            "Reverb Type",
            3,
            {"Reverb Active": 1, "Reverb Amount Main": 0.7, "Reverb Duck Active": 0},
        ),
        (
            "Modulation types",
            "Modulation Type",
            3,
            {
                "Modulation Active": 1,
                "Modulation Depth": 0.65,
                "Modulation Amount Main Vocals": 0.7,
            },
        ),
    ):
        sweep(mode, base, control, range(types))
    for section in ("Delay", "Reverb", "Modulation", "Doubler"):
        sweep("Bypass " + section, {}, section + " Active", SWITCH)
    sweep("Bypass harmonies", harm, "Harmonies Section Active", SWITCH)
    sweep(
        "Bypass effects",
        {"Reverb Active": 1, "Reverb Amount Main": 0.7},
        "Post FX Section Active",
        SWITCH,
    )
    sweep("Pitch reference", diatonic, "Reference Pitch", (0, 0.5, 1))
    for pair in range(1, 5):
        for side in ("L", "R"):
            route = {
                **harm,
                "Voice 1 L Active": 0,
                "Voice 1 R Active": 0,
                f"Voice {pair} {side} Level": 0.8,
                f"Voice {pair} {side} Octave": 2,
                f"Link Voice Pair {pair}": 0,
            }
            sweep("Voice routing", route, f"Voice {pair} {side} Active", SWITCH)
    return groups


def make_source():
    audio = np.zeros(7 * RATE, dtype=float)
    rng = np.random.default_rng(220)
    burst = rng.normal(size=240) * np.hanning(240)
    audio[4800:5040] = burst * 0.28 / max(abs(burst))
    for a, b, f in (
        (1.6, 1.95, 220),
        (2.02, 2.30, 247),
        (2.33, 2.78, 196),
        (2.90, 3.85, 220),
    ):
        t = np.arange(round((b - a) * RATE)) / RATE
        phase = 2 * np.pi * f * t + 0.013 * np.sin(2 * np.pi * 4 * t)
        vowel = np.zeros_like(t)
        for h in range(1, 33):
            gain = (
                1
                + 3 * np.exp(-(((h * f - 780) / 210) ** 2))
                + 1.5 * np.exp(-(((h * f - 1500) / 330) ** 2))
            ) / h
            vowel += gain * np.sin(h * phase + 0.03 * h)
        envelope = np.minimum(1, t / 0.025) * np.minimum(1, (len(t) / RATE - t) / 0.05)
        start = round(a * RATE)
        audio[start : start + len(t)] = vowel * envelope * 0.14 / max(abs(vowel))
    return audio.astype("<f4")


def rms(y):
    return float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))


def db(value):
    return 20 * math.log10(max(1e-8, value))


def metrics(y):
    body = y[:, int(1.65 * RATE) : int(3.8 * RATE)]
    tail = y[:, 4 * RATE : 6 * RATE]
    mid = body.mean(axis=0)
    freq, power = welch(mid, RATE, nperseg=4096)
    sustain = y[0, int(3.1 * RATE) : int(3.7 * RATE)]
    spectrum = abs(np.fft.rfft(sustain * np.hanning(len(sustain)), n=RATE))
    echo = np.max(abs(y[:, int(0.12 * RATE) : int(1.55 * RATE)]), axis=0)
    hits = np.flatnonzero(echo > max(0.0001, echo.max() * 0.08))
    first = (0.02 + hits[0] / RATE) * 1000 if hits.size else math.nan
    peak = (0.02 + echo.argmax() / RATE) * 1000 if hits.size else math.nan
    return (
        db(rms(body)),
        db(rms((body[0] - body[1]) / 2)),
        db(rms(tail)),
        float(np.sum(freq * power) / max(1e-20, power.sum())),
        float(70 + np.argmax(spectrum[70:2000])) if rms(sustain) > 1e-6 else math.nan,
        first,
        peak,
        db(rms(y[:, 5 * RATE : 6 * RATE])) - db(rms(y[:, 4 * RATE : 5 * RATE])),
        db(rms(body[1])) - db(rms(body[0])),
    )


def run_group(payload):
    index, group, exe, source, out_dir, repeats = payload
    mode, base, control, levels, midi = group
    jobs = []
    for k, level in enumerate(levels):
        for rep in range(repeats):
            jobs.append(
                {
                    "id": f"g{index}-{k}-{rep}",
                    "midi": midi,
                    "settings": {**base, control: level},
                }
            )
    rows = []
    with tempfile.TemporaryDirectory(prefix="renders-", dir=out_dir) as tmp:
        temporary = Path(tmp)
        manifest = temporary / "jobs.json"
        manifest.write_text(json.dumps(jobs))
        subprocess.run(
            [str(exe), str(source), str(manifest), tmp], check=True, timeout=180
        )
        for k, level in enumerate(levels):
            for rep in range(repeats):
                job = jobs[k * repeats + rep]
                identifier = job["id"]
                actual = json.loads((temporary / (identifier + ".json")).read_text())
                errors = [
                    key
                    for key, value in job["settings"].items()
                    if abs(actual[key] - value) > 0.0001
                ]
                y = np.fromfile(temporary / (identifier + ".f32"), "<f4").reshape(
                    -1, 2, BLOCK
                )
                y = y.transpose(1, 0, 2).reshape(2, -1)
                if not np.isfinite(y).all():
                    raise ValueError(f"Nonfinite samples in {identifier}")
                values = dict(zip(METRICS, metrics(y), strict=True))
                rows.append(
                    dict(
                        mode=mode,
                        control=control,
                        level=level,
                        repeat=rep + 1,
                        readback=actual[control],
                        mismatch="|".join(errors),
                        **values,
                    )
                )
                if rep == 0 and (mode, control) in DEMOS and k in (0, len(levels) - 1):
                    key = re.sub(
                        r"[^a-z0-9]+", "-", mode + "-" + control, flags=re.IGNORECASE
                    ).lower()
                    np.save(out_dir / f"{key}-{k}.npy", y)
    return rows


DEMOS = {
    ("Dry", "Post FX Section Active"),
    ("Doubler", "Doubler Spread"),
    ("Analog", "Delay Feedback"),
    ("Hall", "Reverb Decay"),
    ("One voice", "Voice 1 L Octave"),
    ("Chorus", "Modulation Depth"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument(
        "--group", type=int, action="append", help="Zero-based group index"
    )
    args = parser.parse_args()
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    exe = folder / "host"
    subprocess.run(
        [
            "swiftc",
            "-O",
            "-suppress-warnings",
            str(Path(__file__).with_name("render_fx.swift")),
            "-o",
            str(exe),
        ],
        check=True,
    )
    source = folder / "input.f32"
    make_source().tofile(source)
    groups = [
        (i, g)
        for i, g in enumerate(settings_matrix())
        if args.group is None or i in args.group
    ]
    jobs = [(i, g, exe, source, folder, args.repeats) for i, g in groups]
    with (
        ThreadPoolExecutor(max_workers=args.workers) as pool,
        (folder / "raw.csv").open("w") as raw,
    ):
        writer = None
        for data in pool.map(run_group, jobs):
            if writer is None:
                writer = csv.DictWriter(raw, fieldnames=list(data[0]))
                writer.writeheader()
            writer.writerows(data)
            raw.flush()
            print(data[0]["mode"], data[0]["control"], len(data), flush=True)
    summarize(folder)


def summarize(folder):
    groups = defaultdict(list)
    with (folder / "raw.csv").open() as stream:
        for row in csv.DictReader(stream):
            groups[row["mode"], row["control"], row["level"]].append(row)
    requests = [
        {"control": control, "value": float(rows[0]["readback"])}
        for (mode, control, level), rows in groups.items()
    ]
    label_request = folder / "label-request.json"
    label_request.write_text(json.dumps(requests))
    response = subprocess.run(
        [str(folder / "host"), "--labels", str(label_request)],
        capture_output=True,
        text=True,
        check=True,
    )
    labels = dict(zip(groups, json.loads(response.stdout), strict=True))
    fields = [
        "mode",
        "control",
        "level",
        "n",
        "readback",
        "display_value",
        "mismatch",
        *METRICS,
        "body_span_db",
        "side_span_db",
        "tail_span_db",
    ]
    with (folder / "fx-sweep.csv").open("w") as out:
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        for (mode, control, level), rows in groups.items():
            result = {
                "mode": mode,
                "control": control,
                "level": level,
                "n": len(rows),
                "readback": rows[0]["readback"],
                "display_value": labels[(mode, control, level)],
                "mismatch": "|".join(
                    sorted({r["mismatch"] for r in rows if r["mismatch"]})
                ),
            }
            for key in METRICS:
                vals = [float(r[key]) for r in rows if math.isfinite(float(r[key]))]
                result[key] = round(median(vals), 3) if vals else ""
            for target, key in (
                ("body_span_db", "rms_db"),
                ("side_span_db", "side_db"),
                ("tail_span_db", "tail_db"),
            ):
                vals = [float(r[key]) for r in rows]
                result[target] = round(max(vals) - min(vals), 3)
            writer.writerow(result)
    clips = []
    cues = []
    preview_order = ("dry-", "one-voice-", "doubler-", "chorus-", "analog-", "hall-")
    previews = sorted(
        folder.glob("*.npy"),
        key=lambda path: (
            next(
                i
                for i, prefix in enumerate(preview_order)
                if path.name.startswith(prefix)
            ),
            path.name,
        ),
    )
    for path in previews:
        audio = np.load(path)[:, int(1.35 * RATE) : int(5.05 * RATE)].T
        start = sum(len(c) for c in clips) / RATE
        cues.append([round(start, 2), round(start + len(audio) / RATE, 2), path.stem])
        clips.extend((audio, np.zeros((int(0.3 * RATE), 2), dtype=np.float32)))
    if clips:
        joined = np.concatenate(clips)
        gain = 0.83 / max(np.max(abs(joined)), 1e-8)
        wavfile.write(
            folder / "fx-ab.wav", RATE, np.rint(joined * gain * 32767).astype(np.int16)
        )
        (folder / "cues.json").write_text(json.dumps(cues, indent=2))


if __name__ == "__main__":
    main()
