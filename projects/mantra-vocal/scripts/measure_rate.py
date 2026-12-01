"""Measure cyclic amplitude changes from free-running Mantra modulation effects."""

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from measure_fx import BLOCK, BYPASS, RATE, REPEATS


def envelope_peaks(audio):
    hop = 240
    window = 960
    carriers = (300, 800, 1700)
    segment = audio[:, RATE : 14 * RATE]
    frames = np.lib.stride_tricks.sliding_window_view(segment, window, axis=1)[:, ::hop]
    t = np.arange(window) / RATE
    power = np.zeros(4097)
    for frequency in carriers:
        kernel = np.hanning(window) * np.exp(-2j * np.pi * frequency * t)
        envelopes = np.abs(np.einsum("ctw,w->ct", frames, kernel))
        envelopes -= envelopes.mean(axis=1, keepdims=True)
        transformed = np.fft.rfft(
            envelopes * np.hanning(envelopes.shape[1]), n=8192, axis=1
        )
        power += (np.abs(transformed) ** 2).sum(axis=0)
    freqs = np.fft.rfftfreq(8192, d=hop / RATE)
    peaks, _ = find_peaks(power, distance=5)
    peaks = peaks[(freqs[peaks] >= 0.15) & (freqs[peaks] < 35)]
    if not len(peaks):
        return []
    strongest = peaks[np.argsort(power[peaks])[::-1]]
    return [
        round(freqs[i], 3)
        for i in strongest[:3]
        if power[i] > power[strongest[0]] * 0.001
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    host = args.host.resolve()
    t = np.arange(15 * RATE) / RATE
    signal = sum(0.035 * np.sin(2 * np.pi * freq * t) for freq in (300, 800, 1700))
    with tempfile.TemporaryDirectory() as temp, args.output.open("x") as stream:
        folder = Path(temp)
        source = folder / "input.f32"
        signal.astype("<f4").tofile(source)
        writer = csv.writer(stream)
        writer.writerow(
            ["mode", "au_rate", "repeat", "strongest_cycle_hz", "other_cycles_hz"]
        )
        for index, mode in enumerate(("Chorus", "Flanger", "Phaser")):
            jobs = []
            for rate in (0.1, 0.5, 0.9):
                for repeat in range(1, REPEATS + 1):
                    settings = {
                        **BYPASS,
                        "Modulation Active": 1,
                        "Modulation Type": index,
                        "Modulation Sync": 0,
                        "Modulation Amount Main Vocals": 0.7,
                        "Modulation Width": 0.8,
                        "Modulation Depth": 0.8,
                        "Modulation Rate": rate,
                    }
                    jobs.append(
                        {
                            "id": f"{index}-{rate}-{repeat}",
                            "settings": settings,
                            "midi": False,
                        }
                    )
            manifest = folder / "jobs.json"
            manifest.write_text(json.dumps(jobs))
            subprocess.run(
                [str(host), str(source), str(manifest), str(folder)],
                check=True,
                timeout=180,
            )
            for job in jobs:
                name = job["id"]
                actual = json.loads((folder / (name + ".json")).read_text())
                if not all(
                    abs(actual[k] - v) < 0.0001 for k, v in job["settings"].items()
                ):
                    raise ValueError(f"Parameter mismatch in {name}")
                path = folder / (name + ".f32")
                audio = (
                    np.fromfile(path, "<f4")
                    .reshape(-1, 2, BLOCK)
                    .transpose(1, 0, 2)
                    .reshape(2, -1)
                )
                if not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.001:
                    raise ValueError(f"Invalid output in {name}")
                hz = envelope_peaks(audio)
                writer.writerow(
                    [
                        mode,
                        actual["Modulation Rate"],
                        name.split("-")[-1],
                        hz[0] if hz else "",
                        "/".join(map(str, hz[1:])),
                    ]
                )
                path.unlink()
            stream.flush()


if __name__ == "__main__":
    main()
