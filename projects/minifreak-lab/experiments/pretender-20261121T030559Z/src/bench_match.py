"""Measure MiniFreak V throughput on a fixed synthetic MIDI phrase."""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "/Volumes/external/MiniFreak/dry-osc1-blind-20261120/src")
from dry_host import BUFFER_SIZE, ENGINES, SAMPLE_RATE, DryHost

HOST = None


def initialize():
    global HOST
    HOST = DryHost()


def benchmark(item):
    index, duration = item
    engine = ENGINES[index % len(ENGINES)]
    rng = np.random.default_rng(index + 1837)
    pitches = [42, 48, 53, 58, 62, 67, 73, 79]
    times = np.arange(0.12, duration - 0.36, 0.37)
    events = [
        event
        for i, onset in enumerate(times)
        for event in (
            (bytes((0x90, pitches[i % len(pitches)], 90)), float(onset)),
            (bytes((0x80, pitches[i % len(pitches)], 0)), float(onset + 0.28)),
        )
    ]
    start = time.monotonic()
    values = []
    for knobs in rng.random((12, 3)):
        HOST._set_state(HOST.plugin, HOST.preset_bytes(engine, knobs))
        audio = HOST.plugin(
            events, duration=duration, sample_rate=SAMPLE_RATE,
            buffer_size=BUFFER_SIZE, num_channels=2, reset=True,
        )
        values.append(float(np.sqrt(np.mean(audio**2))))
    return {"engine": engine, "duration": duration, "seconds": time.monotonic() - start,
            "patches": len(values), "minimum_rms": min(values)}


def main():
    workers = int(sys.argv[1])
    start = time.monotonic()
    arguments = [(i, d) for d in (2.5, 6.0, 12.0) for i in (0, 3, 8, 15, 20, 22)]
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        result = list(pool.map(benchmark, arguments))
    print(json.dumps({"workers": workers, "seconds": time.monotonic() - start,
                      "renders": result}, indent=2))


if __name__ == "__main__":
    main()
