"""End-to-end dry matcher smoke on generated audio only."""

import argparse
import struct
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

import match_run
from match_delivery import evaluate_phase
from match_dsp import SAMPLE_RATE, DryHost, render, stamps, write_wav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    performance = root / "performance"
    match = root / "match"
    source = root / "source"
    for folder in (match, source):
        folder.mkdir(parents=True)
    events = [
        {"onset_s": start, "offset_s": start + 0.14, "midi": midi, "velocity": 87,
         "confidence": 0.97}
        for start, midi in [(0.20, 53), (0.41, 65), (1.0, 58), (1.22, 70),
                            (7.24, 60), (7.50, 68), (8.22, 57), (8.4, 72)]
    ]
    split = {
        "fit": [(0.14, 0.62), (7.16, 7.72)],
        "heldout": [(0.92, 1.43), (8.16, 8.62)],
    }
    audio = render(DryHost(), "Basic Waves", (0.5, 0.5, 0.5), stamps(events), 20.0)
    write_wav(source / "synth209-229.wav", audio)
    match_run.atomic_json(performance.parent / "match/synthetic-truth.json", {
        "engine": "Basic Waves", "knobs": [0.5, 0.5, 0.5], "events": events,
    })
    for segment, windows in split.items():
        destination = performance / (segment + "-audio") / "target.wav"
        destination.parent.mkdir(parents=True)
        target = np.zeros_like(audio)
        evidence = {
            "time_origin": "clip_relative_seconds",
            "target_wav": str(destination),
            "windows": [],
            "events": [],
        }
        for index, (left, right) in enumerate(windows):
            window = slice(round(left * SAMPLE_RATE), round(right * SAMPLE_RATE))
            target[:, window] = audio[:, window]
            evidence["windows"].append({"id": f"{segment}-{index}", "start_s": left, "end_s": right})
            evidence["events"].extend(e for e in events if left <= e["onset_s"] < right)
        write_wav(destination, target)
        match_run.atomic_json(performance / (segment + ".json"), evidence)
    match_run.atomic_json(performance / "performance.json", {
        "time_origin": "clip_relative_seconds", "events": events,
    })
    track_data = b"\x00\x90\x3c\x5a\x78\x80\x3c\x00\x00\xff\x2f\x00"
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 120)
    (performance / "target.mid").write_bytes(
        header + b"MTrk" + struct.pack(">I", len(track_data)) + track_data
    )
    match_run.TRAIN_PER_ENGINE = 24
    match_run.SYNTHETIC_VALIDATION_PER_ENGINE = 1
    match_run.GLOBAL_PER_ENGINE = 1
    match_run.LOCAL_ROUNDS = (1, 1, 1)
    match_run.FINALIST_ENGINES = (2, 1, 1)
    match_run.LOCAL_SCALES = (0.095, 0.012, 0.001)
    deadline = datetime.now(UTC) + timedelta(minutes=15)
    match_run.search_phase(argparse.Namespace(workers=6), root, match, deadline)
    evaluate_phase(root, match, deadline)
    status = (match / "status.json").read_text()
    report = (root / "delivery/report.json").read_text()
    assert '"state": "completed"' in status
    assert '"engine": "Basic Waves"' in status
    assert '"human_listening_assessed": false' in report
    print("synthetic_search_and_evaluation_verified")


if __name__ == "__main__":
    main()
