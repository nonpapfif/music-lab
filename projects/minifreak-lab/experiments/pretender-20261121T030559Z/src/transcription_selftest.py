"""Exercise pitch, timing, simultaneous notes, side rejection, and split isolation."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


RATE = 44_100
DURATION = 20
NOTES = (
    (.43, .78, 60, .16),
    (.86, 1.45, 64, .14),
    (1.13, 1.55, 69, .11),
    (4.82, 5.21, 67, .13),
    (5.24, 5.78, 71, .14),
    (9.16, 9.62, 62, .16),
    (9.79, 10.35, 65, .15),
    (13.42, 13.79, 74, .14),
    (13.84, 14.33, 71, .13),
    (17.16, 17.59, 76, .16),
    (17.64, 18.19, 69, .14),
)
TRACER = (1.90, 3.20, 81, .47)
SIDE_NOTES = (TRACER, (6.65, 7.33, 55, .26), (10.7, 11.68, 72, .35))


def tone(length: int, onset: float, offset: float, note: int, volume: float) -> np.ndarray:
    result = np.zeros((length, 2), dtype=np.float32)
    start, stop = round(onset * RATE), round(offset * RATE)
    seconds = np.arange(stop - start) / RATE
    base = 2 * np.pi * 440 * 2 ** ((note - 69 + .08) / 12) * seconds
    env = np.minimum(1, seconds / .015) * np.minimum(1., seconds[::-1] / .030)
    for channel, phase in enumerate((0, .24)):
        partials = [.53, .46, .21, .11, .09]
        audio = sum(
            weight * np.sin(base * n + phase) for n, weight in enumerate(partials, 1)
        )
        result[start:stop, channel] = volume * env * audio
    return result


def verify_split(root: Path, target: np.ndarray) -> dict[str, object]:
    active_by_split = {}
    events_by_split = {}
    for split in ("fit", "heldout"):
        manifest = json.loads((root / f"performance/{split}.json").read_text())
        path = Path(manifest["target_wav"])
        assert path == root / f"performance/{split}-audio/target.wav", path
        mask = np.zeros(len(target), dtype=bool)
        for window in manifest["windows"]:
            mask[round(window["start_s"] * RATE):round(window["end_s"] * RATE)] = True
        rendered, rate = sf.read(path, dtype="float32", always_2d=True)
        assert rate == RATE and np.array_equal(rendered[mask], target[mask])
        assert np.count_nonzero(rendered[~mask]) == 0
        active_by_split[split] = mask
        events_by_split[split] = {item["id"] for item in manifest["events"]}
    assert not np.any(active_by_split["fit"] & active_by_split["heldout"])
    assert not events_by_split["fit"] & events_by_split["heldout"]
    return {
        "disjoint_target_samples": True,
        "outside_window_samples_zeroed": True,
        "event_counts": {split: len(events) for split, events in events_by_split.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    root = parser.parse_args().output.resolve()
    (root / "source").mkdir(parents=True, exist_ok=True)
    (root / "diagnostic").mkdir(parents=True, exist_ok=True)
    length = DURATION * RATE
    clean = sum(tone(length, *note) for note in NOTES)
    side = sum(tone(length, *note) for note in SIDE_NOTES)
    target = clean + .20 * side
    mix = clean + side
    sf.write(root / "source/synth209-229.wav", target, RATE, subtype="FLOAT")
    sf.write(root / "source/mv209-229.flac", mix, RATE, subtype="PCM_24")
    sf.write(root / "diagnostic/piano209-229.wav", side, RATE, subtype="FLOAT")
    subprocess.run([
        sys.executable, str(Path(__file__).with_name("transcribe.py")), "--run-dir", str(root)
    ], check=True)
    report = json.loads((root / "performance/performance.json").read_text())
    recovered = []
    for onset, offset, note, _ in NOTES:
        candidates = [
            e for e in report["events"]
            if e["midi"] == note and abs(e["onset_s"] - onset) < .105
        ]
        assert len(candidates) == 1, [onset, offset, note, candidates]
        event = candidates[0]
        assert abs(event["offset_s"] - offset) < .105, [offset, event]
        assert abs(event["f0_cents_from_midi"] - 8) < 18, event
        recovered.append(event["id"])
    extras = [event for event in report["events"] if event["id"] not in recovered]
    assert not extras, extras
    assert report["diagnostics"]["peak_candidate_polyphony"] == 2
    assert report["diagnostics"]["midi_validation"]["decoded_event_count"] == len(NOTES)
    checks = {
        "fixture_notes": len(NOTES),
        "recovered_notes": len(recovered),
        "extra_notes": len(extras),
        "timing_tolerance_s": .105,
        "fixture_detune_cents": 8,
        "simultaneous_notes_recovered": True,
        "independent_side_only_notes_rejected": len(SIDE_NOTES),
        "validation": verify_split(root, target),
        "midi": report["diagnostics"]["midi_validation"],
    }
    (root / "selftest.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
