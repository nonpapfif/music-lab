"""Run the same Basic Pitch frame sequence in bounded, isolated CPU batches."""

import argparse
import json
import resource
import subprocess
import sys
from pathlib import Path

import numpy as np

from acoustic.features import RATE, Audio
from acoustic.note_model import HOP, MARGIN, OUTPUT_FRAMES, WINDOW, BasicPitch, NoteSpan
from acoustic.note_release import refine_synth_releases

ADVANCE = WINDOW - 2 * MARGIN * HOP


def activation_batch(padded_path: Path, first: int, stop: int, output: Path) -> None:
    padded = np.load(padded_path, mmap_mode="r")
    model = BasicPitch()
    notes, attacks = [], []
    for index in range(first, stop):
        start = index * ADVANCE
        frame = padded[start : start + WINDOW].reshape(1, WINDOW, 1)
        note, attack = model.session.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
            {"serving_default_input_2:0": frame},
        )
        notes.append(note[0, MARGIN:-MARGIN])
        attacks.append(attack[0, MARGIN:-MARGIN])
    np.savez_compressed(output, activity=np.concatenate(notes), attacks=np.concatenate(attacks))
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    output.with_suffix(".json").write_text(json.dumps({"peak_rss_bytes": peak}) + "\n")


def bounded_activations(
    audio: Audio, folder: Path, *, batch_windows: int = 16
) -> tuple[Audio, Audio, float]:
    """Restart the ONNX allocator between batches without changing frame inputs."""
    if batch_windows <= 0:
        raise ValueError("Batch size must be positive")
    folder.mkdir(parents=True, exist_ok=True)
    padded_path = folder / "padded-float32.npy"
    np.save(padded_path, np.pad(audio.astype(np.float32), (MARGIN * HOP, WINDOW)))
    windows = (len(audio) + ADVANCE - 1) // ADVANCE
    activity, attacks = [], []
    for first in range(0, windows, batch_windows):
        stop = min(windows, first + batch_windows)
        target = folder / f"activations-{first:05d}-{stop:05d}.npz"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "research.chord_idmt_activation",
                str(padded_path),
                str(first),
                str(stop),
                str(target),
            ],
            check=True,
        )
        receipt = json.loads(target.with_suffix(".json").read_text())
        if receipt["peak_rss_bytes"] > 3 * 1024**3:
            raise MemoryError("IDMT activation batch exceeded the small-model memory budget")
        with np.load(target) as result:
            activity.append(result["activity"])
            attacks.append(result["attacks"])
    sample_step = ADVANCE / (OUTPUT_FRAMES - 2 * MARGIN)
    count = int(np.ceil(len(audio) / sample_step))
    return np.concatenate(activity)[:count], np.concatenate(attacks)[:count], sample_step


def bounded_predict(audio: Audio, family: str, folder: Path) -> list[NoteSpan]:
    activity, attacks, sample_step = bounded_activations(audio, folder)
    if family not in ("keys", "synth"):
        raise ValueError("IDMT probe only supports the frozen keyboard and synth routes")
    settings = (0.20, 0.70, 10) if family == "synth" else (0.29, 0.52, 7)
    spans = BasicPitch._decode(activity, attacks, len(audio), sample_step, *settings)
    if family == "synth" and spans:
        return refine_synth_releases(audio, spans, activity, attacks, sample_step / RATE)
    return spans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("padded", type=Path)
    parser.add_argument("first", type=int)
    parser.add_argument("stop", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    activation_batch(args.padded, args.first, args.stop, args.output)


if __name__ == "__main__":
    main()
