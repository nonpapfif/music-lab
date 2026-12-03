from __future__ import annotations

import argparse
import json
import os
import time
from itertools import pairwise
from pathlib import Path
from typing import Any

from musiccopy.runtime import ROOT

os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".cache/tabcnn/numba"))

import librosa
import mido
import numpy as np
import onnxruntime as ort
import soundfile as sf
from numpy.typing import NDArray

from acoustic.file_identity import file_sha256
from acoustic.midi_events import append_pitched_notes

SAMPLE_RATE = 22050
HOP = 512
TUNING_LOW_TO_HIGH = (40, 45, 50, 55, 59, 64)
MODEL_SHA256 = "8d9ce59157bdab37fb4816d32d7f29f3da0cdbf3c7876707c819af4d1f88e6b7"
TRANSITION_PENALTY = 1.5


def context_windows(features: NDArray[np.float32]) -> NDArray[np.float32]:
    if features.ndim != 2 or features.shape[1] != 192:
        raise ValueError("Expected features with shape [frames, 192]")
    padded = np.pad(features, ((4, 4), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, 9, axis=0)
    return np.ascontiguousarray(windows[..., None], dtype=np.float32)


def extract_features(
    waveform: NDArray[np.float32],
    sample_rate: int,
) -> tuple[NDArray[np.float32], NDArray[np.float64]]:
    mono = waveform.mean(axis=1)
    mono = librosa.resample(mono, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    magnitude = np.abs(
        librosa.cqt(
            mono,
            sr=SAMPLE_RATE,
            hop_length=HOP,
            fmin=librosa.note_to_hz("C1"),
            n_bins=192,
            bins_per_octave=24,
            tuning=0,
        )
    )
    decibels = librosa.amplitude_to_db(magnitude, ref=np.max)
    features = (decibels - decibels.min()) / (np.ptp(decibels) + 1e-9)
    attacks = librosa.onset.onset_detect(
        y=mono,
        sr=SAMPLE_RATE,
        hop_length=256,
        units="time",
        backtrack=False,
    )
    return features.T.astype(np.float32), attacks


def decode_states(log_probabilities: NDArray[np.float32]) -> NDArray[np.int64]:
    frames, strings, states = log_probabilities.shape
    result = np.zeros((frames, strings), dtype=np.int64)
    transition = np.full((states, states), -TRANSITION_PENALTY, dtype=np.float32)
    np.fill_diagonal(transition, 0.0)
    state_indices = np.arange(states)
    for string in range(strings):
        scores = log_probabilities[0, string].copy()
        previous = np.zeros((frames, states), dtype=np.int64)
        for frame in range(1, frames):
            candidates = scores[:, None] + transition
            previous[frame] = candidates.argmax(axis=0)
            scores = log_probabilities[frame, string] + candidates[previous[frame], state_indices]
        state = int(scores.argmax())
        for frame in range(frames - 1, -1, -1):
            result[frame, string] = state
            state = int(previous[frame, state])
    return result


def decode_notes(
    log_probabilities: NDArray[np.float32],
    duration: float,
    offset: float,
    attacks: NDArray[np.float64],
) -> list[dict[str, Any]]:
    if log_probabilities.ndim != 3 or log_probabilities.shape[1:] != (6, 21):
        raise ValueError("Expected model output with shape [frames, 6, 21]")
    if not np.all(np.isfinite(log_probabilities)):
        raise ValueError("Nonfinite model output")
    probabilities = np.exp(log_probabilities)
    if not np.allclose(probabilities.sum(axis=-1), 1, atol=1e-4):
        raise ValueError("Expected per-string normalized log probabilities")
    classes = decode_states(log_probabilities)
    frame_seconds = HOP / SAMPLE_RATE
    attack_frames = {round(float(t) / frame_seconds) for t in attacks}
    notes: list[dict[str, Any]] = []
    for axis, open_pitch in enumerate(TUNING_LOW_TO_HIGH):
        labels = classes[:, axis]
        boundaries = np.flatnonzero(np.diff(labels)) + 1
        points = np.concatenate(([0], boundaries, [len(labels)]))
        for start, stop in pairwise(points):
            label = int(labels[start])
            if label == 0:
                continue
            cuts = [int(start)]
            for attack in sorted(attack_frames):
                if attack - cuts[-1] >= 2 and stop - attack >= 2:
                    cuts.append(attack)
            cuts.append(int(stop))
            for index, (left, right) in enumerate(pairwise(cuts)):
                begin = min(left * frame_seconds, duration)
                end = min(right * frame_seconds, duration)
                if end <= begin:
                    continue
                notes.append(
                    {
                        "pitch": open_pitch + label - 1,
                        "string": 6 - axis,
                        "fret": label - 1,
                        "start_seconds": offset + begin,
                        "end_seconds": offset + end,
                        "relative_start_seconds": begin,
                        "relative_end_seconds": end,
                        "mean_class_probability": float(
                            probabilities[left:right, axis, label].mean()
                        ),
                        "attack_basis": "string_state_change" if index == 0 else "spectral_onset",
                    }
                )
    return sorted(notes, key=lambda note: (note["start_seconds"], note["string"]))


def write_midi(notes: list[dict[str, Any]], path: Path) -> None:
    midi = mido.MidiFile(ticks_per_beat=1000)
    tempo = 500000
    for string in range(1, 7):
        track = mido.MidiTrack()
        midi.tracks.append(track)
        track.append(mido.MetaMessage("track_name", name=f"String {string} candidates"))
        track.append(mido.MetaMessage("set_tempo", tempo=tempo))
        track.append(mido.Message("program_change", channel=string - 1, program=27))
        events = []
        for note in notes:
            if note["string"] != string:
                continue
            for kind, time_key in [
                (1, "relative_start_seconds"),
                (0, "relative_end_seconds"),
            ]:
                tick = round(mido.second2tick(note[time_key], midi.ticks_per_beat, tempo))
                events.append((tick, kind, note["pitch"]))
        append_pitched_notes(track, events, string - 1, 85)
    midi.save(str(path))


def infer_frames(
    waveform: NDArray[np.float32], sample_rate: int, model: Path
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float64]]:
    if file_sha256(model) != MODEL_SHA256:
        raise ValueError("Expected the pinned GuitarProFX model, not vanilla TabCNN")
    features, attacks = extract_features(waveform, sample_rate)
    windows = context_windows(features)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    log_probabilities = np.concatenate(
        [
            session.run(["output"], {"input": windows[left : left + 64]})[0]
            for left in range(0, len(windows), 64)
        ]
    )
    if (
        log_probabilities.ndim != 3
        or log_probabilities.shape[1:] != (6, 21)
        or not np.all(np.isfinite(log_probabilities))
        or not np.allclose(np.exp(log_probabilities).sum(axis=-1), 1, atol=1e-4)
    ):
        raise ValueError("Expected finite normalized TabCNN string-state log probabilities")
    return log_probabilities, features, attacks


def transcribe(
    source: Path,
    model: Path,
    output: Path,
    start: float,
    duration: float,
) -> dict[str, Any]:
    if start < 0 or duration <= 0:
        raise ValueError("Start must be nonnegative and duration positive")
    model_hash = file_sha256(model)
    if model_hash != MODEL_SHA256:
        raise ValueError("Expected the pinned GuitarProFX model, not vanilla TabCNN")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "notes.json").exists():
        raise FileExistsError("An experiment output already exists at this path")
    with sf.SoundFile(source) as stream:
        sample_rate = stream.samplerate
        stream.seek(round(start * sample_rate))
        waveform = stream.read(round(duration * sample_rate), dtype="float32", always_2d=True)
    if not len(waveform):
        raise ValueError("Empty audio selection")
    duration = len(waveform) / sample_rate
    began = time.monotonic()
    log_probabilities, features, attacks = infer_frames(waveform, sample_rate, model)
    notes = decode_notes(log_probabilities, duration, start, attacks)
    record = {
        "status": "model_candidates_not_listening_verified",
        "source": str(source.resolve()),
        "source_sha256": file_sha256(source),
        "target_instrument": "guitar",
        "model": "cstr/tabcnn-onnx/tabcnn-gpfx.onnx",
        "model_sha256": model_hash,
        "model_revision": "886ead7d8b67db58503bd79f80781724dd33dd60",
        "start_seconds": start,
        "end_seconds": start + duration,
        "elapsed_seconds": time.monotonic() - began,
        "sample_rate": SAMPLE_RATE,
        "hop_length": HOP,
        "stereo_fold_down": "arithmetic_mean",
        "context_padding": "four_zero_feature_frames_per_side",
        "maximum_supported_fret": 19,
        "tuning_midi_low_to_high": TUNING_LOW_TO_HIGH,
        "reattack_method": "librosa spectral onsets, separated by at least two model frames",
        "state_decoder": "per-string Viterbi",
        "state_transition_penalty": TRANSITION_PENALTY,
        "listening_reviewed": False,
        "notes": notes,
        "limits": [
            "This model does not separate two simultaneous guitars.",
            "Fret states are frame estimates; note onsets are inferred separately.",
            "Muted attacks, bends, slides, trills and harmonics remain unverified.",
            "Class probabilities are not transcription accuracy.",
            "No hand-span or fingering simplification is applied to raw candidates.",
        ],
    }
    (output / "notes.json").write_text(json.dumps(record, indent=2) + "\n")
    np.savez_compressed(
        output / "frame-estimates.npz",
        log_probabilities=log_probabilities,
        features=features,
        attacks=attacks,
    )
    write_midi(notes, output / "candidates.mid")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start", required=True, type=float)
    parser.add_argument("--duration", required=True, type=float)
    args = parser.parse_args()
    record = transcribe(args.input, args.model, args.output, args.start, args.duration)
    print(
        json.dumps(
            {
                "notes": len(record["notes"]),
                "elapsed_seconds": record["elapsed_seconds"],
                "output": str(args.output),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
