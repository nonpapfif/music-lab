"""Compare DSP and Basic Pitch on rendered MIDI with exact note identities."""

from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from common import REARRANGE_ASSETS, Json, file_hash, match_times, use_project

PROJECT = use_project("audio-transcription")

from acoustic.features import RATE
from acoustic.note_model import SHA256, BasicPitch, NoteSpan
from acoustic.source_midi import SourceMidiWriter
from acoustic.transcription import GridTranscriber

CHECKPOINT = REARRANGE_ASSETS / "models/basic-pitch/nmp.onnx"
SOURCE_FILES = (
    "acoustic/clock_features.py",
    "acoustic/difficulty.py",
    "acoustic/features.py",
    "acoustic/file_identity.py",
    "acoustic/harmonics.py",
    "acoustic/instrument_labels.py",
    "acoustic/instruments.py",
    "acoustic/media.py",
    "acoustic/midi_events.py",
    "acoustic/note_grid.py",
    "acoustic/note_model.py",
    "acoustic/pcm.py",
    "acoustic/percussion.py",
    "acoustic/source_midi.py",
    "acoustic/transcription.py",
)
PATCHES = {
    "bright": (0.010, 3.8, (1.0, 0.34, 0.13, 0.08)),
    "mellow": (0.019, 3.2, (1.0, 0.22, 0.08, 0.06)),
    "picked": (0.009, 2.9, (1.0, 0.75, 0.36, 0.22, 0.10)),
    "finger": (0.028, 1.9, (1.0, 0.37, 0.52, 0.12, 0.06)),
    "soft": (0.040, 1.1, (1.0, 0.15, 0.23, 0.05)),
    "pulse": (0.025, 0.9, (1.0, 0.52, 0.31, 0.15, 0.11)),
}
ONSET_TOLERANCE = 0.085
RELEASE_TOLERANCE = 0.125
TIMEBASE = 480


def write_performance(case: Json, path: Path) -> None:
    rng = np.random.default_rng(case["seed"])
    midi = mido.MidiFile(ticks_per_beat=TIMEBASE)
    track = midi.add_track()
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(case["bpm"])))
    events = []
    for bar in range(3):
        phrase = [0, int(rng.integers(2, 6)), 7, int(rng.integers(2, 6)), 5]
        for j, (offset, duration) in enumerate(
            ((0.0, 0.72), (1.0, 0.31), (1.5, 0.35), (2.25, 0.41), (3.0, 0.56))
        ):
            pitches = [case["low"] + phrase[j]]
            if case["family"] == "piano" and j in (0, 3):
                pitches.extend([pitches[0] + 4, pitches[0] + 7])
            for pitch in pitches:
                start = round((bar * 4 + offset) * TIMEBASE) + int(rng.integers(0, 20))
                end = start + round(duration * TIMEBASE)
                velocity = int(rng.integers(72, 111))
                events.extend(((start, pitch, velocity), (end, pitch, 0)))
    last = 0
    for tick, pitch, velocity in sorted(events):
        track.append(
            mido.Message("note_on", time=tick - last, note=pitch, velocity=velocity)
        )
        last = tick
    midi.save(path)


def render_performance(case: Json, midi_path: Path, wav_path: Path) -> list[NoteSpan]:
    beat = 60 / case["bpm"]
    duration = round(12 * beat * RATE) / RATE
    audio = np.zeros(round(duration * RATE))
    attack, decay, harmonics = PATCHES[case["patch"]]
    notes = []
    starts: dict[int, tuple[float, int]] = {}
    now = 0.0
    for message in mido.MidiFile(midi_path):
        now += message.time
        if message.type != "note_on":
            continue
        if message.velocity:
            starts[message.note] = (now, message.velocity)
            continue
        start, velocity = starts.pop(message.note)
        notes.append(NoteSpan(message.note, start, now, 1.0))
        t = np.arange(round((now - start) * RATE)) / RATE
        envelope = np.minimum(t / attack, 1) * np.exp(-decay * t)
        envelope *= np.minimum((now - start - t) / 0.025, 1)
        hz = 440 * 2 ** ((message.note - 69) / 12)
        tone = sum(
            weight * np.sin(2 * np.pi * hz * order * t)
            for order, weight in enumerate(harmonics, 1)
        )
        index = round(start * RATE)
        audio[index : index + len(t)] += 0.16 * velocity / 100 * envelope * tone
    sf.write(wav_path, audio, RATE, subtype="PCM_24")
    return sorted(notes, key=lambda n: (n.start, n.pitch))


def dsp(case: Json, audio: np.ndarray, steps: int) -> list[NoteSpan]:
    duration = len(audio) / RATE
    beat = 60 / case["bpm"]
    timeline = [
        {
            "bar": i + 1,
            "start": i * 4 * beat,
            "end": min((i + 1) * 4 * beat, duration),
            "beats": [(i * 4 + step) * beat for step in range(4)],
            "cell_starts": [(i * 4 + step / steps) * beat for step in range(steps * 4)],
        }
        for i in range(3)
    ]
    result = GridTranscriber().transcribe(
        case["family"], "aligned_stem", audio, timeline, 4, steps
    )
    return SourceMidiWriter().quantized_spans(result["events"])


def score(truth: list[NoteSpan], estimates: list[NoteSpan]) -> Json:
    onset_errors = []
    release_errors = []
    for pitch in {note.pitch for note in truth} & {note.pitch for note in estimates}:
        left = [note for note in truth if note.pitch == pitch]
        right = [note for note in estimates if note.pitch == pitch]
        for i, j in match_times(
            [n.start for n in left], [n.start for n in right], ONSET_TOLERANCE
        ):
            onset_errors.append(float(abs(left[i].start - right[j].start)))
            release_errors.append(float(abs(left[i].end - right[j].end)))
    matches = len(onset_errors)
    complete = sum(error <= RELEASE_TOLERANCE for error in release_errors)
    denominator = len(truth) + len(estimates)
    note_f1 = 2 * matches / denominator
    release_f1 = 2 * complete / denominator
    return {
        "score": 0.7 * note_f1 + 0.3 * release_f1,
        "metrics": {"onset_f1": note_f1, "release_f1": release_f1},
        "precision": matches / max(1, len(estimates)),
        "recall": matches / len(truth),
        "matches": matches,
        "matched_onset_mae_ms": float(np.mean(onset_errors)) * 1000
        if onset_errors
        else None,
        "matched_release_mae_ms": float(np.mean(release_errors)) * 1000
        if release_errors
        else None,
        "predicted_events": [
            {"pitch": int(n.pitch), "onset": float(n.start), "release": float(n.end)}
            for n in estimates
        ],
    }


DEFAULT_BASELINE = {"method": "dsp", "steps_per_beat": 2}


def predict(case: Json, audio: np.ndarray, settings: Json) -> list[NoteSpan]:
    if settings == {"method": "basic-pitch"}:
        return BasicPitch(CHECKPOINT).predict(audio)
    if (
        set(settings) == {"method", "steps_per_beat"}
        and settings["method"] == "dsp"
        and settings["steps_per_beat"] in (1, 2, 4)
    ):
        return dsp(case, audio, settings["steps_per_beat"])
    raise ValueError("Unsupported transcription preset")


def run(case: Json, baseline: Json, candidate: Json, folder: Path) -> Json:
    midi_path, wav_path = folder / "reference.mid", folder / "render.wav"
    write_performance(case, midi_path)
    truth = render_performance(case, midi_path, wav_path)
    audio, rate = sf.read(wav_path)
    if rate != RATE:
        raise ValueError("Unexpected render sample clock")
    original = predict(case, audio, baseline)
    repeated = predict(case, audio, baseline)
    improved = predict(case, audio, candidate)
    wrong = score(
        truth, [NoteSpan(n.pitch + 24, n.start, n.end, n.score) for n in truth]
    )
    if wrong["score"]:
        raise ValueError(
            "Transcription evaluator accepted an intentionally wrong register"
        )
    return {
        "case": case,
        "input_sha256": file_hash(wav_path),
        "labels": {
            "midi_sha256": file_hash(midi_path),
            "events": [
                {
                    "pitch": int(n.pitch),
                    "onset": float(n.start),
                    "release": float(n.end),
                }
                for n in truth
            ],
        },
        "checkpoint_sha256": SHA256
        if any(preset["method"] == "basic-pitch" for preset in (baseline, candidate))
        else None,
        "baseline": score(truth, original),
        "baseline_repeat": score(truth, repeated),
        "candidate": score(truth, improved),
        "negative_control_score": wrong["score"],
    }
