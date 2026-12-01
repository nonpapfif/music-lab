"""Pitch-conditioned, level-invariant comparison and dry MiniFreak rendering."""

import json
import math
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pedalboard.io import AudioFile

LEGACY = Path(__file__).resolve().parents[2] / "dry-osc1-blind-20261120" / "src"
sys.path.insert(0, str(LEGACY))
from dry_host import BUFFER_SIZE, ENGINES, KNOB_KEYS, SAMPLE_RATE, DryHost, sha256, write_wav

PROB = (24, 24, 24, 24, 8)
METRIC_NAMES = (
    "long_harmonic", "short_harmonic", "long_bands", "short_bands", "envelope",
    "harmonic_focus",
)
METRIC_WEIGHTS = np.array([0.44, 0.15, 0.16, 0.12, 0.09, 0.04])
MIN_WINDOW_LENGTH = 0.055
MAX_METRIC_EVENTS = 14
WINDOW_PADDING = 0.10
SEPARATION_GAP = 0.12
FEATURE_RATE = SAMPLE_RATE // 2
HARMONICS = np.arange(1, 25)
TINY = 1e-20
MIN_NOTE_RMS = 2e-6
FILTER_STEP = np.arange(-12, 13)
FILTER = (0.41 * np.sinc(0.41 * FILTER_STEP) * np.hanning(len(FILTER_STEP)))
FILTER /= FILTER.sum()


def digests(audio):
    return hashlib.sha256(np.ascontiguousarray(audio).tobytes()).hexdigest()


def stamps(events):
    result = []
    for event in events:
        pitch = int(event["midi"])
        velocity = int(event.get("velocity", 90))
        start = float(event["onset_s"])
        end = float(event["offset_s"])
        if not (0 <= pitch <= 127 and 1 <= velocity <= 127 and 0 <= start < end):
            raise ValueError(f"Invalid MIDI event: {event}")
        result.extend(((bytes((0x90, pitch, velocity)), start), (bytes((0x80, pitch, 0)), end)))
    return sorted(result, key=lambda item: (item[1], item[0][0]))


@dataclass
class Passage:
    windows: list
    events: list
    duration: float
    notes: list

    @property
    def midi_events(self):
        return stamps(self.events)

    def record(self):
        return {
            "duration_s": self.duration,
            "windows": self.windows,
            "events": self.events,
            "scoring_events": self.notes,
        }


def read_manifest(path):
    data = json.loads(path.read_text())
    if data["time_origin"] != "clip_relative_seconds":
        raise ValueError(f"Wrong clock: {path}")
    return data


def passage_from_manifest(data):
    windows = sorted(data["windows"], key=lambda item: item["start_s"])
    if not windows or not data["events"]:
        raise ValueError("Passage requires at least one window and MIDI event")
    events, ids, packed = [], set(), []
    cursor = WINDOW_PADDING
    previous = 0.0
    for window in windows:
        start, end = map(float, (window["start_s"], window["end_s"]))
        if start < previous - 1e-6 or not (0 <= start < end <= 60):
            raise ValueError("Windows must be ordered, disjoint, and inside the clip")
        previous = end
        packed.append({
            "id": str(window["id"]),
            "clip_start_s": start,
            "clip_end_s": end,
            "packed_start_s": cursor,
        })
        for event_id, event in enumerate(data["events"]):
            onset, offset = map(float, (event["onset_s"], event["offset_s"]))
            if not (start - 1e-6 <= onset < offset <= end + 1e-6):
                continue
            if event_id in ids:
                raise ValueError("MIDI event occurs in more than one window")
            ids.add(event_id)
            events.append({
                **event,
                "onset_s": round(cursor + max(0.0, onset - start), 8),
                "offset_s": round(cursor + min(end - start, offset - start), 8),
                "clip_onset_s": onset,
                "clip_offset_s": offset,
                "window_id": str(window["id"]),
            })
        cursor += (end - start) + SEPARATION_GAP
    if len(ids) != len(data["events"]):
        raise ValueError("Manifest includes a MIDI event outside its split windows")
    viable = [e for e in events if e["offset_s"] - e["onset_s"] >= MIN_WINDOW_LENGTH]
    if not viable:
        raise ValueError("No scoring event is long enough for pitch-aware features")
    notes, used_pitches, used_windows = [], {}, {}
    while viable and len(notes) < MAX_METRIC_EVENTS:
        def weight(event):
            window = event["window_id"]
            pitch = event["midi"]
            confidence = 0.6 + 0.4 * float(event.get("confidence", 0.7))
            duration = min(0.32, event["offset_s"] - event["onset_s"])
            return confidence * math.sqrt(duration) / (
                (1 + 0.4 * used_pitches.get(pitch, 0)) * (1 + 0.4 * used_windows.get(window, 0))
            )

        note = max(viable, key=weight)
        viable.remove(note)
        notes.append(note)
        used_pitches[note["midi"]] = used_pitches.get(note["midi"], 0) + 1
        used_windows[note["window_id"]] = used_windows.get(note["window_id"], 0) + 1
    notes.sort(key=lambda item: item["onset_s"])
    duration = math.ceil((cursor + WINDOW_PADDING) * SAMPLE_RATE) / SAMPLE_RATE
    stamps(events)
    return Passage(packed, events, duration, notes)


def open_at_rate(path):
    original = AudioFile(str(path))
    if original.samplerate == SAMPLE_RATE:
        return original
    return original.resampled_to(SAMPLE_RATE)


def _stereo(audio, count):
    sample = np.asarray(audio, dtype=np.float32)
    if sample.ndim == 1:
        sample = sample[np.newaxis, :]
    if sample.shape[0] == 1:
        sample = np.repeat(sample, 2, axis=0)
    if sample.shape != (2, count):
        raise ValueError(f"Wrong audio layout: {sample.shape}, expected stereo x {count}")
    if not np.isfinite(sample).all():
        raise ValueError("Decoded non-finite samples")
    return sample


def read_exact_frames(reader, count):
    audio = reader.read(count)
    missing = count - audio.shape[-1]
    if missing == 1 and reader.tell() >= reader.frames - 1:
        audio = np.pad(audio, ((0, 0), (0, 1)))
    return _stereo(audio, count)


def read_packed(path, passage):
    packed = np.zeros((2, round(passage.duration * SAMPLE_RATE)), dtype=np.float32)
    with open_at_rate(path) as audio:
        for window in passage.windows:
            start = round(window["clip_start_s"] * SAMPLE_RATE)
            stop = round(window["clip_end_s"] * SAMPLE_RATE)
            out = round(window["packed_start_s"] * SAMPLE_RATE)
            audio.seek(start)
            packed[:, out:out + stop - start] = read_exact_frames(audio, stop - start)
    return packed


def read_full(path, duration):
    count = round(duration * SAMPLE_RATE)
    with AudioFile(str(path)) as native:
        if abs(native.frames - round(duration * native.samplerate)) > 1:
            raise ValueError("Native reference audio duration differs from the excerpt")
    with open_at_rate(path) as audio:
        return read_exact_frames(audio, count)


def render_audio(host, plugin, events, duration):
    audio = plugin(
        events, duration=duration, sample_rate=SAMPLE_RATE, buffer_size=BUFFER_SIZE,
        num_channels=2, reset=True,
    )
    return _stereo(audio, round(duration * SAMPLE_RATE))


def render(host, engine, knobs, events, duration):
    host._set_state(host.plugin, host.preset_bytes(engine, knobs))
    host._verify_controls(host.plugin, engine, knobs)
    return render_audio(host, host.plugin, events, duration)


def fresh(host, engine, knobs, exact_preset, events, duration):
    if host.preset_bytes(engine, knobs) != exact_preset:
        raise ValueError("Preset round-trip bytes differ")
    plugin = host._plugin()
    host._set_state(plugin, exact_preset)
    host._verify_controls(plugin, engine, knobs)
    readback = host.verify_state(plugin, engine, knobs)
    return render_audio(host, plugin, events, duration), readback


def level(audio):
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def _distribution(power):
    return power / np.maximum(np.sum(power, axis=-1, keepdims=True), TINY)


class Resolution:
    """Vectorized power spectra in three note-interior frames at one time scale."""

    def __init__(self, notes, length, nfft):
        self.nfft = nfft
        self.notes = len(notes)
        count = round(length * FEATURE_RATE)
        frame_rows, hann_rows = [], []
        f0s = []
        for note in notes:
            start = round(note["onset_s"] * FEATURE_RATE)
            stop = round(note["offset_s"] * FEATURE_RATE)
            width = min(count, stop - start)
            for fraction in (0.20, 0.50, 0.80):
                center = round(start + fraction * (stop - start))
                left = max(start, min(stop - width, center - width // 2))
                indices = np.arange(count) + left
                indices[width:] = left
                window = np.zeros(count)
                hann = np.hanning(width)
                window[:width] = hann / max(np.linalg.norm(hann), TINY)
                frame_rows.append(indices)
                hann_rows.append(window)
            f0s.append(440.0 * 2.0 ** ((note["midi"] - 69) / 12.0))
        self.indices = np.asarray(frame_rows)
        self.hann = np.asarray(hann_rows)
        f0 = np.asarray(f0s)[:, None]
        harmonic_hz = f0 * HARMONICS
        nyquist = nfft // 2 + 1
        hz_per_bin = FEATURE_RATE / nfft

        def bin_at(hz):
            return np.rint(hz / hz_per_bin).astype(int).clip(1, nyquist)

        band = np.minimum(0.31 * f0, np.maximum(1.4 / length, 0.021 * harmonic_hz))
        self.lo = bin_at(harmonic_hz - band)
        self.hi = np.maximum(self.lo, bin_at(harmonic_hz + band) + 1).clip(1, nyquist)
        self.outer_lo = bin_at(harmonic_hz - 0.44 * f0)
        self.outer_hi = (bin_at(harmonic_hz + 0.44 * f0) + 1).clip(1, nyquist)
        self.inband = harmonic_hz <= 8650.0
        self.band_edges = bin_at(np.geomspace(35, 8900, 25))
        self.short_resolution_reliability = (f0[:, 0] / 125.0).clip(0.40, 1.0)

    def __call__(self, audio):
        frames = audio[:, self.indices] * self.hann
        spectrum = np.fft.rfft(frames, n=self.nfft, axis=-1)
        power = np.mean(np.square(np.abs(spectrum)), axis=0)
        power = power.reshape(self.notes, 3, -1).mean(axis=1)
        cumsum = np.c_[np.zeros(len(power)), np.cumsum(power, axis=1, dtype=np.float64)]
        in_power = np.take_along_axis(cumsum, self.hi, axis=1) - np.take_along_axis(cumsum, self.lo, axis=1)
        outer = (
            np.take_along_axis(cumsum, self.outer_hi, axis=1) -
            np.take_along_axis(cumsum, self.outer_lo, axis=1)
        )
        outer_bins = np.maximum(1, (self.outer_hi - self.outer_lo) - (self.hi - self.lo))
        background = np.maximum(0, outer - in_power) * (self.hi - self.lo) / outer_bins
        harmonic = np.maximum(0.0, in_power - 0.65 * background) * self.inband
        bands = np.diff(cumsum[:, self.band_edges], axis=1).clip(0)
        harmonic_focus = (
            harmonic.sum(axis=1) / np.maximum(bands.sum(axis=1), TINY)
        ).clip(0.0, 1.0)
        return np.sqrt(_distribution(harmonic)), np.sqrt(_distribution(bands)), harmonic_focus


class Extractor:
    def __init__(self, passage):
        self.notes = passage.notes
        self.slow = Resolution(self.notes, 0.096, 4096)
        self.fast = Resolution(self.notes, 0.032, 2048)
        self.bounds = []
        for note in self.notes:
            edges = np.rint(
                np.linspace(note["onset_s"], note["offset_s"], 9) * FEATURE_RATE
            ).astype(int)
            self.bounds.append(edges)
        self.bounds = np.asarray(self.bounds)

    def __call__(self, audio):
        samples = np.asarray(
            [np.convolve(channel, FILTER, mode="same")[::2] for channel in audio]
        )
        long_h, long_b, focus = self.slow(samples)
        short_h, short_b, _ = self.fast(samples)
        summed = np.r_[0.0, np.cumsum(np.square(samples).mean(axis=0))]
        segment_power = np.diff(summed[self.bounds], axis=1) / np.diff(self.bounds, axis=1)
        envelope = np.sqrt(_distribution(np.maximum(0.0, segment_power)))
        rms = np.sqrt(np.maximum(0.0, np.mean(segment_power, axis=1)))
        values = np.c_[long_h, short_h, long_b, short_b, envelope, focus, rms]
        if not np.isfinite(values).all():
            raise ValueError("Non-finite spectral features")
        return values.astype(np.float32)


class Objective:
    """Fit-only target weights, bounded per-note distances, no absolute gain fitting."""

    def __init__(self, extractor, target_features):
        self.target = target_features
        self.extractor = extractor
        notes = extractor.notes
        focus, rms = self.target[:, -2:].T
        confidence = np.asarray([float(note.get("confidence", 0.75)) for note in notes])
        if not np.any(rms > MIN_NOTE_RMS):
            raise ValueError("Target scoring notes are all effectively silent")
        confidence = confidence.clip(0.10, 1.0)
        window = np.asarray([note["window_id"] for note in notes])
        counts = {value: int(np.count_nonzero(window == value)) for value in window}
        balance = np.asarray([counts[value] ** -0.50 for value in window])
        reliability = np.sqrt(np.minimum(1, rms / max(float(np.median(rms)), MIN_NOTE_RMS)))
        self.note_weights = confidence * (0.14 + 0.86 * focus) * reliability * balance
        self.note_weights /= self.note_weights.sum()
        weights = np.broadcast_to(METRIC_WEIGHTS, (len(notes), len(METRIC_WEIGHTS))).copy()
        weights[:, 1] *= extractor.fast.short_resolution_reliability
        weights[:, 2:4] *= (0.46 + 0.54 * focus[:, None])
        weights /= weights.sum(axis=1, keepdims=True)
        self.weights = weights
        self.edges = np.cumsum(PROB)[:-1]

    def distance(self, values):
        values = np.asarray(values)
        mismatch = values[..., :-2] - self.target[:, :-2]
        groups = [
            np.sqrt(np.square(part).sum(axis=-1) / 2.0).clip(0.0, 1.0)
            for part in np.split(mismatch, self.edges, axis=-1)
        ]
        groups.append(np.abs(values[..., -2] - self.target[:, -2]))
        distances = np.stack(groups, axis=-1)
        total = np.sum(self.weights * distances, axis=-1)
        silence = values[..., -1] < MIN_NOTE_RMS
        total = np.where(silence, 1.0, total)
        robust = 1.50 * np.log1p(total / 0.50) / (1.50 * np.log(3.0))
        return np.sum(robust * self.note_weights, axis=-1), distances, total

    def describe(self, values):
        score, groups, per_note = self.distance(values)
        return {
            "score_lower_is_closer": float(score),
            "weighted_component_distances": {
                label: float(np.dot(self.note_weights, component))
                for label, component in zip(METRIC_NAMES, groups.T, strict=True)
            },
            "notes": [{
                "midi": int(note["midi"]),
                "clip_onset_s": note["clip_onset_s"],
                "clip_offset_s": note["clip_offset_s"],
                "window_id": note["window_id"],
                "target_harmonic_focus": float(self.target[index, -2]),
                "candidate_harmonic_focus": float(values[index, -2]),
                "target_rms": float(self.target[index, -1]),
                "candidate_rms": float(values[index, -1]),
                "weight": float(self.note_weights[index]),
                "distance": float(per_note[index]),
            } for index, note in enumerate(self.extractor.notes)],
        }
