"""Estimate time-aligned chord candidates from harmonic and low-register audio."""

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .chord_model import WEIGHTS
from .features import RATE, Audio
from .key_estimation import key_frames
from .transcription_instruments import source_family

NAMES = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
QUALITIES = (
    ("", (0, 4, 7)),
    ("m", (0, 3, 7)),
    ("7", (0, 4, 7, 10)),
    ("m7", (0, 3, 7, 10)),
    ("maj7", (0, 4, 7, 11)),
    ("dim", (0, 3, 6)),
    ("sus4", (0, 5, 7)),
    ("sus2", (0, 2, 7)),
    ("aug", (0, 4, 8)),
)
SYMBOLS = tuple(root + q for q, _ in QUALITIES for root in NAMES)
TEMPLATES = np.array(
    [
        [float((p - root) % 12 in pcs) for p in range(12)]
        for _, pcs in QUALITIES
        for root in range(12)
    ]
)
FRAME = 8192
HOP = 1024
Record = dict[str, Any]


@dataclass(frozen=True)
class ChordSettings:
    bass_weight: float = 0.16
    key_weight: float = 0.06
    seventh_bias: float = 0.0
    switch_cost: float = 0.06
    min_strength: float = 0.18
    min_support: float = 0.06


@dataclass(frozen=True)
class ChordFrames:
    times: Audio
    chroma: Audio
    bass: Audio
    strength: Audio


def normalize(rows: Audio) -> Audio:
    return rows / np.maximum(rows.sum(axis=1, keepdims=True), 1e-12)


def spectral_frames(audio: Audio) -> ChordFrames:
    """Use interpolated, tuning-corrected spectral peaks with harmonic suppression."""
    if not len(audio):
        return ChordFrames(np.zeros(0), np.zeros((0, 12)), np.zeros((0, 12)), np.zeros(0))
    padded = np.pad(audio, (FRAME // 2, FRAME // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, FRAME)[::HOP]
    observations = []
    tuning = 0j
    strength = np.zeros(len(frames))
    window = np.hanning(FRAME)
    low, high = round(32 * FRAME / RATE), round(4200 * FRAME / RATE)
    for start in range(0, len(frames), 128):
        spectrum = np.abs(np.fft.rfft(frames[start : start + 128] * window))
        middle = spectrum[:, low:high]
        max_amp = middle.max(axis=1)
        total = (spectrum[:, :high] ** 2).sum(axis=1)
        f, k = np.where(
            (middle > spectrum[:, low - 1 : high - 1])
            & (middle >= spectrum[:, low + 1 : high + 1])
            & (middle > 0.022 * max_amp[:, None])
        )
        k += low
        amp = spectrum[f, k]
        left, center, right = [np.log(np.maximum(spectrum[f, k + j], 1e-12)) for j in (-1, 0, 1)]
        delta = np.clip(
            0.5 * (left - right) / np.minimum(left - 2 * center + right, -1e-12), -0.5, 0.5
        )
        pitch = 69 + 12 * np.log2((k + delta) * RATE / FRAME / 440)
        peak_power = spectrum[f, k - 1] ** 2 + spectrum[f, k] ** 2 + spectrum[f, k + 1] ** 2
        relative = amp / np.maximum(max_amp[f], 1e-12)
        tonal = peak_power >= 0.002 * total[f]
        valid = tonal & (pitch >= 23) & (pitch < 112)
        tuning += complex(
            np.sum(
                relative[valid]
                * (pitch[valid] >= 45)
                * (pitch[valid] < 91)
                * np.exp(2j * np.pi * pitch[valid])
            )
        )
        observations.append((f[valid] + start, pitch[valid], relative[valid]))
        concentrated = np.bincount(f[valid], weights=peak_power[valid], minlength=len(spectrum))
        strength[start : start + len(spectrum)] = np.clip(
            concentrated / np.maximum(total, 1e-12), 0, 1
        ) * (max_amp > 0.08)
    offset = np.angle(tuning) / (2 * np.pi) if abs(tuning) else 0.0
    notes = np.zeros((len(frames), 128))
    for f, pitch, relative in observations:
        tuned = pitch - offset
        nearest = np.rint(tuned)
        np.maximum.at(
            notes, (f, nearest.astype(int)), relative * np.cos(np.pi * (tuned - nearest)) ** 2
        )
    # Harmonics at a fifth/third above an octave can masquerade as chord tones.
    clean = notes.copy()
    for distance, weight in ((12, 0.35), (19, 0.55), (24, 0.25), (28, 0.35), (31, 0.22)):
        clean[:, distance:] -= weight * notes[:, :-distance]
    clean = np.maximum(clean, 0)
    chroma = np.zeros((len(frames), 12))
    bass = np.zeros_like(chroma)
    # The lowest reliable peak, not the loudest upper harmonic, supplies bass context.
    low_candidates = notes[:, 23:67] >= 0.12
    lowest = 23 + low_candidates.argmax(axis=1)
    lowest[~low_candidates.any(axis=1)] = 128
    for pitch in range(23, 100):
        chroma[:, pitch % 12] += np.sqrt(clean[:, pitch]) * (1 if pitch < 85 else 0.5)
        bass[:, pitch % 12] += (
            np.sqrt(notes[:, pitch])
            * np.exp(-np.maximum(pitch - lowest, 0) / 4)
            * (pitch >= lowest)
            * (pitch < 67)
        )
    chroma = normalize(ndimage.median_filter(chroma, size=(3, 1), mode="nearest"))
    bass = normalize(ndimage.median_filter(bass, size=(3, 1), mode="nearest"))
    return ChordFrames(np.arange(len(frames)) * HOP / RATE, chroma, bass, strength)


def legacy_chroma(audio: Audio) -> ChordFrames:
    """Use the existing key ranker's chroma as an ablation."""
    frames = key_frames(audio)
    return ChordFrames(frames.times, frames.chroma, frames.bass, frames.tonalness)


def aggregate(frames: ChordFrames, boundaries: Audio) -> tuple[Audio, Audio, Audio]:
    """Pool centered frames within score cells on the unchanged prepared clock."""
    chroma, bass, strength = [], [], []
    for start, end in itertools.pairwise(boundaries):
        selected = (frames.times >= start) & (frames.times < end)
        if not selected.any() and len(frames.times):
            selected[np.argmin(abs(frames.times - (start + end) / 2))] = True
        chroma.append(frames.chroma[selected].mean(axis=0) if selected.any() else np.zeros(12))
        bass.append(frames.bass[selected].mean(axis=0) if selected.any() else np.zeros(12))
        strength.append(float(frames.strength[selected].mean()) if selected.any() else 0.0)
    return normalize(np.array(chroma)), normalize(np.array(bass)), np.array(strength)


def note_features(tracks: list[Record], boundaries: Audio) -> tuple[Audio, Audio]:
    """Aggregate time/confidence weighted pitches and low-register evidence.

    Continued grid notes occupy their cells but must not be counted twice.
    An identified bass stem takes precedence even when it rests.
    """
    cells = max(0, len(boundaries) - 1)
    pitches = np.zeros((cells, 128))
    bass_pitches = np.zeros_like(pitches)
    has_bass = False
    for track in tracks:
        family = source_family(track.get("name"))
        if family not in {
            "bass",
            "keys",
            "piano",
            "synth",
            "guitar",
            "other",
            "mix",
            "strings",
            "woodwind",
            "brass",
        }:
            continue
        has_bass |= family == "bass"
        spans = track.get("model_notes") or [
            {
                "pitch": pitch,
                "start": event["start"],
                "end": event["end"],
                "score": event.get("confidence", 1.0),
            }
            for event in track.get("events", [])
            for pitch in set(event["pitches"]) | set(event.get("continued", []))
        ]
        for note in spans:
            pitch = int(note["pitch"])
            if not 0 <= pitch < 128:
                continue
            overlap = np.maximum(
                0,
                np.minimum(boundaries[1:], note["end"])
                - np.maximum(boundaries[:-1], note["start"]),
            )
            weight = overlap * max(0.0, float(note.get("score", 1.0)))
            pitches[:, pitch] += weight
            if family == "bass":
                bass_pitches[:, pitch] += weight
    low = bass_pitches if has_bass else pitches
    present = low > 0
    lowest = np.where(present.any(axis=1), present.argmax(axis=1), 128)
    distance = np.arange(128)[None, :] - lowest[:, None]
    low = low * np.exp(-np.maximum(distance, 0) / 4)
    chroma = np.column_stack([pitches[:, p::12].sum(axis=1) for p in range(12)])
    bass = np.column_stack([low[:, p::12].sum(axis=1) for p in range(12)])
    return normalize(chroma), normalize(bass)


def key_prior(key: str | None) -> Audio:
    if not key:
        return np.zeros(len(SYMBOLS))
    name, _, mode = key.partition(" ")
    pitch = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11))).get(name[:1])
    if pitch is None or mode not in ("major", "minor"):
        return np.zeros(len(SYMBOLS))
    pitch = (pitch + name.count("#") - name.count("b")) % 12
    scale = (0, 2, 4, 5, 7, 9, 11) if mode == "major" else (0, 2, 3, 5, 7, 8, 10)
    allowed = np.zeros(12)
    allowed[[(pitch + pc) % 12 for pc in scale]] = 1
    return -(TEMPLATES @ (1 - allowed)) / TEMPLATES.sum(axis=1)


def template_scores(
    chroma: Audio,
    bass: Audio,
    key: str | None,
    *,
    bass_weight: float,
    key_weight: float,
    seventh_bias: float,
) -> Audio:
    fit = chroma @ (TEMPLATES / np.sqrt(TEMPLATES.sum(axis=1, keepdims=True))).T
    root = np.tile(bass, (1, len(QUALITIES)))
    return (
        fit
        + bass_weight * root
        + key_weight * key_prior(key)
        - seventh_bias * (TEMPLATES.sum(axis=1) == 4)
    )


def rotated_features(chroma: Audio, bass: Audio) -> Audio:
    """Tie candidate parameters across all twelve transpositions."""
    return np.stack(
        [
            np.column_stack(
                [np.roll(chroma, -root, axis=1), np.roll(bass, -root, axis=1), np.ones(len(chroma))]
            )
            for root in range(12)
        ],
        axis=1,
    )


def model_logits(features: Audio, weights: Audio) -> Audio:
    return np.einsum("nrf,qf->nqr", features, weights).reshape(len(features), -1)


def viterbi(scores: Audio, switch_cost: float | Audio) -> NDArray[np.int64]:
    """Decode a constant-state prior; the transition cost is shared by all chord pairs."""
    if not len(scores):
        return np.zeros(0, dtype=np.int64)
    current = scores[0].copy()
    back = np.zeros(scores.shape, dtype=np.int64)
    indices = np.arange(scores.shape[1])
    for i in range(1, len(scores)):
        best = int(current.argmax())
        switch = current[best] - (
            switch_cost[i] if isinstance(switch_cost, np.ndarray) else switch_cost
        )
        use_switch = current < switch
        back[i] = np.where(use_switch, best, indices)
        current = scores[i] + np.maximum(current, switch)
    path = np.zeros(len(scores), dtype=np.int64)
    path[-1] = current.argmax()
    for i in range(len(scores) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def decode_chords(
    chroma: Audio,
    bass: Audio,
    strength: Audio,
    key: str | None,
    settings: ChordSettings,
    learned_scores: Audio | None = None,
) -> NDArray[np.int64]:
    scores = template_scores(
        chroma,
        bass,
        key,
        bass_weight=settings.bass_weight,
        key_weight=settings.key_weight,
        seventh_bias=settings.seventh_bias,
    )
    if learned_scores is not None:
        scores += learned_scores
    # Require actual polyphonic pitch evidence: neither a single resonating note
    # nor noisy, silent frames suffice to establish a chord.
    supported = (
        (strength >= settings.min_strength)
        & ((chroma >= settings.min_support).sum(axis=1) >= 3)
        & (chroma.max(axis=1) <= 0.70)
    )
    scores[~supported] = -2.0
    no_chord = np.where(supported, -2.0, 0.0)
    return viterbi(np.column_stack((scores, no_chord)), settings.switch_cost)


def chord_boundaries(source: Record) -> Audio:
    return np.asarray(
        [
            *(time for bar in source["timeline"] for time in bar["cell_starts"]),
            source["timeline"][-1]["end"],
        ]
    )


def apply_chord_path(
    source: Record, path: NDArray[np.int64], chroma: Audio, *, preserve_existing: bool = False
) -> None:
    """Replace supported bars without discarding an unreplaced cross-bar pickup."""
    old = source.get("ensemble_chord_candidates", [])
    candidates: list[Record] = []
    covered = set()
    preserved = (
        {bar for chord in old for bar in range(chord["bar"], chord["through_bar"] + 1)}
        if preserve_existing
        else set()
    )
    offsets: dict[int, int] = {}
    ends: dict[int, int] = {}
    positions: list[tuple[int, int]] = []
    offset = 0
    for bar in source["timeline"]:
        number = bar["bar"]
        count = len(bar["cell_starts"])
        offsets[number] = offset
        ends[number] = offset + count
        positions.extend((number, step) for step in range(count))
        if number in preserved:
            offset += count
            continue
        prior = -1
        for step, state in enumerate(path[offset : offset + count]):
            if state == prior:
                continue
            prior = int(state)
            if state >= len(SYMBOLS):
                continue
            root = int(state) % 12
            intervals = QUALITIES[int(state) // 12][1]
            symbol = SYMBOLS[int(state)]
            # Preserve an existing supported inversion at the same onset.
            inversion = next(
                (
                    c["symbol"]
                    for c in old
                    if c["bar"] == number
                    and c["step"] == step
                    and c["symbol"].split("/")[0] == symbol
                    and "/" in c["symbol"]
                ),
                None,
            )
            candidates.append(
                {
                    "bar": number,
                    "step": step,
                    "symbol": inversion or symbol,
                    "through_bar": number,
                    "root": root,
                    "third": intervals[1],
                    "chroma_coverage": round(
                        float(chroma[offset + step, TEMPLATES[state] > 0].sum()), 3
                    ),
                    "basis": "tuning-corrected spectral chroma and bass with temporal smoothing",
                }
            )
            covered.add(number)
        offset += count
    remaining = []
    suppressed: set[tuple[int, int]] = set()
    old_starts = sorted({offsets[c["bar"]] + c["step"] for c in old})
    for chord in old:
        bar, step, end = chord["bar"], chord["step"], chord["through_bar"]
        if not covered.intersection(range(bar, end + 1)):
            remaining.append(chord)
            continue
        if end <= bar:
            continue
        # Preserve a supported bass pickup wherever spectral evidence does not
        # replace it. Respect the next legacy onset, if any, inside its span.
        start = offsets[bar] + step
        stop = min(ends[end], next((p for p in old_starts if p > start), ends[end]))
        symbol = chord["symbol"].split("/")[0]
        active = False
        for i in range(start, stop):
            state = int(path[i])
            compatible = state >= len(SYMBOLS) or SYMBOLS[state] == symbol
            if compatible:
                position = positions[i]
                # Matching spectral evidence must not duplicate the inversion.
                suppressed.add(position)
                if not active:
                    remaining.append({**chord, "bar": position[0], "step": position[1]})
            active = compatible
    candidates = [c for c in candidates if (c["bar"], c["step"]) not in suppressed]
    source["ensemble_chord_candidates"] = sorted(
        candidates + remaining, key=lambda chord: (chord["bar"], chord["step"])
    )


class HarmonyAudio:
    """Accumulate only bass and harmonic stem audio without changing any input samples."""

    def __init__(self, mix: Audio):
        self.mix = mix
        self.harmonic = np.zeros_like(mix)
        self.bass = np.zeros_like(mix)
        self.has_harmonic = False
        self.has_bass = False
        self.pitched_stems = 0

    def add(self, family: str | None, audio: Audio) -> None:
        if family not in {"bass", "keys", "piano", "synth", "guitar", "other"}:
            return
        self.pitched_stems += 1
        count = min(len(audio), len(self.mix))
        self.harmonic[:count] += audio[:count]
        if family == "bass":
            self.bass[:count] += audio[:count]
            self.has_bass = True
        else:
            self.has_harmonic = True

    def features(self, boundaries: Audio, *, legacy: bool = False) -> tuple[Audio, Audio, Audio]:
        extractor = legacy_chroma if legacy else spectral_frames
        harmonic = self.harmonic if self.has_harmonic else self.mix
        chroma, low, strength = aggregate(extractor(harmonic), boundaries)
        # Apply the same sustained-pitch veto used by the global key estimator.
        # Unlike a key label, this gate does not require a major/minor interpretation.
        pitch_evidence = key_frames(harmonic)
        minimum = max(0.30, 0.015 * pitch_evidence.duration)
        if np.count_nonzero(pitch_evidence.pitched_seconds >= minimum) < 3:
            strength[:] = 0
        if self.has_bass:
            _, stem_low, _ = aggregate(extractor(self.bass), boundaries)
            low = np.where(stem_low.sum(axis=1, keepdims=True) > 0, stem_low, low)
        return chroma, low, strength


def apply_spectral_harmony(source: Record, audio: HarmonyAudio) -> None:
    """Add the frozen spectral chord map without changing the note or key candidates."""
    if not source["timeline"]:
        return
    # For explicitly separated pitched sources, an isolated bass chroma is more
    # useful than the lowest note of a single guitar. Use the independently
    # selected ensemble parameters, keeping the mix/single-stem route unchanged.
    multi_stem = audio.pitched_stems >= 2
    # Multi-stem validation used DSP note evidence. The corresponding auto
    # comparison did not establish a positive paired improvement.
    if multi_stem and source.get("requested_backend") != "dsp":
        return
    settings = (
        ChordSettings(bass_weight=0.08, key_weight=0.12, seventh_bias=0.0, switch_cost=0.08)
        if multi_stem
        else ChordSettings(bass_weight=0.0, key_weight=0.12, seventh_bias=-0.02, switch_cost=0.16)
    )
    chroma, bass, strength = audio.features(chord_boundaries(source))
    learned = (0.02 if multi_stem else 0.01) * model_logits(
        rotated_features(chroma, bass), np.asarray(WEIGHTS)
    )
    path = decode_chords(chroma, bass, strength, source.get("key_candidate"), settings, learned)
    apply_chord_path(source, path, chroma)
