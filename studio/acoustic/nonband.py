"""Conservative note evidence checks for the residual accompaniment track."""

from collections.abc import Sequence

import numpy as np

from .features import RATE, Audio
from .note_model import NoteSpan

NONBAND_CORE_RATIOS = {"other": 0.125, "strings": 0.125, "brass": 0.125, "woodwind": 0.5}


def pitch_support(x: Audio, note: NoteSpan) -> float:
    """Measure pitch-specific amplitude in a short window in the note's body."""
    a = max(0, round(note.start * RATE))
    b = min(len(x), round(note.end * RATE))
    if b <= a:
        return 0.0
    width = min(b - a, round(0.16 * RATE))
    start = (a + b - width) // 2
    frame = x[start : start + width]
    nfft = max(4096, 2 ** int(np.ceil(np.log2(width))))
    spectrum = abs(np.fft.rfft(frame * np.hanning(len(frame)), nfft)) / width
    hz = 440 * 2 ** ((note.pitch - 69) / 12)
    amps = []
    for harmonic in range(1, 5):
        center = round(hz * harmonic * nfft / RATE)
        if center + 1 < len(spectrum):
            amps.append(float(np.max(spectrum[max(0, center - 1) : center + 2])) / harmonic)
    return float(np.linalg.norm(amps))


def residual_notes(
    notes: list[NoteSpan], x: Audio, core_audio: Sequence[Audio], *, minimum_ratio: float = 0.125
) -> list[NoteSpan]:
    """Suppress candidates dominated by aligned guitar or keyboard energy.

    Family-specific amplitude ratios are conservative: coincident pitches
    may be real independent lines. No core stem or note list is modified.
    """
    if not core_audio:
        return notes
    return [
        note
        for note in notes
        if pitch_support(x, note)
        >= minimum_ratio * max(1e-9, *(pitch_support(core, note) for core in core_audio))
    ]


def same_attack(a: NoteSpan, b: NoteSpan) -> bool:
    """Check an overlapping note of the same pitch, not a later repetition."""
    if a.pitch != b.pitch or abs(a.start - b.start) > 0.10:
        return False
    overlap = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    return overlap >= 0.5 * min(a.end - a.start, b.end - b.start)


def attribute_notes(
    groups: dict[str, tuple[str, list[NoteSpan], Audio]], *, residual_ratio: float
) -> dict[str, list[NoteSpan]]:
    """Prefer pitch/time-aligned evidence from dedicated non-band family outputs.

    A named source must carry enough of the note before suppressing the residual
    candidate. Two named families are both retained unless their competing
    candidate is at least twice as strong. Distinct notes and same-family
    source identities are not combined.
    """
    named = {key: value for key, value in groups.items() if value[0] != "other"}
    selected = {
        key: [
            note
            for note in notes
            if not any(
                same_attack(note, competing)
                and pitch_support(x, note) < 0.5 * pitch_support(other_x, competing)
                for other_family, other_notes, other_x in named.values()
                if other_family != family
                for competing in other_notes
            )
        ]
        for key, (family, notes, x) in named.items()
    }
    for key, (family, notes, x) in groups.items():
        if family != "other":
            continue
        selected[key] = [
            note
            for note in notes
            if not any(
                same_attack(note, competing)
                and pitch_support(named[name][2], competing)
                >= residual_ratio * pitch_support(x, note)
                for name, family_notes in selected.items()
                if name in named
                for competing in family_notes
            )
        ]
    return selected
