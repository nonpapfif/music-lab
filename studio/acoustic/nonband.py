"""Conservative note evidence checks for the residual accompaniment track."""

from collections.abc import Sequence

import numpy as np

from .features import RATE, Audio
from .note_model import NoteSpan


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


def residual_notes(notes: list[NoteSpan], x: Audio, core_audio: Sequence[Audio]) -> list[NoteSpan]:
    """Suppress candidates dominated by aligned guitar or keyboard energy.

    The 1:8 amplitude ratio is intentionally conservative: coincident pitches
    may be real independent lines. No core stem or note list is modified.
    """
    if not core_audio:
        return notes
    return [
        note
        for note in notes
        if pitch_support(x, note)
        >= 0.125 * max(1e-9, *(pitch_support(core, note) for core in core_audio))
    ]
