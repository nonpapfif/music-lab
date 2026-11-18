"""Check whether an estimated bass stem has evidence independent of the accompaniment."""

from typing import Any

import numpy as np

from .features import RATE, Audio, _db


def ambiguous_bass_bars(
    bass: Audio, other: Audio, drums: Audio, timeline: list[dict[str, Any]]
) -> dict[int, dict[str, float]]:
    width = 2048
    taper = np.hanning(width)
    hz = np.fft.rfftfreq(width, 1 / RATE)
    low = (hz >= 35) & (hz < 250)
    upper = (hz >= 300) & (hz < 1600)
    evidence = {}
    for bar in timeline:
        window = slice(round(bar["start"] * RATE), round(bar["end"] * RATE))
        clip, accompaniment = bass[window], other[window]
        if min(len(clip), len(accompaniment)) < width:
            continue
        bass_db, other_db, drum_db = _db(clip), _db(accompaniment), _db(drums[window])
        if bass_db < -52 or other_db < bass_db - 3 or drum_db > other_db - 28:
            continue
        length = min(len(clip), len(accompaniment))
        spectra = [
            np.fft.rfft(np.lib.stride_tricks.sliding_window_view(y[:length], width)[::512] * taper)
            for y in (clip, accompaniment)
        ]
        power = abs(spectra[0]) ** 2
        upper_db = 10 * np.log10(
            max(1e-12, float(np.mean(power[:, upper])) / max(1e-12, float(np.mean(power[:, low]))))
        )
        if upper_db > -35:
            continue
        a, b = spectra[0][:, low], spectra[1][:, low]
        similarity = abs(np.sum(a * np.conj(b), axis=1)) / np.maximum(
            1e-12, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        )
        coherence = float(np.median(similarity))
        if coherence >= 0.20:
            evidence[bar["bar"]] = {
                "upper_to_low_db": round(float(upper_db), 2),
                "low_band_phase_similarity": round(coherence, 3),
                "accompaniment_dbfs": other_db,
                "drums_dbfs": drum_db,
            }
    # A short isolated coincidence is common when two instruments double a note.
    return {i: e for i, e in evidence.items() if i - 1 in evidence or i + 1 in evidence}
