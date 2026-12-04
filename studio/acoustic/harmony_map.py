"""Estimate local harmony from aligned stem notes, bass movement and tonal context."""

from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .transcription_instruments import HARMONY_SOURCE_FAMILIES, source_family

Record = dict[str, Any]
Chroma = NDArray[np.float64]
NAMES = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)


def _triad(hist: Chroma, bass: list[int | None]) -> tuple[int, int, float] | None:
    if not hist.any():
        return None
    chroma = hist / hist.sum()
    attack = next((n % 12 for n in bass if n is not None), None)
    bass_hist = np.bincount([n % 12 for n in bass if n is not None], minlength=12).astype(
        np.float64
    )
    bass_hist = bass_hist / max(1, int(bass_hist.sum()))
    scores = []
    for root in range(12):
        for third in (3, 4):
            tonic, color, fifth = chroma[[root, (root + third) % 12, (root + 7) % 12]]
            fit = tonic + color + fifth
            if tonic < 0.075 or color < 0.06 or fit < 0.68:
                continue
            if fifth < 0.04 and (attack != root or bass_hist[root] < 0.42):
                continue
            score = float(fit + 0.20 * bass_hist[root] + 0.10 * (attack == root))
            scores.append((score, root, third, float(fit)))
    scores.sort(reverse=True)
    if not scores or (len(scores) > 1 and scores[0][0] - scores[1][0] < 0.07):
        return None
    _, root, third, fit = scores[0]
    return root, third, fit


def _key_region(hist: Chroma, triads: list[tuple[int, int]]) -> tuple[str, float] | None:
    if np.count_nonzero(hist) < 5 or len(set(triads)) < 2 or np.ptp(hist) < 1e-9:
        return None
    scores = []
    for tonic in range(12):
        for third, profile, mode in [(3, MINOR, "minor"), (4, MAJOR, "major")]:
            correlation = float(np.corrcoef(hist, np.roll(profile, tonic))[0, 1])
            roots = triads.count((tonic, third)) / len(triads)
            dominants = triads.count(((tonic + 7) % 12, 4)) / len(triads)
            score = 0.65 * correlation + 0.35 * roots + 0.2 * min(roots, dominants)
            name = "C#" if tonic == 1 and third == 3 else NAMES[tonic]
            scores.append((score, f"{name} {mode}"))
    scores.sort(reverse=True)
    margin = scores[0][0] - scores[1][0]
    return (scores[0][1], round(margin, 3)) if scores[0][0] >= 0.48 and margin >= 0.10 else None


def apply_harmony_map(
    source: Record, *, family_for: Callable[[object], str | None] = source_family
) -> None:
    """Keep per-stem candidates intact and add only supported ensemble chord/key hypotheses."""
    by_bar: dict[int, list[Record]] = defaultdict(list)
    for phrase in source["phrases"]:
        by_bar[phrase["bar"]].append(phrase)
    bass_events = {
        (track["name"], round(event["start"], 4)): event
        for track in source.get("tracks", [])
        if family_for(track["name"]) == "bass"
        for event in track.get("events", [])
    }
    steps = source["steps_per_beat"]
    chords: list[Record] = []
    histograms: list[Chroma] = []
    bass_lines: list[list[int | None]] = []
    bass_evidence: list[list[bool]] = []
    accompaniment: list[Chroma] = []
    triads: dict[int, tuple[int, int]] = {}
    for bar in source["timeline"]:
        number = bar["bar"]
        starts = bar["cell_starts"]
        lengths = np.diff([*starts, bar["end"]])
        chromas = np.zeros((len(starts), 12))
        upper = np.zeros_like(chromas)
        bass: list[int | None] = [None] * len(starts)
        supported = [False] * len(starts)
        bass_observations: list[dict[int, bool]] = [{} for _ in starts]
        for phrase in by_bar[number]:
            track_name = phrase.get("instrument")
            sound = family_for(track_name)
            if sound != "mix" and sound not in HARMONY_SOURCE_FAMILIES:
                continue
            relative = phrase.get("relative_bar_db", 0.0)
            if relative < -38 or phrase.get("bar_rms_dbfs", 0.0) < -65:
                continue
            level = float(np.clip(10 ** (relative / 40), 0.15, 1.0))
            for i, notes in enumerate((phrase.get("cells") or [])[: len(starts)]):
                if not notes:
                    continue
                if sound == "bass":
                    lowest = min(notes)
                    event = bass_events.get((track_name, round(starts[i], 4)), {})
                    contrast = (event.get("mix_pitch_contrast_db") or {}).get(str(lowest))
                    bass_observations[i][lowest] = bass_observations[i].get(lowest, False) or (
                        contrast is not None and contrast >= 3
                    )
                    pcs = {lowest % 12}
                else:
                    pcs = {n % 12 for n in notes}
                for pc in pcs:
                    weight = lengths[i] * level / len(pcs)
                    chromas[i, pc] += weight
                    if sound != "bass":
                        upper[i, pc] += weight
        for i, observations in enumerate(bass_observations):
            if len(observations) == 1:
                bass[i], supported[i] = next(iter(observations.items()))
        histograms.append(chromas.sum(axis=0))
        accompaniment.append(upper)
        bass_lines.append(bass)
        bass_evidence.append(supported)
        whole = _triad(histograms[-1], bass)
        segments = [(0, len(starts), whole)]
        # Use half-bar harmony only where both halves resolve to distinct triads.
        middle = len(starts) // 2
        if middle >= steps:
            left = _triad(chromas[:middle].sum(axis=0), bass[:middle])
            right = _triad(chromas[middle:].sum(axis=0), bass[middle:])
            if left and right and left[:2] != right[:2]:
                segments = [(0, middle, left), (middle, len(starts), right)]
        # Resolve quicker changes only when a harmonic instrument supports each beat.
        if len(starts) >= steps * 2 and len(starts) % steps == 0:
            beats: list[tuple[int, int, tuple[int, int, float]]] = []
            for a in range(0, len(starts), steps):
                b = a + steps
                if np.count_nonzero(upper[a:b].sum(axis=0)) < 2:
                    break
                beat_chord = _triad(chromas[a:b].sum(axis=0), bass[a:b])
                if beat_chord is None:
                    break
                if beats and beats[-1][2][:2] == beat_chord[:2]:
                    beats[-1] = (beats[-1][0], b, beats[-1][2])
                else:
                    beats.append((a, b, beat_chord))
            if len(beats) > 1 and beats[-1][1] == len(starts):
                segments = list(beats)
        if whole:
            triads[number] = whole[:2]
        for start, end, candidate in segments:
            if candidate is None:
                continue
            root, third, fit = candidate
            symbol = NAMES[root] + ("m" if third == 3 else "")
            region = bass[start:end]
            first = region[0]
            if (
                first is not None
                and supported[start]
                and first % 12 in {(root + third) % 12, (root + 7) % 12}
            ):
                stable = sum(n == first for n in region[:steps]) >= min(2, steps)
                if stable:
                    symbol += "/" + NAMES[first % 12]
            chords.append(
                {
                    "bar": number,
                    "step": start,
                    "symbol": symbol,
                    "through_bar": number,
                    "root": root,
                    "third": third,
                    "chroma_coverage": round(fit, 3),
                    "basis": "duration-weighted stem pitch classes and bass contour",
                }
            )
    # A bass anticipation can cross the barline before the rest of the chord arrives.
    for chord in chords:
        i = chord["bar"] - 1
        if i < 1 or chord["step"] != 0 or not bass_lines[i]:
            continue
        target = bass_lines[i][0]
        previous = bass_lines[i - 1]
        if (
            target is None
            or not previous
            or previous[-1] != target
            or not bass_evidence[i][0]
            or (target - chord["root"]) % 12 not in {chord["third"], 7}
        ):
            continue
        start = len(previous) - 1
        while start and previous[start - 1] == target:
            start -= 1
        if start == 0 or len(previous) - start > steps or not any(bass_evidence[i - 1][start:]):
            continue
        upper = accompaniment[i - 1][start:].sum(axis=0)
        triad_pcs = [(chord["root"] + interval) % 12 for interval in (0, chord["third"], 7)]
        if upper.any() and upper[triad_pcs].sum() < 0.75 * upper.sum():
            continue
        chord.update(
            bar=i,
            step=start,
            symbol=chord["symbol"].split("/")[0] + "/" + NAMES[target % 12],
            basis="pooled triad with a mix-supported bass anticipation across the barline",
        )
    keys = []
    sections = source["key_sections"] if "key_sections" in source else source.get("sections", [])
    for section in sections:
        for first in range(section["start_bar"], section["end_bar"] + 1, 8):
            last = min(first + 7, section["end_bar"])
            group = [triads[b] for b in range(first, last + 1) if b in triads]
            if last - first < 3 or len(group) < 3:
                continue
            key = _key_region(np.sum(histograms[first - 1 : last], axis=0), group)
            if key:
                keys.append(
                    {
                        "start_bar": first,
                        "end_bar": last,
                        "name": key[0],
                        "score_margin": key[1],
                        "basis": "local chroma and triad functions",
                    }
                )
    source["ensemble_chord_candidates"] = chords
    source["local_key_candidates"] = keys
