from __future__ import annotations

import math
from itertools import combinations, product

GRID = 1 / 16
COMMON_CHORDS = (
    {0, 4, 7},
    {0, 3, 7},
    {0, 4, 7, 10},
    {0, 4, 7, 11},
    {0, 3, 7, 10},
    {0, 2, 4, 7},
    {0, 2, 3, 7},
)
STANDARD_TUNINGS = {"guitar": (64, 59, 55, 50, 45, 40), "bass": (43, 38, 33, 28)}
TUNINGS = {part: list(tuning) for part, tuning in STANDARD_TUNINGS.items()}


def tab_position_error(
    pitch: int, string: int, fret: int, tuning: list[int] | tuple[int, ...]
) -> str | None:
    if not 1 <= string <= len(tuning):
        return "invalid string"
    if not 0 <= fret <= 21:
        return "outside 21 frets"
    if tuning[string - 1] + fret != pitch:
        return "TAB pitch mismatch"
    return None


def guitar_grip(frets: list[int]) -> bool:
    pressed = [fret for fret in frets if fret > 0]
    # Use independent fingers. Barre-dependent shapes require a human review.
    return len(pressed) <= 4 and (not pressed or max(pressed) - min(pressed) < 3)


def active_notes(events: list[dict], onset: float) -> list[dict]:
    return [
        event
        for event in events
        if event["start_beat"] <= onset < event["start_beat"] + event["duration_beats"] - 1e-8
    ]


def common_chord(pitches: tuple[int, ...]) -> bool:
    return any({(pitch - root) % 12 for pitch in pitches} in COMMON_CHORDS for root in pitches)


def reduce_notes(
    part: str,
    notes: list[dict],
    bass_notes: list[dict],
    bpm: float,
    duration: float,
) -> tuple[list[dict], list[str]]:
    """Generate a conservative draft in one shared quarter-note timeline."""
    factor = bpm / 60
    grouped: dict[float, list[tuple[int, float, float, float]]] = {}
    changes = []
    for note in notes:
        pitch, onset, end = (note[k] for k in ("pitch", "start_seconds", "end_seconds"))
        if (
            not isinstance(pitch, int)
            or not 0 <= pitch <= 127
            or not (
                math.isfinite(onset)
                and math.isfinite(end)
                and 0 <= onset < end
                and onset < duration
            )
        ):
            changes.append(f"MIDI {pitch} at {onset}: invalid or out-of-bounds candidate omitted")
            continue
        source_pitch = pitch
        if part in TUNINGS and pitch < min(TUNINGS[part]) <= pitch + 12:
            pitch += 12
        onset_beat = round(onset * factor / GRID) * GRID
        end_beat = max(onset_beat + GRID, round(min(end, duration) * factor / GRID) * GRID)
        # A final onset can round up to the end of the shared timeline.
        last_beat = math.ceil(duration * factor / GRID) * GRID
        if end_beat > last_beat:
            onset_beat, end_beat = last_beat - GRID, last_beat
        if pitch in {event[0] for event in grouped.get(onset_beat, [])}:
            changes.append(f"{onset:.3f} s MIDI {source_pitch}: duplicate attack merged")
        grouped.setdefault(onset_beat, []).append((pitch, end_beat, onset, source_pitch))

    events: list[dict] = []
    held: list[dict] = []
    hand_position = 0
    groups = sorted(grouped.items())
    for index, (onset_beat, candidates) in enumerate(groups):
        held = active_notes(held, onset_beat)
        pitches = list(dict.fromkeys(item[0] for item in sorted(candidates, reverse=True)))
        ends = {pitch: (end, onset, original) for pitch, end, onset, original in sorted(candidates)}
        onset = onset_beat / factor
        selected: dict[int, tuple[int | None, int | None]] = {}
        if part == "keyboard":
            active = [e["pitches"][0] for e in held]
            for pitch in pitches:
                end = ends[pitch][0] / factor
                if pitch < 48 or (
                    pitch < 55
                    and any(
                        pitch - bass["pitch"] in (0, 12)
                        and bass["start_seconds"] < end
                        and onset < bass["end_seconds"]
                        for bass in bass_notes
                    )
                ):
                    continue
                voices = active + list(selected) + [pitch]
                if (
                    pitch not in voices[:-1]
                    and len(voices) <= 3
                    and max(voices) - min(voices) <= 12
                ):
                    selected[pitch] = (None, None)
        else:
            occupied = {e["strings"][0] for e in held}
            frets = [e["frets"][0] for e in held]
            tuning = TUNINGS[part]
            options = {
                pitch: [
                    (string, pitch - open_pitch)
                    for string, open_pitch in enumerate(tuning, 1)
                    if string not in occupied and 0 <= pitch - open_pitch <= 21
                ]
                for pitch in pitches
            }
            best = None
            limit = 1 if part == "bass" else min(len(tuning) - len(held), 4)
            next_frets = []
            if index + 1 < len(groups):
                next_pitch = max(item[0] for item in groups[index + 1][1])
                next_frets = [next_pitch - base for base in tuning if 0 < next_pitch - base <= 21]
            # Cap simultaneous classifier candidates to bound the search.
            for count in range(min(limit, len(pitches)), 0, -1):
                for voicing in combinations(pitches[:10], count):
                    for tab in product(*(options[pitch] for pitch in voicing)):
                        grip = frets + [fret for _, fret in tab]
                        if len({string for string, _ in tab}) != count or not guitar_grip(grip):
                            continue
                        position = min((fret for fret in grip if fret), default=hand_position)
                        future_shift = min((abs(position - f) for f in next_frets), default=0)
                        cost = (
                            voicing[0] != pitches[0],
                            not common_chord(voicing),
                            2 * abs(hand_position - position) + future_shift,
                            sum(grip),
                            tab,
                        )
                        if best is None or cost < best:
                            best = cost
                            selected = dict(zip(voicing, tab))
                if selected:
                    hand_position = min(
                        (fret for _, fret in selected.values() if fret), default=hand_position
                    )
                    break
        for pitch in pitches:
            end_beat, source_onset, original = ends[pitch]
            if pitch not in selected:
                reason = "omitted in playable reduction"
                if part in TUNINGS and pitch < min(TUNINGS[part]):
                    reason = "below standard tuning, omitted. Recording tuning unverified"
                changes.append(f"{source_onset:.3f} s MIDI {original}: {reason}")
                continue
            string, fret = selected[pitch]
            if pitch != original:
                changes.append(
                    f"{source_onset:.3f} s MIDI {original} to {pitch}: "
                    "standard-tuning octave substitution. Recording tuning unverified"
                )
            event = {
                "start_beat": onset_beat,
                "duration_beats": end_beat - onset_beat,
                "pitches": [pitch],
                "hand": "right" if part == "keyboard" else "single",
                "strings": [] if string is None else [string],
                "frets": [] if fret is None else [fret],
            }
            events.append(event)
            held.append(event)
    return events, changes
