"""Write ordered MIDI events using delta times."""

from collections.abc import Iterable

import mido


def append_timed(
    track: mido.MidiTrack, events: Iterable[tuple[int, mido.Message | mido.MetaMessage]]
) -> int:
    previous = 0
    for tick, message in events:
        track.append(message.copy(time=tick - previous))
        previous = tick
    return previous


def append_pitched_notes(
    track: mido.MidiTrack,
    events: list[tuple[int, int, int]],
    channel: int,
    attack_velocity: int,
) -> int:
    previous = 0
    for tick, on, pitch in sorted(events):
        track.append(
            mido.Message(
                "note_on" if on else "note_off",
                note=pitch,
                velocity=attack_velocity if on else 0,
                channel=channel,
                time=tick - previous,
            )
        )
        previous = tick
    return previous
