"""Realized note intervals shared by the two playback adapters and MusicXML ties."""

from dataclasses import dataclass

from arrangement.domain import Cells, Record
from arrangement.percussion_parts import performed_bars
from arrangement.score.clock import ScoreClock

Tracks = list[tuple[Record, list[Cells]]]


@dataclass(frozen=True)
class NoteEvent:
    start: int
    stop: int
    pitch: int
    instrument: str


def sounding_events(
    player: Record, bars: list[Cells], decisions: list[Record], clock: ScoreClock
) -> list[NoteEvent]:
    rows = performed_bars(decisions)
    active: dict[int, tuple[int, str]] = {}
    events: list[NoteEvent] = []
    step = 0
    previous_role = None
    previous_source = None
    for index, bar in enumerate(bars):
        row = rows.get((player["id"], index + 1))
        instrument = row["instrument"] if row else player["instrument"]
        ties = row.get("continuations") if row else None
        role = row.get("base_role", row["role"]) if row else None
        source = row.get("source_instrument") if row else None
        for position, cell in enumerate(bar[: len(clock.cell_lengths[index])]):
            continuation = set(ties[position]) if ties else set()
            if (
                instrument != "drums"
                and position == 0
                and (role != previous_role or source != previous_source)
            ):
                continuation.clear()
            for n, (start, sound) in list(active.items()):
                if n not in cell or n not in continuation or sound != instrument:
                    events.append(NoteEvent(start, step, n, sound))
                    del active[n]
            for n in cell:
                active.setdefault(n, (step, instrument))
            step += 1
        previous_role, previous_source = role, source
    events.extend(NoteEvent(start, step, n, sound) for n, (start, sound) in active.items())
    return sorted(events, key=lambda e: (e.start, e.pitch, e.stop))
