"""Quarter-note bar timing shared by all rehearsal exports."""

from dataclasses import dataclass
from math import isclose, isfinite

from arrangement.domain import Record


@dataclass(frozen=True)
class ScoreClock:
    beats: int
    steps: int
    cell_lengths: tuple[tuple[float, ...], ...]

    @property
    def seconds_per_bar(self) -> tuple[float, ...]:
        return tuple(map(sum, self.cell_lengths))

    @classmethod
    def from_source(cls, source: Record, bars: int) -> "ScoreClock":
        beats = source.get("beats_per_bar", 4)
        steps = source.get("steps_per_beat", 1)
        timeline = source.get("timeline")
        if not timeline:
            return cls(beats, steps, ((60.0 / source["tempo"] / steps,) * (beats * steps),) * bars)
        if not isinstance(timeline, list) or len(timeline) != bars:
            raise ValueError("timeline must cover every bar in order")
        durations = []
        previous = None
        for number, item in enumerate(timeline, 1):
            if not isinstance(item, dict) or item.get("bar") != number:
                raise ValueError(f"timeline: expected bar {number}")
            start, end = item.get("start"), item.get("end")
            if not isinstance(start, (float, int)) or not isinstance(end, (float, int)):
                raise TypeError(f"timeline bar {number}: expected numeric start/end seconds")
            if not isfinite(start) or not isfinite(end):
                raise ValueError(f"timeline bar {number}: expected finite start/end seconds")
            if start < 0 or end <= start:
                raise ValueError(f"timeline bar {number}: expected increasing positive time")
            if previous is not None and not isclose(start, previous, abs_tol=0.002):
                raise ValueError(f"timeline bar {number}: expected contiguous bar boundaries")
            explicit_cells = item.get("cell_starts")
            onsets = explicit_cells if explicit_cells is not None else item.get("beats")
            divisions = 1 if explicit_cells is not None else steps
            if onsets is None:
                durations.append(((end - start) / (beats * steps),) * (beats * steps))
            else:
                if (
                    not isinstance(onsets, list)
                    or not 1 <= len(onsets) <= beats * steps // divisions
                    or not all(type(t) in (float, int) and isfinite(t) for t in onsets)
                    or not isclose(onsets[0], start, abs_tol=0.002)
                ):
                    raise ValueError(f"timeline bar {number}: invalid beat timestamps")
                intervals = tuple(b - a for a, b in zip(onsets, [*onsets[1:], end]))
                if any(duration <= 0 for duration in intervals):
                    raise ValueError(f"timeline bar {number}: beat timestamps must increase")
                durations.append(
                    tuple(dt / divisions for dt in intervals for _ in range(divisions))
                )
            previous = end
        return cls(beats, steps, tuple(durations))

    def microseconds_per_beat(self, index: int, cell: int = 0) -> int:
        tempo = round(self.cell_lengths[index][cell] * self.steps * 1_000_000)
        if not 1 <= tempo <= 0xFFFFFF:
            raise ValueError(f"timeline bar {index + 1}: tempo outside MIDI range")
        return tempo
