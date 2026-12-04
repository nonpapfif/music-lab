"""Quarter-note bar timing shared by all rehearsal exports."""

from dataclasses import dataclass
from math import isclose, isfinite

from acoustic.meter_map import bar_meter, bar_swing, subdivision_phase
from arrangement.domain import Record


@dataclass(frozen=True)
class ScoreClock:
    beats: int
    steps: int
    cell_lengths: tuple[tuple[float, ...], ...]
    meters: tuple[int, ...] = ()
    swings: tuple[float, ...] = ()
    declared_measures: tuple[bool, ...] = ()

    def meter(self, index: int) -> int:
        return self.meters[index] if self.meters else self.beats

    def swing(self, index: int) -> float:
        return self.swings[index] if self.swings else 0.5

    def declared(self, index: int) -> bool:
        return bool(self.declared_measures and self.declared_measures[index])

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
        meters = []
        swings = []
        declared = []
        previous = None
        for number, item in enumerate(timeline, 1):
            if not isinstance(item, dict) or item.get("bar") != number:
                raise ValueError(f"timeline: expected bar {number}")
            meter = bar_meter(item, beats)
            ratio = bar_swing(item, steps)
            meters.append(meter)
            swings.append(ratio)
            declared.append(
                item.get("beat_clock") == "declared"
                and item.get("kind") not in ("pickup", "preroll")
            )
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
                if ratio == 0.5:
                    durations.append(((end - start) / (meter * steps),) * (meter * steps))
                    previous = end
                    continue
                intervals = ((end - start) / meter,) * meter
                divisions = steps
            else:
                if (
                    not isinstance(onsets, list)
                    or not 1 <= len(onsets) <= meter * steps // divisions
                    or not all(type(t) in (float, int) and isfinite(t) for t in onsets)
                    or not isclose(onsets[0], start, abs_tol=0.002)
                ):
                    raise ValueError(f"timeline bar {number}: invalid beat timestamps")
                intervals = tuple(b - a for a, b in zip(onsets, [*onsets[1:], end]))
                if any(duration <= 0 for duration in intervals):
                    raise ValueError(f"timeline bar {number}: beat timestamps must increase")
            durations.append(
                tuple(
                    dt / divisions
                    if ratio == 0.5 or divisions == 1
                    else dt
                    * (
                        subdivision_phase(i + 1, divisions, ratio)
                        - subdivision_phase(i, divisions, ratio)
                    )
                    for dt in intervals
                    for i in range(divisions)
                )
            )
            previous = end
        return cls(beats, steps, tuple(durations), tuple(meters), tuple(swings), tuple(declared))

    def microseconds_per_beat(self, index: int, cell: int = 0) -> int:
        tempo = round(self.cell_lengths[index][cell] * self.steps * 1_000_000)
        if not 1 <= tempo <= 0xFFFFFF:
            raise ValueError(f"timeline bar {index + 1}: tempo outside MIDI range")
        return tempo
