"""Read the timeline of a Standard MIDI File for an offline synth render."""

import io
import struct
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MidiPhrase:
    """Channel events and positive-length notes, including sustain-pedal holds."""

    events: tuple[tuple[bytes, float], ...]
    note_spans: tuple[tuple[float, float], ...]
    duration_seconds: float
    ignored_initial_program_changes: int = 0


def _read(stream: io.BytesIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated MIDI file")
    return data


def _variable_length(stream: io.BytesIO) -> int:
    value = 0
    for _ in range(4):
        byte = _read(stream, 1)[0]
        value = (value << 7) | (byte & 0x7F)
        if byte < 0x80:
            return value
    raise ValueError("Invalid MIDI variable-length value")


def _chunk(stream: io.BytesIO) -> tuple[bytes, bytes]:
    name, size = struct.unpack(">4sI", _read(stream, 8))
    return name, _read(stream, size)


def _track(data: bytes) -> list[tuple[int, int | bytes | None]]:
    events: list[tuple[int, int | bytes | None]] = []
    stream = io.BytesIO(data)
    tick = 0
    running = 0
    while stream.tell() < len(data):
        tick += _variable_length(stream)
        first = _read(stream, 1)[0]
        if first == 0xFF:
            running = 0
            kind = _read(stream, 1)[0]
            message = _read(stream, _variable_length(stream))
            if kind == 0x2F:
                if message:
                    raise ValueError("Invalid MIDI end-of-track event")
                return [*events, (tick, None)]
            if kind == 0x51:
                tempo = int.from_bytes(message, "big")
                if len(message) != 3 or tempo == 0:
                    raise ValueError("Invalid MIDI tempo event")
                events.append((tick, tempo))
            continue
        if first in (0xF0, 0xF7):
            _read(stream, _variable_length(stream))
            raise ValueError("MIDI system-exclusive or escaped events are unsupported")
        if 0x80 <= first < 0xF0:
            running = first
        elif first < 0x80 and running:
            stream.seek(-1, io.SEEK_CUR)
        else:
            raise ValueError("Invalid MIDI running status or channel event")
        payload = _read(stream, 1 if running >> 4 in (0xC, 0xD) else 2)
        if any(value >= 0x80 for value in payload):
            raise ValueError("Invalid MIDI channel data byte")
        events.append((tick, bytes([running]) + payload))
    raise ValueError("MIDI track has no end-of-track event")


def read_midi(path: Path) -> MidiPhrase:
    """Read SMF 0/1 with tempo maps or SMPTE timing for a single selected patch.

    Initial program selections are counted and skipped. A program selection
    after the first note requires a different, multi-patch render workflow.
    """
    stream = io.BytesIO(path.read_bytes())
    name, header = _chunk(stream)
    if name != b"MThd" or len(header) < 6:
        raise ValueError("Expected a Standard MIDI File header")
    format_number, track_count, division = struct.unpack_from(">HHH", header)
    if format_number not in (0, 1) or not track_count or (format_number == 0 and track_count != 1):
        raise ValueError("Expected a single MIDI timeline in SMF format 0 or 1")

    fixed_tick_seconds = None
    if division & 0x8000:
        frames_per_second = 256 - (division >> 8)
        ticks_per_frame = division & 0xFF
        if frames_per_second not in (24, 25, 29, 30) or not ticks_per_frame:
            raise ValueError("Invalid MIDI SMPTE timing")
        fps = 30000 / 1001 if frames_per_second == 29 else frames_per_second
        fixed_tick_seconds = 1 / (fps * ticks_per_frame)
    elif division == 0:
        raise ValueError("MIDI PPQN division must be positive")

    timeline: list[tuple[int, int | bytes | None]] = []
    read_tracks = 0
    while read_tracks < track_count:
        name, contents = _chunk(stream)
        if name == b"MTrk":
            timeline.extend(_track(contents))
            read_tracks += 1
    timeline.sort(key=lambda event: event[0])

    first_note_tick = next(
        (
            tick
            for tick, message in timeline
            if isinstance(message, bytes) and message[0] >> 4 == 0x9 and message[2]
        ),
        None,
    )
    if first_note_tick is None:
        raise ValueError("MIDI contains no Note On events")
    events: list[tuple[bytes, float]] = []
    open_notes: dict[tuple[int, int], deque[float]] = defaultdict(deque)
    sustain: set[int] = set()
    deferred: dict[int, list[float]] = defaultdict(list)
    spans: list[tuple[float, float]] = []
    ignored_programs = 0
    elapsed = 0.0
    previous_tick = 0
    seconds_per_tick = fixed_tick_seconds or 0.5 / division
    for tick, message in timeline:
        elapsed += (tick - previous_tick) * seconds_per_tick
        previous_tick = tick
        if isinstance(message, int) and fixed_tick_seconds is None:
            seconds_per_tick = message / (division * 1_000_000)
        if not isinstance(message, bytes):
            continue
        kind, channel = message[0] >> 4, message[0] & 0x0F
        if kind == 0xC:
            if tick > first_note_tick:
                raise ValueError("MIDI changes programs after the first note; select one patch")
            ignored_programs += 1
            continue
        events.append((message, elapsed))
        if kind == 0x9 and message[2] != 0:
            open_notes[channel, message[1]].append(elapsed)
        elif kind in (0x8, 0x9) and open_notes[channel, message[1]]:
            start = open_notes[channel, message[1]].popleft()
            if channel in sustain:
                deferred[channel].append(start)
            else:
                spans.append((start, elapsed))
        elif kind == 0xB:
            controller, value = message[1], message[2]
            if controller == 64 and value >= 64:
                sustain.add(channel)
            elif controller in (64, 120, 121):
                spans.extend((start, elapsed) for start in deferred.pop(channel, ()))
                if controller in (64, 121):
                    sustain.discard(channel)
            if controller in (120, 123):
                for (note_channel, _), starts in open_notes.items():
                    if note_channel != channel:
                        continue
                    if controller == 123 and channel in sustain:
                        deferred[channel].extend(starts)
                    else:
                        spans.extend((start, elapsed) for start in starts)
                    starts.clear()
    if any(open_notes.values()) or any(deferred.values()):
        raise ValueError("MIDI ends with notes still held by a key or sustain pedal")
    positive_spans = tuple(sorted((start, stop) for start, stop in spans if stop > start))
    if not positive_spans:
        raise ValueError("MIDI has no complete note with positive duration")
    return MidiPhrase(tuple(events), positive_spans, elapsed, ignored_programs)
