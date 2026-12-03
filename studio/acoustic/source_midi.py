"""Export one source track using absolute recording times and labeled evidence."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import mido

from .midi_events import append_pitched_notes
from .note_model import NoteSpan
from .transcription_instruments import source_family


class SourceMidiWriter:
    programs: ClassVar[dict[str, int]] = {
        "bass": 33,
        "guitar": 27,
        "vocals": 53,
        "backing": 53,
        "synth": 80,
    }

    def __init__(self, *, family_for: Callable[[object], str | None] = source_family):
        self.family_for = family_for

    @staticmethod
    def quantized_spans(events: list[dict[str, Any]]) -> list[NoteSpan]:
        spans: list[NoteSpan] = []
        active: dict[int, int] = {}
        for event in events:
            following = {}
            for pitch in event["pitches"]:
                index = active.get(pitch)
                if (
                    pitch in event["continued"]
                    and index is not None
                    and abs(spans[index].end - event["start"]) <= 0.0002
                ):
                    prior = spans[index]
                    spans[index] = NoteSpan(pitch, prior.start, event["end"], prior.score)
                else:
                    index = len(spans)
                    spans.append(NoteSpan(pitch, event["start"], event["end"], event["confidence"]))
                following[pitch] = index
            active = following
        return spans

    _quantized = quantized_spans

    def write(
        self,
        path: Path,
        name: str,
        tempo: float,
        result: dict[str, Any],
        duration: float,
    ) -> str:
        raw = result["model_notes"]
        spans = [NoteSpan(**n) for n in raw] if raw else self.quantized_spans(result["events"])
        kind = "raw_model_spans" if raw else "quantized_source_candidates"
        self.write_spans(path, name, tempo, spans, duration, kind)
        return kind

    def write_spans(
        self,
        path: Path,
        name: str,
        tempo: float,
        spans: list[NoteSpan],
        duration: float,
        kind: str,
    ) -> None:
        family = self.family_for(name) or name
        percussion = family == "drums"
        channel = 9 if percussion else 0
        midi = mido.MidiFile(type=0, ticks_per_beat=960)
        track = mido.MidiTrack()
        midi.tracks.append(track)
        track.append(mido.MetaMessage("track_name", name=f"{name} ({kind})"))
        micros = mido.bpm2tempo(tempo)
        track.append(mido.MetaMessage("set_tempo", tempo=micros))
        if not percussion:
            track.append(
                mido.Message(
                    "program_change",
                    channel=channel,
                    program=self.programs.get(family, 0),
                )
            )
        ticks_per_second = midi.ticks_per_beat * 1_000_000 / micros
        messages: list[tuple[int, int, int]] = []
        for span in spans:
            start = round(span.start * ticks_per_second)
            end = max(start + 1, round(span.end * ticks_per_second))
            messages.extend([(start, 1, span.pitch), (end, 0, span.pitch)])
        previous = append_pitched_notes(track, messages, channel, 80)
        track.append(
            mido.MetaMessage(
                "end_of_track",
                time=max(0, round(duration * ticks_per_second) - previous),
            )
        )
        midi.save(path)
