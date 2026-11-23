from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree.ElementTree import SubElement

from musiccopy.runtime import assets_root

if TYPE_CHECKING:
    from music21.stream import Part, Score


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def features(source: Path, target: Path) -> None:
    import librosa
    import numpy as np

    y, rate = librosa.load(source, sr=22050, mono=True)
    onset = librosa.onset.onset_strength(y=y, sr=rate)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset, sr=rate)
    centroid = librosa.feature.spectral_centroid(y=y, sr=rate)[0]
    rms = librosa.feature.rms(y=y)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=rate)
    sections = []
    for start in range(0, int(len(y) / rate) + 1, 10):
        selected = (times >= start) & (times < start + 10)
        if selected.any():
            sections.append(
                {
                    "start_seconds": start,
                    "rms": float(np.mean(rms[selected])),
                    "spectral_centroid_hz": float(np.mean(centroid[selected])),
                }
            )
    write(
        target,
        {
            "duration_seconds": len(y) / rate,
            "mono_measurement_rate": rate,
            "estimated_bpm": float(np.asarray(tempo).reshape(-1)[0]),
            "beat_candidates_seconds": librosa.frames_to_time(beats, sr=rate).tolist(),
            "sections": sections,
            "meter_verified": False,
            "limitation": "Energy and centroid do not identify an effect or instrument.",
        },
    )


def transcribe(source: Path, target: Path, part: str) -> None:
    import torch

    sys.path.insert(0, str(assets_root() / "vendor/tsumugi"))
    from instrument_agnostic_amt.amt.cli.infer import _load_model_and_settings
    from instrument_agnostic_amt.amt.inference.audio import load_audio
    from instrument_agnostic_amt.amt.inference.windowed import decode_notes
    from instrument_agnostic_amt.taxonomy.instrument_classes import (
        get_instrument_class_id_by_name,
    )

    families = {
        "guitar": (
            "guitar_v1_5",
            [
                "acoustic_guitar",
                "electric_guitar_clean",
                "distorted_guitar",
                "electric_guitar_muted",
                "guitar_harmonics",
            ],
        ),
        "bass": ("bass_v2", ["electric_bass", "acoustic_bass", "synth_bass"]),
        "drums": ("drums_v1_5", ["drums"]),
        "keyboard": (
            "other_v1_5",
            ["piano", "electric_piano", "organ", "synth_pad", "synth_lead", "strings"],
        ),
        "organ": ("other_v1_5", ["organ", "electric_piano"]),
        "strings": ("other_v1_5", ["strings"]),
    }
    if part not in families:
        raise ValueError("Unsupported transcription part")
    name, instruments = families[part]
    model_path = assets_root() / "models/transcription" / f"{name}.pth"
    identity = {
        "part": part,
        "source_sha256": file_digest(source),
        "model_sha256": file_digest(model_path),
        "worker_sha256": file_digest(Path(__file__)),
    }
    if target.exists() and json.loads(target.read_text()).get("identity") == identity:
        return
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    torch.set_num_threads(4)
    model, cfg, settings = _load_model_and_settings(
        assets_root() / "models/transcription" / f"{name}.pth",
        device=device,
        window_ms_override=None,
        stride_ms_override=None,
        track_batch_size_override=None,
    )
    selected = replace(
        settings,
        disable_tqdm=True,
        allowed_instrument_ids=tuple(get_instrument_class_id_by_name(name) for name in instruments),
    )
    waveform = load_audio(source, target_sample_rate=int(cfg.sample_rate))
    notes, stats = decode_notes(
        model,
        cfg,
        waveform,
        instrument_filter_id=None,
        device=device,
        amp_enabled=False,
        amp_dtype=torch.float16,
        settings=selected,
        velocity=80,
    )
    events = []
    for note in notes:
        data = asdict(note)
        events.append(
            {
                "pitch": int(note.pitch),
                "start_seconds": data["start_sample"] / cfg.sample_rate,
                "end_seconds": data["end_sample"] / cfg.sample_rate,
                "instrument_id": int(note.instrument_id),
            }
        )
    write(
        target,
        {
            "status": "machine_candidates",
            "source": str(source),
            "device": str(device),
            "notes": events,
            "stats": stats,
            "identity": identity,
        },
    )


def lily_pitch(midi: int) -> str:
    names = ["c", "cis", "d", "ees", "e", "f", "fis", "g", "aes", "a", "bes", "b"]
    octave = midi // 12 - 4
    return names[midi % 12] + ("'" * octave if octave >= 0 else "," * -octave)


def lily_tempo(bpm: float) -> str:
    if float(bpm).is_integer():
        return f"\\tempo 4 = {bpm:g}"
    return f'\\tempo "Quarter = {bpm:g}"'


def lily_events(
    events: list[dict],
    hand: str,
    length: Fraction,
    *,
    tablature: bool = False,
    measure_beats: Fraction = Fraction(4),
    phase: Fraction = Fraction(0),
    rest: str = "r",
) -> str:
    selected = sorted((e for e in events if e["hand"] == hand), key=lambda e: e["start_beat"])
    lanes: list[list[dict]] = []
    for event in selected:
        lane = next(
            (
                lane
                for lane in lanes
                if lane[-1]["start_beat"] + lane[-1]["duration_beats"] <= event["start_beat"]
            ),
            None,
        )
        if lane is None:
            lanes.append([event])
        else:
            lane.append(event)
    if len(lanes) > 1:
        voices = [
            "{ "
            + lily_events(
                lane,
                hand,
                length,
                tablature=tablature,
                measure_beats=measure_beats,
                phase=phase,
                rest=rest if index == 0 else "s",
            )
            + " }"
            for index, lane in enumerate(lanes)
        ]
        return "<< " + " \\\\ ".join(voices) + " >>"
    items: list[str] = []
    cursor = Fraction(0)

    def emit(pitches: list[str], beats: Fraction) -> None:
        nonlocal cursor
        token = "<" + " ".join(pitches) + ">" if pitches else rest
        while beats:
            remaining_in_bar = measure_beats - (phase + cursor) % measure_beats
            chunk = min(beats, remaining_in_bar)
            # Straight-grid notes use real LilyPond note values. Keep an exact
            # rational duration for legacy tuplets on the shared MIDI grid.
            if chunk.denominator & (chunk.denominator - 1):
                denominator = 4 * (1 << max(0, (chunk.denominator - 1).bit_length()))
                unit = Fraction(4, denominator)
                ratio = chunk / unit
                duration = f"{denominator}*{ratio.numerator}/{ratio.denominator}"
            else:
                denominator = 1
                while Fraction(4, denominator) > chunk:
                    denominator *= 2
                unit = Fraction(4, denominator)
                duration = str(denominator)
                if unit * Fraction(3, 2) <= chunk:
                    unit *= Fraction(3, 2)
                    duration += "."
                chunk = unit
            cursor += chunk
            beats -= chunk
            items.append(token + duration + ("~" if pitches and beats else ""))

    for event in selected:
        if event["start_beat"] > cursor:
            emit([], event["start_beat"] - cursor)
        pitches = [lily_pitch(pitch) for pitch in event["pitches"]]
        if tablature and pitches:
            pitches = [
                f"{pitch}\\{string}"
                for pitch, string in zip(pitches, event["strings"], strict=True)
            ]
        emit(pitches, event["duration_beats"])
    if cursor < length:
        emit([], length - cursor)
    return " ".join(items)


def write_tab_musicxml(score: Score, staff: Part, target: Path) -> None:
    from music21 import chord
    from music21.musicxml.m21ToXml import ScoreExporter

    positions: dict[str, tuple[int, int]] = {}
    for event in staff.recurse().notes:
        notes = event.notes if isinstance(event, chord.Chord) else (event,)
        for note in notes:
            note.id = f"tab-{len(positions)}"
            positions[note.id] = note.editorial.tab_position

    # music21 exports chord-level technical marks on the first note only.
    # A note split during XML export can use the same position for each fragment.
    exporter = ScoreExporter(score)
    root = exporter.parse()
    exported = set()
    for note in root.findall("./part/measure/note[pitch]"):
        note_id = note.attrib.pop("id")
        string, fret = positions[note_id]
        exported.add(note_id)
        notations = note.find("notations")
        if notations is None:
            notations = SubElement(note, "notations")
        technical = SubElement(notations, "technical")
        SubElement(technical, "string").text = str(string)
        SubElement(technical, "fret").text = str(fret)
    if exported != positions.keys():
        raise ValueError("MusicXML export lost tablature notes")
    target.write_bytes(exporter.asBytes())


MIDI_TICKS_PER_BEAT = 960
TAB_TUNINGS = {"guitar": (64, 59, 55, 50, 45, 40), "bass": (43, 38, 33, 28)}


def notation_beat(value: float) -> Fraction:
    if not math.isfinite(value):
        raise ValueError("Invalid beat value")
    beat = Fraction(value).limit_denominator(64)
    if abs(float(beat) - value) > 1e-7 or MIDI_TICKS_PER_BEAT % beat.denominator:
        raise ValueError("Section timing is off the supported shared notation grid")
    return beat


def read_meter(value: str) -> tuple[int, int]:
    numerator, denominator = map(int, value.split("/"))
    return numerator, denominator


def validate_tab(events: list[dict], tuning: tuple[int, ...]) -> None:
    string_releases: dict[int, Fraction] = {}
    for event in sorted(events, key=lambda event: event["start_beat"]):
        start = event["start_beat"]
        pitches, strings, frets = (event[key] for key in ("pitches", "strings", "frets"))
        if not len(pitches) == len(strings) == len(frets):
            raise ValueError("Missing TAB assignment")
        for pitch, string, fret in zip(pitches, strings, frets, strict=True):
            if (
                type(string) is not int
                or not 1 <= string <= len(tuning)
                or type(fret) is not int
                or not 0 <= fret <= 21
            ):
                raise ValueError("Invalid TAB string or fret")
            if tuning[string - 1] + fret != pitch:
                raise ValueError("TAB pitch mismatch")
            if string_releases.get(string, Fraction(-1)) > start:
                raise ValueError("Overlapping TAB notes on the same string")
            string_releases[string] = start + event["duration_beats"]


def engrave(folder: Path, target: Path) -> None:
    import imageio_ffmpeg
    import mido
    import music21 as m21
    import numpy as np
    import pretty_midi
    import soundfile as sf

    manifest_path = folder / "score-manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    names = manifest.get("sections")
    paths = (
        [folder / name for name in names]
        if names is not None
        else sorted(folder.glob("section-*.json"))
    )
    if len(paths) != len(set(paths)) or any(
        path.is_symlink() or path.resolve().parent != folder.resolve() for path in paths
    ):
        raise ValueError("Score sections must be distinct files within the score folder")
    part = manifest.get("part", folder.name)
    if part not in {"guitar", "keyboard", "bass"}:
        raise ValueError("Unsupported performance part")
    formats = set(manifest.get("formats", ["musicxml", "pdf", "mid", "mp3"]))
    if not formats <= {"musicxml", "pdf", "mid", "mp3"}:
        raise ValueError("Unsupported requested score format")
    compiler = assets_root() / "tools/lilypond/bin/lilypond"
    if "pdf" in formats and not compiler.is_file():
        raise ValueError("PDF output requires the configured LilyPond compiler")
    if not paths:
        raise ValueError("No validated score sections exist")
    guitar = part == "guitar"
    tuning = TAB_TUNINGS.get(part)
    tablature = tuning is not None
    score = m21.stream.Score()
    combined_midi = pretty_midi.PrettyMIDI()
    part_type = m21.stream.PartStaff if part == "keyboard" else m21.stream.Part
    right = part_type(id="right")
    left = part_type(id="left")
    right.partName = part
    left.partName = "left hand"
    midi_right = pretty_midi.Instrument(0)
    midi_left = pretty_midi.Instrument(0)
    midi_messages: dict[int, list[tuple[int, int, mido.Message]]] = {}
    tempo_changes: dict[int, int] = {}
    meter_changes: dict[int, tuple[int, int]] = {}
    cursor = Fraction(0)
    lily = ['\\version "2.26.0"', '\\header { title = "Performance reduction draft" }']
    sections = [json.loads(path.read_text()) for path in paths]
    offsets = [data["source_offset_seconds"] for data in sections]
    if any(not math.isfinite(offset) or offset < 0 for offset in offsets):
        raise ValueError("Invalid source offset")
    if offsets != sorted(set(offsets)):
        raise ValueError("Score sections must have increasing source offsets")
    if any(not math.isfinite(data["bpm"]) or data["bpm"] <= 0 for data in sections):
        raise ValueError("Invalid section tempo")
    for staff in [right, left]:
        staff.insert(0, m21.tempo.MetronomeMark(number=sections[0]["bpm"]))
    tempo_changes[0] = mido.bpm2tempo(sections[0]["bpm"])
    meter_changes[0] = read_meter(sections[0]["meter"])
    previous_offset = 0.0
    previous_seconds = 60 / sections[0]["bpm"]
    lily_staves: dict[str, list[str]] = {}
    lily_meter = sections[0]["meter"]
    measure_origin = Fraction(0)
    for index, data in enumerate(sections):
        bpm = data["bpm"]
        events = data["events"]
        seconds = 60 / bpm
        if not math.isfinite(bpm) or bpm <= 0:
            raise ValueError("Invalid section tempo")
        if data.get("part", part) != part:
            raise ValueError("Section part differs from output folder")
        offset = data["source_offset_seconds"]
        gap_beats = notation_beat((offset - previous_offset) / previous_seconds)
        cursor += gap_beats
        section_tick = int(cursor * MIDI_TICKS_PER_BEAT)
        tempo_changes[section_tick] = mido.bpm2tempo(bpm)
        meter_changes[section_tick] = read_meter(data["meter"])
        for event in events:
            expected_hands = {"left", "right"} if part == "keyboard" else {"single"}
            if event["hand"] not in expected_hands:
                raise ValueError("Invalid hand assignment for this part")
            if (
                not math.isfinite(event["start_beat"])
                or event["start_beat"] < 0
                or not math.isfinite(event["duration_beats"])
                or event["duration_beats"] <= 0
                or any(type(p) is not int or not 0 <= p <= 127 for p in event["pitches"])
            ):
                raise ValueError("Invalid note timing or pitch")
            event["start_beat"] = notation_beat(event["start_beat"])
            event["duration_beats"] = notation_beat(event["duration_beats"])
            if not event["pitches"] or event["duration_beats"] <= 0:
                raise ValueError("Invalid note timing or pitch")
        event_end = max((e["start_beat"] + e["duration_beats"] for e in events), default=0)
        length = notation_beat(data.get("duration_seconds", event_end * seconds) / seconds)
        if length <= 0 or event_end > length:
            raise ValueError("Events exceed the declared section duration")
        if index + 1 < len(sections) and offset + length * seconds > offsets[index + 1] + 1e-7:
            raise ValueError("Score sections overlap in source time")
        if tuning:
            validate_tab(events, tuning)
        else:
            releases: dict[tuple[str, int], Fraction] = {}
            for event in sorted(events, key=lambda event: event["start_beat"]):
                start = event["start_beat"]
                for pitch in event["pitches"]:
                    key = event["hand"], pitch
                    if releases.get(key, Fraction(-1)) > start:
                        raise ValueError("Overlapping keyboard pitch in one hand")
                    releases[key] = start + event["duration_beats"]
        # Section boundaries remain explicit; no false continuous bar numbering.
        text = f"Source {data['source_offset_seconds']:.1f}s - unverified meter"
        for staff in [right, left]:
            staff.insert(cursor, m21.expressions.TextExpression(text))
            staff.insert(cursor, m21.meter.TimeSignature(data["meter"]))
            staff.insert(cursor, m21.tempo.MetronomeMark(number=bpm))
        for event in events:
            pitches = event["pitches"]
            if not pitches:
                continue
            notes = [m21.note.Note(pitch) for pitch in pitches]
            if tablature:
                for note, string, fret in zip(
                    notes,
                    event["strings"],
                    event["frets"],
                    strict=True,
                ):
                    note.editorial.tab_position = (string, fret)
            obj = notes[0] if len(notes) == 1 else m21.chord.Chord(notes)
            obj.quarterLength = event["duration_beats"]
            staff = left if event["hand"] == "left" else right
            staff.insert(cursor + event["start_beat"], obj)
            midi_staff = midi_left if event["hand"] == "left" else midi_right
            start_tick = int((cursor + event["start_beat"]) * MIDI_TICKS_PER_BEAT)
            end_tick = start_tick + int(event["duration_beats"] * MIDI_TICKS_PER_BEAT)
            for pitch_index, pitch in enumerate(pitches):
                midi_staff.notes.append(
                    pretty_midi.Note(
                        80,
                        pitch,
                        offset + event["start_beat"] * seconds,
                        offset + (event["start_beat"] + event["duration_beats"]) * seconds,
                    )
                )
                channel = (
                    event["strings"][pitch_index] - 1 if tablature else int(event["hand"] == "left")
                )
                messages = midi_messages.setdefault(channel, [])
                messages.extend(
                    (
                        (
                            start_tick,
                            1,
                            mido.Message("note_on", channel=channel, note=pitch, velocity=80),
                        ),
                        (end_tick, 0, mido.Message("note_off", channel=channel, note=pitch)),
                    )
                )
        caption = text.replace('"', "")
        hands = ["right", "left"] if part == "keyboard" else ["single"]
        previous_numerator, previous_denominator = read_meter(lily_meter)
        previous_measure_beats = Fraction(4 * previous_numerator, previous_denominator)
        old_measure_origin = measure_origin
        meter_command = ""
        if data["meter"] != lily_meter:
            lily_meter = data["meter"]
            measure_origin = cursor
            meter_command = f"\\time {lily_meter}"
        numerator, denominator = read_meter(lily_meter)
        measure_beats = Fraction(4 * numerator, denominator)
        for hand in hands + (["tab"] if tablature else []):
            body = lily_events(
                events,
                "single" if hand == "tab" else hand,
                length,
                tablature=hand == "tab",
                measure_beats=measure_beats,
                phase=cursor - measure_origin,
            )
            gap = (
                lily_events(
                    [],
                    hand,
                    gap_beats,
                    measure_beats=previous_measure_beats,
                    phase=cursor - gap_beats - old_measure_origin,
                )
                if gap_beats
                else ""
            )
            lily_staves.setdefault(hand, []).append(
                f'{gap} {meter_command} \\mark \\markup "{caption}" {lily_tempo(bpm)} {body}'
            )
        cursor += length
        previous_offset = offset + length * seconds
        previous_seconds = seconds
    staves = []
    for hand, segments in lily_staves.items():
        body = (
            f"\\time {sections[0]['meter']} "
            + lily_tempo(sections[0]["bpm"])
            + " "
            + " ".join(segments)
        )
        if hand == "tab":
            lily_tuning = "guitar-tuning" if guitar else "bass-tuning"
            staves.append(
                f"\\new TabStaff \\with {{ stringTunings = #{lily_tuning} }} {{ {body} }}"
            )
        else:
            clef = (
                "bass" if hand == "left" or part == "bass" else '"treble_8"' if guitar else "treble"
            )
            staves.append(f"\\new Staff {{ \\clef {clef} {body} }}")
    lily.append("\\score { << " + " ".join(staves) + " >> \\layout { } }")
    score.insert(0, right)
    if tablature:
        right.makeRests(refStreamOrTimeRange=(0, cursor), fillGaps=True, inPlace=True)
    if part == "keyboard":
        score.insert(0, left)
        for staff in [right, left]:
            staff.makeRests(refStreamOrTimeRange=(0, cursor), fillGaps=True, inPlace=True)
        score.insert(
            0, m21.layout.StaffGroup([right, left], name=part, symbol="brace", barTogether=True)
        )
    score.makeNotation(inPlace=True)
    if tablature:
        write_tab_musicxml(score, right, target)
    else:
        score.write("musicxml", fp=str(target))
    combined_midi.instruments = [midi_right, midi_left]
    midi_file = mido.MidiFile(ticks_per_beat=MIDI_TICKS_PER_BEAT)
    duration_ticks = int(cursor * MIDI_TICKS_PER_BEAT)
    conductor = midi_file.add_track()
    last_tick = 0
    for tick in sorted(tempo_changes):
        numerator, denominator = meter_changes[tick]
        conductor.append(
            mido.MetaMessage("set_tempo", tempo=tempo_changes[tick], time=tick - last_tick)
        )
        conductor.append(
            mido.MetaMessage("time_signature", numerator=numerator, denominator=denominator)
        )
        last_tick = tick
    conductor.append(mido.MetaMessage("end_of_track", time=duration_ticks - last_tick))
    for messages in midi_messages.values():
        track = midi_file.add_track()
        last_tick = 0
        for tick, _, message in sorted(messages, key=lambda item: item[:2]):
            track.append(message.copy(time=tick - last_tick))
            last_tick = tick
        track.append(mido.MetaMessage("end_of_track", time=duration_ticks - last_tick))
    midi_file.save(folder / "guide.mid")
    guide = combined_midi.synthesize(fs=22050)
    expected_samples = round(previous_offset * 22050)
    guide = np.pad(guide[:expected_samples], (0, max(0, expected_samples - len(guide))))
    if not np.isfinite(guide).all():
        raise ValueError("Guide contains non-finite samples")
    sf.write(folder / "guide.wav", guide, 22050)
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(folder / "guide.wav"),
            "-c:a",
            "libmp3lame",
            "-b:a",
            "320k",
            str(folder / "guide.mp3"),
        ],
        check=True,
    )
    (folder / "score.ly").write_text("\n".join(lily))
    if "pdf" in formats:
        subprocess.run(
            [str(compiler), "-o", str(folder / "score"), str(folder / "score.ly")], check=True
        )
    artifacts = {
        "musicxml": target,
        "pdf": folder / "score.pdf",
        "mid": folder / "guide.mid",
        "mp3": folder / "guide.mp3",
    }
    if any(not artifacts[fmt].is_file() or artifacts[fmt].stat().st_size == 0 for fmt in formats):
        raise ValueError("A requested score artifact was not generated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["features", "transcribe", "engrave"])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--part", default="keyboard")
    args = parser.parse_args()
    if args.action == "features":
        features(args.input, args.output)
    elif args.action == "transcribe":
        transcribe(args.input, args.output, args.part)
    else:
        engrave(args.input, args.output)
