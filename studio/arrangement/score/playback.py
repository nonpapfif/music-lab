"""Aligned MIDI and synthesized rehearsal audio from the realized score."""

import io
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import mido
import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from acoustic.midi_events import append_timed
from arrangement.domain import PROGRAM, Record
from arrangement.score.clock import ScoreClock
from arrangement.score.live_effects import EffectCue, add_player_effects
from arrangement.score.performance import Tracks, sounding_events

SAMPLE_RATE = 22050


def instruments(decisions: list[Record]) -> dict[tuple[str, int], str]:
    return {
        (row["player"], row["bar"]): row["instrument"]
        for row in decisions
        if row["status"] == "assigned"
    }


def midi(
    tempo: float,
    tracks: Tracks,
    decisions: list[Record] | None = None,
    source: Record | None = None,
) -> bytes:
    clock = ScoreClock.from_source(source or {"tempo": tempo}, len(tracks[0][1]))
    ticks = 9600 if source and source.get("timeline") else 96
    tempo_us = round(60_000_000 / tempo)
    boundaries = [0]
    elapsed = 0.0
    mapped = bool(
        source
        and any(
            "beats_per_bar" in bar or "swing" in bar or bar.get("beat_clock") == "declared"
            for bar in source.get("timeline", [])
        )
    )
    tempo_changes: list[tuple[int, int]] = []
    meter_changes: list[tuple[int, int]] = []
    last_tempo = None
    for index, lengths in enumerate(clock.cell_lengths):
        meter = clock.meter(index)
        if index and meter != clock.meter(index - 1):
            meter_changes.append((len(boundaries) - 1, meter))
        # An authored incomplete measure still consists of complete declared beats.
        partial = len(lengths) < meter * clock.steps and not clock.declared(index)
        partial_time = 0.0
        bar_start = boundaries[-1]
        for cell, duration in enumerate(lengths):
            if mapped:
                us = tempo_us if partial else clock.microseconds_per_beat(index, cell)
                if us != last_tempo:
                    tempo_changes.append((len(boundaries) - 1, us))
                    last_tempo = us
                if partial:
                    partial_time += duration
                    boundaries.append(
                        max(
                            boundaries[-1] + 1,
                            bar_start + round(partial_time * ticks * 1_000_000 / tempo_us),
                        )
                    )
                else:
                    boundaries.append(boundaries[-1] + ticks // clock.steps)
            else:
                elapsed += duration
                boundaries.append(round(elapsed * ticks * 1_000_000 / tempo_us))
    song = mido.MidiFile(type=1, ticks_per_beat=ticks)
    melodic_channels = [*range(9), *range(10, 16)]
    pitched_counts: dict[int, int] = {}
    drum_ports: set[int] = set()
    for index, (player, bars) in enumerate(tracks):
        sounds = {
            player["instrument"],
            *(alt["instrument"] for alt in player.get("alternates", [])),
        }
        pitched = bool(sounds - {"drums"})
        drums = "drums" in sounds
        port = 0
        while (drums and port in drum_ports) or (pitched and pitched_counts.get(port, 0) >= 15):
            port += 1
        channel = melodic_channels[pitched_counts.get(port, 0)] if pitched else 9
        if pitched:
            pitched_counts[port] = pitched_counts.get(port, 0) + 1
        if drums:
            drum_ports.add(port)
        track = mido.MidiTrack()
        song.tracks.append(track)
        track.append(mido.MetaMessage("track_name", name=player["id"]))
        if port:
            track.append(mido.MetaMessage("midi_port", port=port))
        if index == 0:
            track.append(
                mido.MetaMessage("time_signature", numerator=clock.meter(0), denominator=4)
            )
        scheduled: list[tuple[int, int, Any]] = []
        events = sounding_events(player, bars, decisions or [], clock)
        previous = None
        for event in events:
            ch = 9 if event.instrument == "drums" else channel
            if event.instrument != previous and event.instrument != "drums":
                scheduled.append(
                    (
                        event.start,
                        1,
                        mido.Message(
                            "program_change", channel=ch, program=PROGRAM[event.instrument]
                        ),
                    )
                )
            previous = event.instrument
            scheduled.extend(
                [
                    (
                        event.start,
                        3,
                        mido.Message("note_on", channel=ch, note=event.pitch, velocity=80),
                    ),
                    (
                        event.stop,
                        0,
                        mido.Message("note_off", channel=ch, note=event.pitch, velocity=0),
                    ),
                ]
            )
        if index == 0:
            scheduled.extend(
                (step, 1, mido.MetaMessage("time_signature", numerator=meter, denominator=4))
                for step, meter in meter_changes
            )
            if mapped:
                scheduled.extend(
                    (step, 2, mido.MetaMessage("set_tempo", tempo=us)) for step, us in tempo_changes
                )
            else:
                scheduled.append((0, 2, mido.MetaMessage("set_tempo", tempo=tempo_us)))
        scheduled.append((len(boundaries) - 1, 4, mido.MetaMessage("end_of_track")))
        append_timed(
            track,
            (
                (boundaries[step], msg)
                for step, _, msg in sorted(scheduled, key=lambda item: item[:2])
            ),
        )
    stream = io.BytesIO()
    song.charset = "utf-8"
    song.save(file=stream)
    return stream.getvalue()


def tone(note: int, size: int, instrument: str) -> NDArray[np.float64]:
    t = np.arange(size, dtype=np.float64) / SAMPLE_RATE
    hz = 440 * 2 ** ((note - 69) / 12)
    if instrument == "drums":
        if note in (35, 36):
            signal = np.sin(2 * np.pi * (48 * t + 6 * (1 - np.exp(-30 * t))))
        else:
            noise = np.random.default_rng(note).standard_normal(size)
            signal = np.diff(noise, prepend=0) * 0.28 if note >= 42 else noise * 0.6
        return signal * np.exp(-t * (18 if note >= 42 else 12))
    harmonics = {
        "bass": [1, 0.34, 0.12],
        "synth": [1, 0.45, 0.3, 0.15],
        "vocals": [1, 0.15, 0.32],
        "keys": [1, 0.42, 0.16],
        "guitar": [1, 0.6, 0.25, 0.09],
    }
    signal = np.zeros(size)
    for harmonic, weight in enumerate(harmonics[instrument], 1):
        if hz * harmonic < SAMPLE_RATE / 2:
            signal += weight * np.sin(2 * np.pi * hz * harmonic * t)
    attack = 0.035 if instrument == "vocals" else 0.008
    release = np.minimum(1.0, (size / SAMPLE_RATE - t) / 0.028)
    decay = {"guitar": 4, "keys": 2.2, "bass": 2.6}.get(instrument, 0.6)
    return signal * np.minimum(1.0, t / attack) * np.exp(-t * decay) * release


def write_guides(
    destination: Path,
    clock: ScoreClock,
    tracks: Tracks,
    decisions: list[Record],
    cues: list[EffectCue],
) -> list[Record]:
    """Render each physical performer's sound once and mix all deliverables at one gain."""
    times = [0.0]
    for lengths in clock.cell_lengths:
        for duration in lengths:
            times.append(times[-1] + duration)
    samples = [round(t * SAMPLE_RATE) for t in times]
    active: dict[str, list[EffectCue]] = {}
    for cue in cues:
        if cue.device:
            active.setdefault(cue.player, []).append(cue)
    bar_boundaries = [0]
    steps = 0
    for bar in clock.cell_lengths:
        steps += len(bar)
        bar_boundaries.append(samples[steps])
    grouped: dict[str, Tracks] = {}
    for player, bars in tracks:
        grouped.setdefault(player.get("owner") or player["id"], []).append((player, bars))
    practice = destination.parent / "practice"
    practice.mkdir(exist_ok=True)
    files = []
    with TemporaryDirectory(dir=destination.parent) as work:
        paths = []
        mix = np.memmap(Path(work) / "mix.raw", dtype=np.float32, mode="w+", shape=samples[-1])
        delta = (
            np.memmap(Path(work) / "effects.raw", dtype=np.float32, mode="w+", shape=samples[-1])
            if active
            else None
        )
        for number, (owner, selected) in enumerate(grouped.items(), 1):
            path = Path(work) / f"{number}.raw"
            stem = np.memmap(path, dtype=np.float32, mode="w+", shape=samples[-1])
            for player, bars in selected:
                player_cues = active.get(player["id"], [])
                individual = (
                    np.memmap(
                        Path(work) / "part.raw", dtype=np.float32, mode="w+", shape=samples[-1]
                    )
                    if player_cues
                    else stem
                )
                for event in sounding_events(player, bars, decisions, clock):
                    a, b = samples[event.start], samples[event.stop]
                    individual[a:b] += tone(event.pitch, b - a, event.instrument)
                if player_cues and delta is not None:
                    add_player_effects(individual, delta, player_cues, bar_boundaries, SAMPLE_RATE)
                    stem += individual
                    del individual
            mix += stem
            paths.append(path)
            files.append(
                {
                    "player": owner,
                    "guide": f"practice/P{number}-guide.flac",
                    "minus_one": f"practice/P{number}-minus-one.flac",
                }
            )
        # The absolute sum bounds every mix-minus as well as the full mix.
        ceiling = 1.0
        stems = [np.memmap(p, dtype=np.float32, mode="r", shape=samples[-1]) for p in paths]
        for a in range(0, len(mix), SAMPLE_RATE):
            block = slice(a, a + SAMPLE_RATE)
            peak_bound = np.zeros_like(mix[block])
            for stem in stems:
                peak_bound += np.abs(stem[block])
            ceiling = max(ceiling, float(np.max(np.asarray(peak_bound))))
        gain = 0.92 / ceiling
        with wave.open(str(destination), "wb") as guide:
            guide.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            for a in range(0, len(mix), SAMPLE_RATE):
                guide.writeframesraw(
                    np.rint(mix[a : a + SAMPLE_RATE] * gain * 32767).astype("<i2").tobytes()
                )
        audition = destination.with_name("guide-effects.wav")
        if delta is not None:
            with wave.open(str(audition), "wb") as wet:
                wet.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                for a in range(0, len(mix), SAMPLE_RATE):
                    block = slice(a, a + SAMPLE_RATE)
                    level = np.clip((mix[block] + delta[block]) * gain, -0.97, 0.97)
                    wet.writeframesraw(np.rint(level * 32767).astype("<i2").tobytes())
        elif audition.exists():
            audition.unlink()
        for row, stem in zip(files, stems):
            with (
                sf.SoundFile(
                    destination.parent / row["guide"], "w", SAMPLE_RATE, 1, subtype="PCM_16"
                ) as solo,
                sf.SoundFile(
                    destination.parent / row["minus_one"], "w", SAMPLE_RATE, 1, subtype="PCM_16"
                ) as backing,
            ):
                for a in range(0, len(mix), SAMPLE_RATE):
                    block = slice(a, a + SAMPLE_RATE)
                    solo.write(np.rint(stem[block] * gain * 32767).astype(np.int16))
                    backing.write(
                        np.rint((mix[block] - stem[block]) * gain * 32767).astype(np.int16)
                    )
    return files
