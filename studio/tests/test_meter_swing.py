"""Declared meter/swing must survive the recording, session and score adapters."""

import json
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

import mido
import numpy as np
import pytest
import soundfile as sf
from pypdf import PdfReader

from acoustic.clock_features import RATE
from acoustic.meter_map import validate_meter_map
from acoustic.note_grid import NearestNoteGrid
from acoustic.note_model import NoteSpan
from acoustic.rhythm import recording_grid
from acoustic.transcription import GridTranscriber
from arrangement.score.clock import ScoreClock
from arrangement.score.notation import score_xml
from arrangement.score.playback import midi
from rearrange_studio.service import AnalysisOptions, ArrangementRequest, Recording, StudioService
from rearrange_studio.workflow import presets, reviewed_source
from recording_timeline.bundle import prepare
from stem_analysis import inspect_timeline
from stem_transcription import grid

CHANGES = [{"measure": 2, "beats": 7}, {"measure": 3, "beats": 8}, {"measure": 4, "beats": 4}]


@pytest.mark.parametrize("steps", [2, 4])
def test_swing_cells_quantize_note_spans_and_keep_quarter_beats(steps: int) -> None:
    beats = [i * 0.5 for i in range(23)]
    audio = np.zeros(round(11.5 * RATE))
    mapping = {"changes": CHANGES, "beat_times": beats, "swing": 2 / 3}
    tempo, _, method, downbeat, bars = recording_grid(audio, None, 4, None, steps, mapping)
    assert (tempo, method, downbeat["seconds"]) == (120, "user", 0)
    assert [b["beats_per_bar"] for b in bars] == [4, 7, 8, 4]
    assert [b["start"] for b in bars] == [0, 2, 5.5, 9.5]
    assert [len(b["cell_starts"]) for b in bars] == [n * steps for n in (4, 7, 8, 4)]
    assert bars[1]["cell_starts"][steps // 2] == pytest.approx(2 + 1 / 3)
    source = {"tempo": tempo, "steps_per_beat": steps, "timeline": bars}
    clock = ScoreClock.from_source(source, 4)
    assert clock.seconds_per_bar == pytest.approx([2, 3.5, 4, 2])
    span = NoteSpan(60, 2 + 1 / 3, 2.5, 1.0)
    model = NearestNoteGrid([t for b in bars for t in b["cell_starts"]], bars[-1]["end"], [span])
    assert model.cells[bars[1]["cell_starts"][steps // 2]].attacks == {60}
    assert model.cells[2.5].scores == {}


def test_model_offbeat_survives_written_eighth_and_midi_playback() -> None:
    audio = np.zeros(2 * RATE)
    _, _, _, _, bars = recording_grid(
        audio, 120, 4, 0, 2, {"beat_times": [0, 0.5, 1, 1.5], "swing": 2 / 3}
    )

    class FixedNotes:
        def predict(self, x: np.ndarray) -> list[NoteSpan]:
            return [NoteSpan(57, 1 / 3, 0.5, 1.0)]

    result = GridTranscriber(FixedNotes()).transcribe("guitar", "user_supplied", audio, bars, 4, 2)
    phrase = result["phrases"][0]
    assert phrase["cells"][:3] == [[], [57], []]
    assert [event["start"] for event in result["events"]] == [0.3333]
    source = {
        "title": "Offbeat",
        "tempo": 120,
        "timeline": bars,
        "steps_per_beat": 2,
        "phrases": [phrase],
    }
    tracks = [({"id": "Guitar", "instrument": "guitar"}, [phrase["cells"]])]
    xml = ET.fromstring(score_xml("Offbeat", 120, tracks, [], source))
    pitched = xml.find(".//note[pitch]")
    assert pitched is not None
    assert pitched.findtext("type") == "eighth"
    assert pitched.findtext("duration") == "4800"
    guide = mido.MidiFile(file=BytesIO(midi(120, tracks, source=source)))
    elapsed = 0.0
    times = []
    for message in guide:
        elapsed += message.time
        if message.type in {"note_on", "note_off"}:
            times.append(elapsed)
    assert times == pytest.approx([1 / 3, 0.5], abs=1e-6)


@pytest.mark.parametrize(
    "mapping",
    [
        {"changes": [{"measure": 0, "beats": 4}]},
        {"changes": [{"measure": 2, "beats": 7}, {"measure": 2, "beats": 4}]},
        {"changes": [{"measure": 2, "beats": True}]},
        {"beat_times": [0, 1, 1]},
        {"beat_times": [0, float("nan")]},
        {"swing": 0.9},
        {"unknown": True},
    ],
)
def test_invalid_map_rejected(mapping: dict) -> None:
    with pytest.raises(ValueError):
        validate_meter_map(mapping, 4)


def test_map_rejects_truncation_conflicting_clock_and_single_step() -> None:
    x = np.zeros(RATE * 6)
    with pytest.raises(ValueError, match="cover the recording"):
        recording_grid(x, 120, 4, 0, 2, {"beat_times": [0, 0.5]})
    with pytest.raises(ValueError, match="agree"):
        recording_grid(x, 120, 4, 1, 2, {"beat_times": [0, 0.5]})
    with pytest.raises(ValueError, match="requires"):
        validate_meter_map({"swing": 2 / 3}, 1)
    with pytest.raises(ValueError, match="beyond"):
        recording_grid(x, 120, 4, 0, 2, {"changes": [{"measure": 99, "beats": 7}]})


def test_declared_terminal_ritardando_closes_at_audio_end() -> None:
    # Median period is 500 ms, but the last two quarters slow to 1.2 and 1.3 s.
    audio = np.zeros(round(4.5 * RATE))
    beats = [0, 0.5, 1, 1.5, 2, 3.2]
    _, _, _, _, bars = recording_grid(audio, None, 3, None, 2, {"beat_times": beats})
    assert [t for bar in bars for t in bar["beats"]] == beats
    assert bars[-1]["cell_starts"] == pytest.approx([1.5, 1.75, 2, 2.6, 3.2, 3.85])
    assert bars[-1]["end"] == pytest.approx(4.5)


def test_unfolded_repeat_schedule_places_odd_passage_at_recorded_candidate() -> None:
    beats = 60 / 124
    audio = np.zeros(round(340.25 * RATE))
    _, _, _, _, bars = recording_grid(
        audio,
        124,
        4,
        0.756,
        4,
        {
            "changes": [
                {"measure": 81 + 32, "beats": 7},
                {"measure": 88 + 32, "beats": 8},
                {"measure": 89 + 32, "beats": 4},
            ],
            "swing": 2 / 3,
        },
    )
    changes = [
        (bar["bar"], bar["beats_per_bar"], bar["start"])
        for i, bar in enumerate(bars)
        if i and bar["beats_per_bar"] != bars[i - 1]["beats_per_bar"]
    ]
    assert [(bar, meter) for bar, meter, _ in changes] == [(114, 7), (121, 8), (122, 4)]
    assert [t for _, _, t in changes] == pytest.approx(
        [0.756 + p * beats for p in (448, 497, 505)], abs=1e-8
    )
    # Separate retained drum transient measurements do not prove beat one but
    # independently reject the previous 62-second-early passage.
    assert all(
        abs(t - onset) < 0.05 for (_, _, t), onset in zip(changes, (217.496, 241.200, 245.066))
    )


@pytest.mark.parametrize("count", [7, 8])
def test_beat_only_onsets_are_metrical_ticks_and_physical_seconds(count: int) -> None:
    beats = [0, 0.5, 1, 1.5, 2, 2.6, 3.2, 3.8][:count]
    audio = np.zeros(round((beats[-1] + 0.6) * RATE))
    _, _, _, _, bars = recording_grid(audio, 120, 4, 0, 2, {"beat_times": beats})
    source = {"tempo": 120, "steps_per_beat": 2, "timeline": bars}
    tracks = [
        ({"id": "Guitar", "instrument": "guitar"}, [[[57], []] * len(bar["beats"]) for bar in bars])
    ]
    song = mido.MidiFile(file=BytesIO(midi(120, tracks, source=source)))
    tick = 0
    onsets = []
    for message in song.tracks[0]:
        tick += message.time
        if message.type == "note_on":
            onsets.append(tick / song.ticks_per_beat)
    assert onsets == list(range(count))
    assert tick == count * song.ticks_per_beat
    seconds = 0.0
    elapsed = []
    for message in song:
        seconds += message.time
        if message.type == "note_on":
            elapsed.append(seconds)
    assert elapsed == pytest.approx(beats, abs=1e-6)
    assert song.length == pytest.approx(beats[-1] + 0.6, abs=1e-6)
    xml = ET.fromstring(score_xml("Rubato", 120, tracks, [], source))
    last = xml.findall("part/measure")[-1]
    assert sum(int(n.findtext("duration", "0")) for n in last.findall("note")) == (
        (count - 4) * 9600
    )
    assert (last.get("implicit") == "yes") == (count == 7)


@pytest.mark.parametrize("prepared, redundant", [(False, False), (True, False), (False, True)])
def test_declared_beat_only_midi_keeps_quarters_after_reopen(
    tmp_path: Path, prepared: bool, redundant: bool
) -> None:
    audio = tmp_path / "rubato.wav"
    beats = [0, 0.5, 1, 1.5, 2, 2.6, 3.2, 3.8]
    samples = np.zeros(round(4.4 * RATE))
    for t in beats:
        pulse = 0.3 * np.sin(np.arange(round(0.22 * RATE)) * 2 * np.pi * 220 / RATE)
        start = round(t * RATE)
        samples[start : start + len(pulse)] = pulse
    sf.write(audio, samples, RATE)
    mapping: dict = {"beat_times": beats}
    if redundant:
        mapping["changes"] = [{"measure": 1, "beats": 4}]
    reference = None
    if prepared:
        dest = tmp_path / "recording"
        data = prepare(dest, title="Rubato", original=audio, bpm=120, steps=2, meter_map=mapping)
        reference = {
            k: data[k] for k in ("title", "timeline", "audio", "recording_id", "timeline_revision")
        }
        audio = dest / "audio.flac"
    library = tmp_path / "library"
    service = StudioService(library)
    try:
        with audio.open("rb") as mix, audio.open("rb") as guitar:
            job = service.import_audio(
                Recording(audio.name, mix),
                [("guitar", Recording(audio.name, guitar))],
                AnalysisOptions(
                    "dsp",
                    bpm=120,
                    steps_per_beat=2,
                    prepared_reference=reference,
                    meter_map=None if prepared else mapping,
                ),
            )
        job.future.result(timeout=60)
        state = service.detail(job.key)
        assert state["status"] == "ready", state.get("error")
    finally:
        service.jobs.close()
    reopened = StudioService(library)
    try:
        state = reopened.detail(job.key)
        assert state["meter_map"] == mapping
        assert all(b["beat_clock"] == "declared" for b in state["document"]["timeline"])
        # The saved declaration is retained when a prepared or raw grid is changed.
        reopened.reanalyze(
            job.key, state["revision"], AnalysisOptions("dsp", bpm=120, steps_per_beat=4)
        ).future.result(timeout=60)
        state = reopened.detail(job.key)
        assert state["status"] == "ready", state.get("error")
        assert all(b["beat_clock"] == "declared" for b in state["document"]["timeline"])
        reopened.render(
            job.key, ArrangementRequest(state["revision"], presets()["two-guitars"], [])
        ).future.result(timeout=120)
        final = reopened.detail(job.key)
        assert final["status"] == "ready", final.get("error")
        path = reopened.repo.folder(job.key) / final["arrangements"][-1]["id"]
        song = mido.MidiFile(path / "guide.mid")
        ticks = 0
        tempos = []
        for message in song.tracks[0]:
            ticks += message.time
            if message.type == "set_tempo":
                tempos.append((ticks / song.ticks_per_beat, message.tempo))
        assert tempos == [(0, 500000), (4, 600000)]
        assert ticks == 8 * song.ticks_per_beat
        assert song.length == pytest.approx(4.4, abs=1e-6)
    finally:
        reopened.jobs.close()


def test_pickup_does_not_consume_a_declared_measure() -> None:
    x = np.zeros(round(6.25 * RATE))
    beats = [0.75 + 0.5 * i for i in range(11)]
    _, _, _, _, bars = recording_grid(
        x,
        120,
        4,
        0.75,
        4,
        {
            "changes": [{"measure": 1, "beats": 7}, {"measure": 2, "beats": 4}],
            "beat_times": beats,
            "swing": 2 / 3,
        },
    )
    assert [b["beats_per_bar"] for b in bars] == [7, 7, 4]
    assert [b["start"] for b in bars] == [0, 0.75, 4.25]
    assert bars[0]["kind"] != "measure"
    assert bars[1]["kind"] == "measure"
    for b in bars:
        assert b["cell_starts"][0] == b["start"]
        assert all(a < z for a, z in zip(b["cell_starts"], [*b["cell_starts"][1:], b["end"]]))


def tone(path: Path) -> dict:
    t = np.arange(round(11.5 * RATE)) / RATE
    sf.write(path, 0.15 * np.sin(2 * np.pi * 220 * t), RATE)
    return {"changes": CHANGES, "beat_times": [i * 0.5 for i in range(23)], "swing": 2 / 3}


def test_prepared_clock_manifest_roundtrip(tmp_path: Path) -> None:
    audio = tmp_path / "tone.wav"
    mapping = tone(audio)
    dest = tmp_path / "recording"
    doc = prepare(dest, title="Declared meter", original=audio, meter_map=mapping, steps=4)
    checked = inspect_timeline(dest / "manifest.json")
    timeline = checked["timeline"]
    assert timeline == doc["timeline"]
    bars, meter, steps = grid(timeline, checked["audio"]["duration_seconds"])
    assert (meter, steps) == (4, 4)
    assert [len(b["cell_starts"]) for b in bars] == [16, 28, 32, 16]
    service = StudioService(tmp_path / "prepared-library")
    try:
        with (dest / "audio.flac").open("rb") as mix:
            reference = {
                k: checked[k]
                for k in ("title", "timeline", "audio", "recording_id", "timeline_revision")
            }
            job = service.import_audio(
                Recording("audio.flac", mix),
                [],
                AnalysisOptions("dsp", bpm=120, first_downbeat=0, prepared_reference=reference),
            )
        job.future.result(timeout=60)
        state = service.detail(job.key)
        assert state["status"] == "ready", state.get("error")
        assert state["meter_map"] == mapping
        assert state["document"]["timeline"] == bars
        service.reanalyze(
            job.key,
            state["revision"],
            AnalysisOptions("dsp", bpm=120, first_downbeat=0, steps_per_beat=2),
        ).future.result(timeout=60)
        changed = service.detail(job.key)
        assert changed["status"] == "ready", changed.get("error")
        assert changed["prepared_reference"] is None
        assert changed["meter_map"] == mapping
        assert [len(b["cell_starts"]) for b in changed["document"]["timeline"]] == [8, 14, 16, 8]
    finally:
        service.jobs.close()


def test_studio_session_reanalysis_edits_and_exports(tmp_path: Path) -> None:
    audio = tmp_path / "tone.wav"
    mapping = tone(audio)
    service = StudioService(tmp_path / "library")
    try:
        with audio.open("rb") as mix, audio.open("rb") as guitar:
            job = service.import_audio(
                Recording(audio.name, mix),
                [("guitar", Recording(audio.name, guitar))],
                AnalysisOptions("dsp", steps_per_beat=2, meter_map=mapping),
            )
        job.future.result(timeout=60)
        state = service.detail(job.key)
        assert state["status"] == "ready", state.get("error")
        assert state["meter_map"] == mapping
        doc = state["document"]
        assert [len(p["cells"]) for p in doc["phrases"]] == [8, 14, 16, 8]
        first_path = service.repo.folder(job.key) / state["source"]
        first_bytes = first_path.read_bytes()
        service.reanalyze(
            job.key,
            state["revision"],
            AnalysisOptions("dsp", steps_per_beat=4),
        ).future.result(timeout=60)
        state = service.detail(job.key)
        assert state["status"] == "ready", state.get("error")
        assert state["meter_map"] == mapping
        assert state["document"]["timeline"][1]["beats_per_bar"] == 7
        assert first_path.read_bytes() == first_bytes
        phrase = state["document"]["phrases"][1]
        edit = {
            "id": phrase["id"],
            "bar": 2,
            "cells": [[57]] + [[] for _ in range(27)],
            "required": False,
        }
        updated = reviewed_source(service.repo.folder(job.key), state, [edit])
        assert updated["phrases"][1]["cells"] == edit["cells"]
        with pytest.raises(ValueError, match="valid MIDI pitches"):
            reviewed_source(service.repo.folder(job.key), state, [dict(edit, cells=[[]] * 16)])
        job_render = service.render(
            job.key, ArrangementRequest(state["revision"], presets()["two-guitars"], [])
        )
        job_render.future.result(timeout=120)
        rendered = service.detail(job.key)
        assert rendered["status"] == "ready", rendered.get("error")
        path = service.repo.folder(job.key) / rendered["arrangements"][-1]["id"]
        for file in [path / "score.musicxml", path / "parts/P2.tab.musicxml"]:
            score = ET.parse(file)
            for part in score.findall("part"):
                assert [
                    int(m.findtext("attributes/time/beats", "0")) for m in part.findall("measure")
                ] == [4, 7, 8, 4]
                assert "Swing eighths" in part.findtext(".//direction-type/words", "")
                for m, n in zip(part.findall("measure"), (4, 7, 8, 4)):
                    # Grand staff has two voices; check the span of each voice separately.
                    total = 0
                    for element in m:
                        if element.tag == "backup":
                            assert total == n * 9600
                            total -= int(element.findtext("duration", "0"))
                        elif element.tag == "note" and element.find("chord") is None:
                            total += int(element.findtext("duration", "0"))
                    assert total == n * 9600
        tab_text = "\n".join(
            page.extract_text() for page in PdfReader(path / "parts/P2.tab.pdf").pages
        )
        assert all(word in tab_text for word in ("Swing eighths (2:1)", "7/4", "8/4", "4/4"))
        assert PdfReader(path / "score.pdf").pages
        song = mido.MidiFile(file=BytesIO((path / "guide.mid").read_bytes()))
        time = 0
        signatures = []
        for message in song.tracks[0]:
            time += message.time
            if message.type == "time_signature":
                signatures.append((time / song.ticks_per_beat, message.numerator))
        assert signatures == [(0, 4), (4, 7), (11, 8), (19, 4)]
        assert song.length == pytest.approx(11.5, abs=1e-4)
        assert sf.info(path / "guide.wav").duration == pytest.approx(11.5, abs=1 / RATE)
        # An explicit empty map clears the saved declaration, while omission above retains it.
        service.reanalyze(
            job.key,
            rendered["revision"],
            AnalysisOptions("dsp", bpm=120, first_downbeat=0, meter_map={}),
        ).future.result(timeout=60)
        reset = service.detail(job.key)
        assert reset["status"] == "ready", reset.get("error")
        assert reset["meter_map"] == {}
        assert all("beats_per_bar" not in b for b in reset["document"]["timeline"])
        assert all("swing" not in b for b in reset["document"]["timeline"])
        assert json.loads(first_bytes) == doc
    finally:
        service.jobs.close()
