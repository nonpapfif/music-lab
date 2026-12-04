"""Regression coverage for the real-song musician package QA reports."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mido
import pytest

from arrangement.allocation import arrange, parts
from arrangement.domain import InstrumentSetup, Record
from arrangement.engine import render_arrangement
from arrangement.nonband_cover import note_events, reduce_into
from arrangement.playability import keyboard_shape, max_keyboard_notes
from arrangement.score.clock import ScoreClock
from arrangement.score.export import cue_sheet, score_xml
from arrangement.score.markings import chord_chart, publish_score_chart
from arrangement.score.performance import sounding_events
from rearrange_studio.workflow import arrange as arrange_variant
from research.package_qa_replay import replay_variant, span_stats, verify_chart
from research.rehearsal_package import copy_arrangement, proposed_cues_with_guide_notice

ROOT = Path(__file__).resolve().parents[1]


def keys_profile(*, synth: bool = True, simplify: bool = True) -> Record:
    profile = json.loads((ROOT / "profiles/band-live.json").read_text())
    player = next(p for p in profile["players"] if p["id"] == "Keys")
    if synth:
        player.update(player["alternates"][0])
    player.update(alternates=[], simplify=simplify)
    return {"name": "One keyboard", "players": [player]}


def phrase(cells: list[list[int]], holds: list[list[int]], level: int = 2) -> Record:
    return {
        "id": "synth",
        "bar": 1,
        "role": "harmony",
        "instrument": "synth",
        "level": level,
        "required": True,
        "cells": cells,
        "continuations": holds,
    }


def source_for(part: Record) -> Record:
    return {"title": "QA excerpt", "tempo": 160, "steps_per_beat": 4, "phrases": [part]}


def check_intervals(source: Record, profile: Record) -> list[Record]:
    rows = arrange(source, profile)
    assert rows[0]["status"] == "assigned"
    player, bars = next(parts(source, profile, rows))
    clock = ScoreClock.from_source(source, len(bars))
    events = sounding_events(player, bars, rows, clock)
    for step in range(sum(map(len, clock.cell_lengths))):
        active = [n.pitch for n in events if n.start <= step < n.stop]
        if active:
            assert max(active) - min(active) <= 36
            assert all(36 <= n <= 84 for n in active)
            assert len(active) <= 6
    return rows


def test_wasure_bar9_sounding_keys_fit_minifreak() -> None:
    # First voicing from the Wasure reproduction, including its held second slice.
    notes = [42, 54, 59, 61, 64, 68, 69, 71, 76, 80]
    part = phrase(
        [notes, notes] + [[] for _ in range(14)], [[], notes] + [[] for _ in range(14)], level=5
    )
    part["difficulty_evidence"] = {"attacks": 10, "attacks_per_second": 4}
    rows = check_intervals(source_for(part), keys_profile())
    assert len(rows[0]["cells"][0]) == 4
    assert rows[0]["cells"][0] == rows[0]["cells"][1]
    assert rows[0]["continuations"][1] == rows[0]["cells"][1]


def test_sleepwalk_bar57_high_attack_over_held_low_note() -> None:
    # Raw synth pitches 33 and 96 fold to 45 and 84 in the saved supplement.
    cells = [[33], [33], [33, 99], [33], [33, 91], [33], [33, 96]] + [[33]] * 7 + [[], []]
    holds = [[33]] * 14 + [[], []]
    rows = check_intervals(source_for(phrase(cells, holds)), keys_profile())
    assert 45 in rows[0]["cells"][0]


def test_span_only_limits_named_setup_and_shared_sounding_cells() -> None:
    cells = [[42, 71, 76, 80]] * 16
    holds: list[list[int]] = [[]] + cells[1:]
    source = source_for(phrase(cells, holds))
    generic = keys_profile(synth=False)
    assert arrange(source, generic)[0]["cells"] == cells
    assert arrange(source, keys_profile(simplify=False))[0]["status"] == "no_capable_player"
    setup = InstrumentSetup.from_record(keys_profile()["players"][0])
    anchor: Record = {
        "cells": [[45]] * 16,
        "continuations": [[]] + [[45]] * 15,
        "technique": [{"hands": [[45], []]} for _ in range(16)],
    }
    layer = phrase(
        [[], [84], [84]] + [[] for _ in range(13)], [[], [], [84]] + [[] for _ in range(13)]
    )
    result = reduce_into(note_events(layer), setup, anchor, 16, 2)
    assert result is not None
    assert result.physical["cells"][1:3] == [[45, 72], [45, 72]]
    assert result.physical["continuations"][2] == [45, 72]
    assert anchor["cells"][2] == [45]


def test_chamber_bar95_requires_a_single_c_to_c_octave_position(tmp_path: Path) -> None:
    # Chamber m.95: a 36-semitone chord is physically impossible on a C-to-C
    # keybed. The declared register allows each pitch alone, not their combination.
    pitches = [47, 54, 83]
    cells = [pitches, pitches] + [[] for _ in range(14)]
    source = source_for(dict(phrase(cells, [[], pitches] + [[] for _ in range(14)]), bar=95))
    generic = keys_profile(synth=False, simplify=False)
    mini = keys_profile(simplify=False)
    assert arrange(source, generic)[0]["cells"] == cells
    assert arrange(source, mini)[0]["status"] == "no_capable_player"
    setup = InstrumentSetup.from_record(mini["players"][0])
    assert keyboard_shape(pitches, setup) is None
    assert keyboard_shape([48, 54, 84], setup) is not None
    assert keyboard_shape([36, 48, 72], setup) is not None
    assert keyboard_shape([35, 48], setup) is None
    assert max_keyboard_notes(pitches, setup.level, setup.max_key_span) == 2
    report = render_arrangement(source, keys_profile(), tmp_path)
    stats = span_stats(tmp_path, report)
    assert stats["xml_slices"] > 0
    assert stats["xml_outside_keybed"] == stats["grid_outside_keybed"] == 0
    played = report["decisions"][0]["cells"]
    assert played[0] == played[1] and len(played[0]) == 2
    assert max(played[0]) <= min(played[0]) // 12 * 12 + 36


def test_kanden_bar5_per_stem_chord_in_score_and_chart(tmp_path: Path) -> None:
    # The first ensemble event is bar 6; a qualifying guitar triad occurs in bar 5, step 12.
    source: Record = {
        "title": "Kanden QA excerpt",
        "tempo": 120,
        "steps_per_beat": 4,
        "key_candidate": "Ab minor",
        "phrases": [dict(phrase([[60]] * 16, [[]] * 16), bar=6)],
        "chord_candidates": [
            {"start": 9.5 + i / 8, "end": 9.625 + i / 8, "symbol": "G#m", "track": "guitar"}
            for i in range(4)
        ],
        "ensemble_chord_candidates": [{"bar": 6, "step": 0, "through_bar": 6, "symbol": "Abm"}],
    }
    # A score-facing chart must use the same tonal spelling and step as the cues.
    chart = chord_chart(source)
    assert "| 5 | 12 | Abm | per-stem |" in chart
    assert "| 6 | 0 | Abm | ensemble |" in chart
    cues = cue_sheet(source, [])
    assert "Bar 5: step 13: Abm (estimate)" in cues
    (tmp_path / "cues.md").write_text(cues)
    chart_path = tmp_path / "chord-chart.md"
    chart_path.write_text(chart)
    assert verify_chart(tmp_path) == 2
    chart_path.write_text(chart.replace("| 5 | 12 | Abm | per-stem |\n", ""))
    with pytest.raises(ValueError, match="Chart and score cues disagree"):
        verify_chart(tmp_path)
    profile = keys_profile(synth=False)
    rows = arrange(source, profile)
    xml = ET.fromstring(
        score_xml(source["title"], 120, list(parts(source, profile, rows)), rows, source)
    )
    harmony = xml.find(".//measure[@number='5']/harmony")
    assert harmony is not None
    assert harmony.findtext("root/root-step") == "A"
    assert harmony.findtext("root/root-alter") == "-1"
    assert harmony.findtext("kind") == "minor"
    assert int(harmony.findtext("offset", "0")) == 3 * int(
        xml.findtext(".//attributes/divisions", "0")
    )


def test_zero_copied_manifest_resolves_original_media_and_preserves_resume(tmp_path: Path) -> None:
    original = tmp_path / "session" / "variant"
    audio = original.parent / "analysis" / "audio"
    audio.mkdir(parents=True)
    original.mkdir()
    for name in ("mix.flac", "stem.flac", "stem.mid"):
        (audio / name).write_bytes(b"evidence")
    source = source_for(phrase([[60]] * 16, [[]] * 16))
    source.update(
        mix_path="../analysis/audio/mix.flac",
        tracks=[{"path": "../analysis/audio/stem.flac", "midi_path": "../analysis/audio/stem.mid"}],
    )
    producer = original / "source.json"
    producer.write_text(json.dumps(source))
    review = original / "review.json"
    review.write_text(json.dumps({"source": source, "decisions": []}))
    delivery = tmp_path / "package" / "arrangement"
    copied = copy_arrangement(original, delivery)
    for name, field in (("stem.flac", "path"), ("stem.mid", "midi_path")):
        assert Path(copied["tracks"][0][field]) == audio / name
    assert Path(copied["mix_path"]) == audio / "mix.flac"
    assert json.loads((delivery / "source.json").read_text()) == copied
    assert json.loads((delivery / "review.json").read_text())["source"] == copied
    assert json.loads(producer.read_text()) == source
    assert json.loads(review.read_text())["source"] == source
    assert (original / source["mix_path"]).resolve().is_file()
    # Re-render the original session using the documented saved-variant workflow.
    state = {
        "source": "variant/source.json",
        "revision": 1,
        "analysis_id": "analysis",
        "arrangements": [],
    }
    resumed = arrange_variant(original.parent, state, keys_profile(synth=False))
    resumed_path = original.parent / resumed["source"]
    resumed_source = json.loads(resumed_path.read_text())
    assert (resumed_path.parent / resumed_source["mix_path"]).resolve() == audio / "mix.flac"
    assert resumed["arrangements"][0]["analysis_id"] == "analysis"
    assert json.loads(producer.read_text()) == source


def test_sleepwalk_intro_machine_guide_notice(tmp_path: Path) -> None:
    # Original proposal rests first while the score and guide enter on MIDI 43 at 0.0.
    part = phrase(
        [[31], [31], [31]] + [[] for _ in range(13)], [[], [], [31]] + [[] for _ in range(13)]
    )
    part["instrument"] = "piano"
    source = source_for(part)
    profile = keys_profile(synth=False)
    report = render_arrangement(source, profile, tmp_path)
    assert report["decisions"][0]["cells"][0] == [43]
    midi = mido.MidiFile(tmp_path / "guide.mid")
    track = next(t for t in midi.tracks if t.name == "Keys")
    tick = 0
    for msg in track:
        tick += msg.time
        if msg.type == "note_on" and msg.velocity:
            assert (tick, msg.note) == (0, 43)
            break
    else:
        raise AssertionError("No sounding guide note")
    assert (tmp_path / "chord-chart.md").read_text() == chord_chart(source)
    proposal = "# Rehearsal cue sheet — band proposal\n\n| Intro | Rest first |\n"
    labeled = proposed_cues_with_guide_notice(proposal)
    assert "represent the machine allocation, not the proposed live arrangement" in labeled
    assert "Follow machine cues when playing along" in labeled
    assert labeled.index("machine allocation") < labeled.index("Rest first")
    assert "Rest first" in labeled
    assert "represent the machine allocation" in (tmp_path / "cues.md").read_text()


@pytest.mark.parametrize("instrument", ["keys", "synth"])
@pytest.mark.parametrize("field", ["model", "equipment"])
@pytest.mark.parametrize("alias", ["MiniFreak", "Arturia MiniFreak"])
def test_declared_minifreak_aliases_are_enforced_and_audited(
    tmp_path: Path, instrument: str, field: str, alias: str
) -> None:
    profile = keys_profile(synth=False)
    player = profile["players"][0]
    player.update(instrument=instrument, range=[36, 84], polyphony=6)
    player[field] = alias
    cells = [[42, 80]] * 16
    part = phrase(cells, [[]] + cells[1:])
    part["instrument"] = instrument
    source = source_for(part)
    report = render_arrangement(source, profile, tmp_path)
    stats = span_stats(tmp_path, report)
    assert stats["xml_slices"] > 0
    assert stats["xml_over_span"] == stats["grid_over_span"] == 0
    assert stats["xml_max_span"] <= 36
    track = next(t for t in mido.MidiFile(tmp_path / "guide.mid").tracks if t.name == "Keys")
    assert len([m for m in track if m.type == "note_on" and m.velocity]) == 1


def test_anonymous_synth_keeps_wider_register(tmp_path: Path) -> None:
    profile = keys_profile(synth=False)
    profile["players"][0].update(instrument="synth", range=[36, 84], polyphony=6)
    cells = [[42, 80]] * 16
    source = source_for(phrase(cells, [[]] + cells[1:]))
    report = render_arrangement(source, profile, tmp_path)
    assert report["decisions"][0]["cells"] == cells
    assert span_stats(tmp_path, report)["xml_slices"] == 0


@pytest.mark.parametrize("alternate", [False, True])
def test_replay_accepts_shifted_register_and_recovers_selected_setup(
    tmp_path: Path, alternate: bool
) -> None:
    profile = keys_profile(synth=False, simplify=False)
    player = profile["players"][0]
    player.update(instrument="synth", model="MiniFreak", range=[48, 96], polyphony=6)
    if alternate:
        # Same visible descriptors, two different registers; only the second can play 88.
        player.update(range=[36, 84], alternates=[{"instrument": "synth", "range": [48, 96]}])
    cells = [[88]] * 16
    source = source_for(phrase(cells, [[]] + cells[1:]))
    variant = tmp_path / "variant"
    report = render_arrangement(source, profile, variant)
    if alternate:
        assert report["decisions"][0]["setup_index"] == 1
    assert report["decisions"][0]["cells"] == cells
    for name, record in (("source", source), ("profile", profile)):
        (variant / f"{name}.json").write_text(json.dumps(record))
    result = replay_variant(variant, tmp_path / "delivery")
    assert result["after"]["xml_slices"] > 0
    assert result["after"]["xml_outside_declared_range"] == 0
    assert result["after"]["grid_outside_declared_range"] == 0
    assert result["after"]["xml_max_span"] == 0


def test_group_publishers_use_the_canonical_score_chart(tmp_path: Path) -> None:
    # Group A Kanden and Group B The Moment have score events absent in the ensemble list.
    variant = tmp_path / "producer"
    variant.mkdir()
    source = source_for(phrase([[60]] * 16, [[]] * 16))
    source["chords"] = [{"bar": 1, "step": 12, "symbol": "Abm"}]
    source["ensemble_chord_candidates"] = []
    (variant / "source.json").write_text(json.dumps(source))
    chart = chord_chart(source)
    canonical = variant / "chord-chart.md"
    canonical.write_text(chart)
    # Both external delivery paths use this API; a canonical file takes precedence.
    for group in ("a", "b"):
        destination = tmp_path / f"group-{group}.md"
        publish_score_chart(variant, destination)
        assert destination.read_bytes() == canonical.read_bytes()
        assert "| 1 | 12 | Abm |" in destination.read_text()
    canonical.unlink()
    publish_score_chart(variant, tmp_path / "legacy.md")
    assert (tmp_path / "legacy.md").read_text() == chart
