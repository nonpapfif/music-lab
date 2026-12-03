from pathlib import Path

import mido

from acoustic.note_model import NoteSpan
from acoustic.quality_fixture import Attack
from research.score_loss import midi_attacks, playability_probe, row_attacks, summary
from research.score_loss_ground_truth import attack_groups, fidelity


def test_score_loss_metric_keeps_note_count_distinct_from_attack_count(tmp_path: Path) -> None:
    song = mido.MidiFile(type=0, ticks_per_beat=100)
    track = mido.MidiTrack()
    song.tracks.append(track)
    track.append(mido.MetaMessage("track_name", name="Guitar"))
    track.append(mido.MetaMessage("set_tempo", tempo=500000))
    track.append(mido.Message("note_on", note=60, velocity=80))
    track.append(mido.Message("note_on", note=64, velocity=80))
    track.append(mido.Message("note_off", note=60, time=100))
    track.append(mido.Message("note_off", note=64))
    track.append(mido.MetaMessage("set_tempo", tempo=1000000))
    track.append(mido.Message("note_on", note=60, velocity=80, time=50))
    track.append(mido.Message("note_off", note=60, time=50))
    path = tmp_path / "fixture.mid"
    song.save(path)
    result = midi_attacks(path)["Guitar"]
    assert result == [Attack(60, 0), Attack(64, 0), Attack(60, 1)]
    metrics = summary(result, [0.03, 1.07], result)
    assert metrics["notes"] == 3
    assert metrics["attacks"] == 2
    assert metrics["stem_attacks_found"] == 1
    assert metrics["raw_pitch_onset"]["matches"] == 3


def test_empty_estimates_do_not_claim_stem_attacks() -> None:
    result = summary([], [0.2], [Attack(60, 0.2)])
    assert result["stem_attacks_found"] == 0
    assert result["raw_pitch_onset"]["matches"] == 0


def test_ground_truth_diagnostics_separate_rhythm_voicing_register_and_duration() -> None:
    reference = [
        NoteSpan(60, 0.0, 0.4, 1.0),
        NoteSpan(64, 0.04, 0.4, 1.0),
        NoteSpan(67, 0.08, 0.4, 1.0),
    ]
    prediction = [
        NoteSpan(72, 0.0, 0.4, 1.0),
        NoteSpan(64, 0.04, 0.1, 1.0),
        NoteSpan(67, 0.08, 0.4, 1.0),
    ]
    assert [len(g) for g in attack_groups(reference)] == [2, 1]
    result = fidelity(reference, prediction)
    assert result["pitch_onset"]["matches"] == 2
    assert result["pitch_onset_offset"]["matches"] == 1
    assert result["pitch_class_onset"]["matches"] == 3
    assert result["attack_group_onset"]["f1"] == 1
    assert result["matched_chord_pitch_class_jaccard"] == 1
    assert result["matched_pitch_class_register_mae"] == 4


def test_register_diagnostic_does_not_reuse_predicted_pitch() -> None:
    reference = [NoteSpan(60, 0, 0.4, 1), NoteSpan(72, 0, 0.4, 1)]
    prediction = [NoteSpan(60, 0, 0.4, 1)]
    result = fidelity(reference, prediction)
    assert result["matched_register_samples"] == 1
    assert result["matched_pitch_class_register_mae"] == 0


def test_range_probe_counts_octave_collision_separately_from_skill() -> None:
    from arrangement.allocation import arrange

    phrase = {
        "id": "high",
        "bar": 1,
        "instrument": "guitar",
        "role": "pulse",
        "level": 2,
        "required": True,
        "cells": [[85, 97], [], [], []],
        "continuations": [[], [], [], []],
    }
    source = {
        "title": "Octave collision",
        "tempo": 120,
        "steps_per_beat": 1,
        "phrases": [phrase],
        "timeline": [{"bar": 1, "start": 0, "end": 2, "cell_starts": [0, 0.5, 1, 1.5]}],
    }
    profile = {
        "name": "Guitar",
        "players": [
            {
                "id": "Guitar",
                "instrument": "guitar",
                "roles": ["pulse"],
                "range": [40, 85],
                "polyphony": 5,
                "level": 3,
                "simplify": True,
            }
        ],
    }
    chosen = arrange(source, profile)
    folded, neutral, outside = playability_probe(source, profile, chosen)
    assert outside == 1
    assert row_attacks(folded, source) == row_attacks(neutral, source) == [Attack(85, 0)]
