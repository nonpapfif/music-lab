from pathlib import Path

from research.guitar_event_data import egipt_label, oslo_duplicates
from research.guitar_event_score import count_marks


def test_clip_name_and_duplicate_manifest(tmp_path: Path) -> None:
    assert egipt_label(Path("HB-couple_bend-up-wholetone_07-56_6s_DI.wav")) == {
        "category": "bend",
        "subtype": "bend-up-wholetone",
        "string": 6,
    }
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "participant,take,duplicate_of,flags\np23,bending_soft_70,p27/bending_soft_70,duplicate\np27,bending_soft_70,,\n"
    )
    assert oslo_duplicates(manifest) == {"p23__bending_soft_70"}


def test_window_requires_b3_half_and_counts_duplicate_marks() -> None:
    item = {"beats": [0.8586 * i for i in range(160)], "task": "bending_soft_70", "seconds": 137}
    marks = [
        {"pitch": 59, "start": 14.0, "kinds": ["bend"], "label": "Bend 1/2"},
        {"pitch": 59, "start": 15.0, "kinds": ["bend"], "label": "Bend 1/2"},
        {"pitch": 60, "start": 35.0, "kinds": ["bend"], "label": "Bend 1/2"},
    ]
    assert count_marks(item, marks, "bend", 0.05) == {"tp": 1, "fp": 2, "fn": 5, "seconds": 137}


def test_research_bend_reaches_actual_tab_with_default_closed() -> None:
    import json

    from acoustic.guitar_event_model import EVENT_METHOD
    from acoustic.guitar_techniques import project
    from acoustic.note_model import NoteSpan
    from research.guitar_event_score import render

    profile = json.loads((Path(__file__).parents[1] / "profiles/band-live.json").read_text())
    timeline = [
        {
            "bar": 1,
            "start": 0.0,
            "end": 2.0,
            "beats": [0.0, 0.5, 1.0, 1.5],
            "cell_starts": [0.0, 0.5, 1.0, 1.5],
        }
    ]
    phrase = {
        "id": "guitar-1",
        "instrument": "guitar",
        "role": "pulse",
        "level": 2,
        "required": True,
        "bar": 1,
        "cells": [[69], [69], [69], []],
        "continuations": [[], [69], [69], []],
    }
    notes = [NoteSpan(69, 0.01, 1.45, 0.9)]
    mark = {
        "pitch": 69,
        "start": 0.01,
        "end": 1.45,
        "motion_end": 1.45,
        "kind": "bend",
        "amount": 2,
        "release": False,
        "method": EVENT_METHOD,
        "score": 1.9,
    }
    project([phrase], timeline, notes, [mark])
    assert not phrase.get("guitar_technique_evidence")
    source = {
        "title": "Bend",
        "tempo": 120,
        "beats_per_bar": 4,
        "steps_per_beat": 1,
        "timeline": timeline,
        "phrases": [phrase],
    }
    written = render({"id": "Bend"}, notes, [mark], profile, source)
    assert [r["label"] for r in written] == ["Bend full"]
    assert not phrase.get("guitar_technique_evidence")
