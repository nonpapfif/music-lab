from typing import Any

import pytest

from acoustic.harmony_map import apply_harmony_map


def vamp(tonic: int) -> dict[str, Any]:
    source: dict[str, Any] = {
        "title": "Transposed vamp",
        "tempo": 120,
        "steps_per_beat": 2,
        "timeline": [],
        "phrases": [],
        "tracks": [{"name": "bass", "events": []}],
        "sections": [{"name": "Theme", "start_bar": 1, "end_bar": 8}],
        "key_candidate": "A major",
    }
    for bar in range(1, 9):
        start = (bar - 1) * 2.0
        times = [start + i * 0.25 for i in range(8)]
        source["timeline"].append(
            {"bar": bar, "start": start, "end": start + 2.0, "cell_starts": times}
        )
        intervals = [0, 0, 0, 0, 3, 3, 0, 2] if bar % 2 else [2, -5, -5, -5, -1, -1, -3, -1]
        pitches = [[tonic + n] for n in intervals]
        source["phrases"].append(
            {
                "id": f"bass-{bar}",
                "bar": bar,
                "instrument": "bass",
                "role": "bass",
                "level": 2,
                "required": True,
                "cells": pitches,
            }
        )
        for time, (pitch,) in zip(times, pitches):
            source["tracks"][0]["events"].append(
                {"start": time, "mix_pitch_contrast_db": {str(pitch): 12}}
            )
    return source


def test_transposed_vamp_local_key_and_bass_anticipation() -> None:
    source = vamp(36)
    apply_harmony_map(source)
    chords = source["ensemble_chord_candidates"]
    assert [(c["bar"], c["step"], c["symbol"]) for c in chords[:4]] == [
        (1, 0, "Cm"),
        (1, 7, "G/D"),
        (3, 0, "Cm"),
        (3, 7, "G/D"),
    ]
    assert source["local_key_candidates"][0]["name"] == "C minor"


def test_bass_alone_cannot_move_a_conflicting_sustained_chord() -> None:
    source = vamp(36)
    source["phrases"].append(
        {"id": "piano", "bar": 1, "instrument": "piano", "cells": [[60, 63, 67]] * 8}
    )
    apply_harmony_map(source)
    assert not any(
        c["bar"] == 1 and c["symbol"] == "G/D" for c in source["ensemble_chord_candidates"]
    )
    source["phrases"].pop()
    source["tracks"][0]["events"].clear()
    apply_harmony_map(source)
    assert all("/" not in c["symbol"] for c in source["ensemble_chord_candidates"])
    for phrase in source["phrases"]:
        phrase["cells"] = [[36]] * 8
    apply_harmony_map(source)
    assert not source["ensemble_chord_candidates"] and not source["local_key_candidates"]


def test_numbered_stems_use_only_their_own_bass_evidence() -> None:
    source = vamp(36)
    source["tracks"][0]["name"] = "bass_1"
    for phrase in source["phrases"]:
        phrase["instrument"] = "bass_1"
    apply_harmony_map(source)
    assert source["ensemble_chord_candidates"][1]["symbol"] == "G/D"
    source["phrases"].append(
        {"id": "upper", "bar": 1, "instrument": "guitar_2", "cells": [[60, 63, 67]] * 8}
    )
    apply_harmony_map(source)
    assert all(c["symbol"] != "G/D" for c in source["ensemble_chord_candidates"] if c["bar"] == 1)
    source["phrases"].pop()
    source["tracks"][0]["name"] = "bass_2"
    apply_harmony_map(source)
    assert all("/" not in c["symbol"] for c in source["ensemble_chord_candidates"])
    source["tracks"][0]["name"] = "bass_1"
    for phrase in list(source["phrases"]):
        source["phrases"].append({**phrase, "instrument": "bass_2", "cells": [[48]] * 8})
    apply_harmony_map(source)
    assert all("/" not in c["symbol"] for c in source["ensemble_chord_candidates"])


@pytest.mark.parametrize(
    ("canonical", "alias"),
    [
        ("guitar", "lead-guitar"),
        ("guitar", "rhythm-guitar"),
        ("keys", "digital-piano"),
        ("keys", "organ"),
        ("keys", "harpsichord"),
        ("synth", "synth-lead"),
        ("synth", "synth-pad"),
        ("keys", "strings"),
        ("keys", "brass"),
        ("keys", "woodwind"),
    ],
)
def test_pitched_stems_contribute_same_chords_and_local_key(canonical: str, alias: str) -> None:
    def progression(label: str) -> dict[str, Any]:
        source = vamp(36)
        source["tracks"] = [{"name": label, "events": []}]
        source["phrases"] = [
            {
                "id": f"{label}-{bar}",
                "bar": bar,
                "instrument": label,
                "role": "harmony",
                "base_role": "harmony",
                "cells": [[60, 63, 67] if bar % 4 else [55, 59, 62]] * 8,
            }
            for bar in range(1, 9)
        ]
        apply_harmony_map(source)
        return source

    expected, actual = progression(canonical), progression(alias)
    assert expected["ensemble_chord_candidates"]
    assert expected["local_key_candidates"][0]["name"] == "C minor"
    assert actual["ensemble_chord_candidates"] == expected["ensemble_chord_candidates"]
    assert actual["local_key_candidates"] == expected["local_key_candidates"]
    assert all(p["id"].startswith(alias + "-") for p in actual["phrases"])
    assert all(p["base_role"] == "harmony" for p in actual["phrases"])
