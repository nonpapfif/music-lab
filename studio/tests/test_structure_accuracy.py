import hashlib
import json
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from acoustic.audio_sections import (
    bar_descriptors,
    duration_boundaries,
    estimated_roles,
    functional_candidates,
    segment_distances,
    spectral_distances,
)
from acoustic.clock_features import RATE
from acoustic.section_features import estimate_sections
from acoustic.section_role_model import CLASSES, COEFFICIENTS, INTERCEPT, MODEL_SHA256, THRESHOLD
from research.structure_accuracy import (
    candidate_function,
    fast_pairwise,
    function_name,
    load_annotation,
    load_functional_annotation,
    score,
    section_groups,
)


def bars(count: int) -> list[dict[str, object]]:
    return [
        {
            "bar": i + 1,
            "kind": "measure",
            "start": 2.0 * i,
            "end": 2.0 * (i + 1),
            "beats": [2 * i + beat * 0.5 for beat in range(4)],
        }
        for i in range(count)
    ]


def test_audio_descriptor_tracks_repeated_harmony_and_texture() -> None:
    times = np.arange(2 * RATE) / RATE
    a = 0.2 * np.sin(2 * np.pi * 220 * times)
    b = 0.2 * np.sin(2 * np.pi * 440 * times) + 0.15 * np.sin(2 * np.pi * 660 * times)
    audio = np.concatenate([a, a, b, b, a, a, b, b])
    descriptors = bar_descriptors(audio, bars(8))
    assert descriptors.shape == (8, 33)
    chroma, timbre, activity = spectral_distances(descriptors)
    distance = (chroma + timbre + activity) / 3
    comparisons = segment_distances(distance, [0, 2, 4, 6, 8])
    assert comparisons[0, 2] < comparisons[0, 1]
    assert comparisons[1, 3] < comparisons[1, 2]


def test_functional_labels_use_repeat_groups_and_energy() -> None:
    bounds = [0, 4, 12, 16, 24, 32, 36, 44, 48]
    groups = np.asarray([1, 2, 3, 4, 2, 3, 4, 5])
    descriptors = np.ones((48, 33))
    descriptors[16:24, 25:32] = 10
    descriptors[36:44, 25:32] = 10
    assert functional_candidates(bars(48), bounds, groups, descriptors) == [
        "intro",
        "verse",
        "prechorus",
        "chorus",
        "verse",
        "prechorus",
        "chorus",
        "outro",
    ]
    roles = estimated_roles(bars(48), bounds, groups, descriptors)
    assert roles[3] == roles[6] == "chorus"
    assert set(roles) <= {"intro", "verse", "prechorus", "chorus", "bridge", "solo", "outro", None}


def test_duration_decoder_preserves_pickup_boundary() -> None:
    timeline = bars(32)
    timeline[0]["kind"] = "pickup"
    novelty = np.zeros(32)
    novelty[[8, 16, 24]] = 1
    result = duration_boundaries(timeline, novelty, 0.5, 5)
    assert result == [0, 1, 8, 16, 24, 32]


def test_role_model_digest_matches_the_fitted_parameters() -> None:
    payload = json.dumps(
        {
            "classes": CLASSES,
            "coefficients": COEFFICIENTS,
            "intercept": INTERCEPT,
            "threshold": THRESHOLD,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    assert hashlib.sha256(payload).hexdigest() == MODEL_SHA256


def test_full_song_sections_cover_the_original_bar_clock() -> None:
    time = np.arange(2 * RATE) / RATE
    a = 0.15 * np.sin(2 * np.pi * 220 * time)
    b = 0.3 * np.sin(2 * np.pi * 330 * time) + 0.2 * np.sin(2 * np.pi * 660 * time)
    audio = np.concatenate([np.tile(part, 8) for part in (a, b, a, b)])
    timeline = bars(32)
    energies = [-20.0] * 32
    sections, basis = estimate_sections(timeline, energies, [], audio)
    assert basis and "spectral recurrence" in basis
    assert sections[0]["start_bar"] == 1
    assert sections[-1]["end_bar"] == 32
    for first, second in pairwise(sections):
        assert first["end_bar"] + 1 == second["start_bar"]
        assert first["end"] == second["start"]
    for section in sections:
        assert section["start"] == timeline[section["start_bar"] - 1]["start"]
        assert section["end"] == timeline[section["end_bar"] - 1]["end"]
        assert type(section["evidence"]["repeat_group"]) is int
        assert candidate_function(section) in (
            "intro",
            "verse",
            "prechorus",
            "chorus",
            "bridge",
            "solo",
            "outro",
            "unknown",
        )
    assert any(section["evidence"]["similar_passages"] for section in sections)


def test_silent_song_retains_legacy_section_evidence() -> None:
    sections, basis = estimate_sections(bars(32), [-120.0] * 32, [], np.zeros(64 * RATE))
    assert basis is None
    assert len(sections) == 1
    assert candidate_function(sections[0]) == "unknown"


def test_reference_parser_drops_zero_length_labels(tmp_path: Path) -> None:
    annotation = tmp_path / "annotation.txt"
    annotation.write_text("0.0 Silence\n0.0 A\n10.0 B\n20.0 End\n")
    intervals, labels = load_annotation(annotation)
    assert intervals.tolist() == [[0.0, 10.0], [10.0, 20.0]]
    assert labels == ["A", "B"]
    assert function_name("Pre-Chorus2") == "prechorus"
    assert function_name("Interlude") == "unknown"


def test_functional_parser_resolves_human_rows_at_coincident_times(tmp_path: Path) -> None:
    raw = tmp_path / "textfile1.txt"
    raw.write_text(
        "0.0\tSilence\n0.0\tA, a, Intro\n10.0\tB, b, Chorus, Outro\n"
        "20.0\tC, c, Verse\n20.0\tSilence\n30.0\tEnd\n"
    )
    parsed = tmp_path / "functions.txt"
    parsed.write_text(
        "0.0 Intro\n0.0 silence\n10.0 Chorus\n10.0 Outro\n20.0 Silence\n20.0 Verse\n30.0 End\n"
    )
    intervals, labels = load_functional_annotation(parsed, raw)
    assert intervals.tolist() == [[0, 10], [10, 20], [20, 30]]
    assert labels == ["intro", "chorus|outro", "unknown"]


def test_simultaneous_roles_count_one_frame_and_credit_either_name(tmp_path: Path) -> None:
    pytest.importorskip("mir_eval")
    parsed = tmp_path / "parsed"
    parsed.mkdir()
    raw = tmp_path / "textfile1.txt"
    raw.write_text("0.0\tA, Intro\n10.0\tB, Chorus, Outro\n20.0\tEnd\n")
    functions = parsed / "textfile1_functions.txt"
    functions.write_text("0.0 Intro\n0.0 silence\n10.0 Chorus\n10.0 Outro\n20.0 End\n")
    upper = parsed / "textfile1_uppercase.txt"
    upper.write_text("0.0 A\n10.0 B\n20.0 End\n")
    sections = [
        {"start": 0.0, "end": 10.0, "name": "Intro candidate"},
        {"start": 10.0, "end": 20.0, "name": "Chorus candidate"},
    ]
    result = score({"dataset": "salami", "upper": str(upper), "function": str(functions)}, sections)
    assert result["functional_accuracy"] == 1.0
    assert result["functional_reference_frames"] == 200
    assert result["functional_intro_correct"] == 100
    assert result["functional_chorus_correct"] == 100
    assert result["functional_outro_reference"] == 100
    assert result["functional_outro_correct"] == 0


def test_pairwise_counts_and_legacy_repeat_links() -> None:
    assert fast_pairwise(["A", "A", "b", "B"], ["X", "X", "X", "Y"]) == pytest.approx(
        (1 / 3, 1 / 2, 0.4)
    )
    legacy: list[dict[str, Any]] = [
        {"evidence": {"similar_passages": [{"section": 3}]}},
        {"evidence": {}},
        {"evidence": {}},
    ]
    result = section_groups(legacy)
    assert result[0] == result[2] != result[1]
    assert section_groups([{"evidence": {"repeat_group": 2}}]) == ["2"]
