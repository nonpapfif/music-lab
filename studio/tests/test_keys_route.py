from copy import deepcopy

import pytest

from research.keys_route import (
    CONDITIONS,
    CORE,
    PARITY_FIELDS,
    SW,
    Record,
    core_parity,
    paired_interval,
    parity_pass,
    summarize,
)


def row(case: str, condition: str, delta: float) -> dict:
    return {
        "case": case,
        "condition": condition,
        "split": "test",
        "sw": {
            "raw": {"f1": 0.5},
            "offset": {"f1": 0.5},
            "score": {"f1": 0.5},
            "audio": {"sdr": 0.0},
        },
        "individual": {
            "raw": {"f1": 0.5 + delta},
            "offset": {"f1": 0.5 + delta},
            "score": {"f1": 0.5 + delta},
            "audio": {"sdr": delta * 10},
        },
        "unchanged": True,
    }


def test_ci_bootstraps_contexts_not_individual_conditions() -> None:
    rows = [
        row("A", "studio", 0.3),
        row("A", "live-real", 0.3),
        row("A", "live-synthetic", 0.3),
        row("B", "studio", -0.1),
    ]
    result = paired_interval(rows, "raw", "f1")
    assert result["n_contexts"] == 2
    assert result["mean_delta"] == pytest.approx(0.1)
    assert result["ci95"] == pytest.approx([-0.1, 0.3])


def cohort() -> list[dict]:
    return [row(str(i), condition, 0.1) for i in range(6) for condition in sorted(CONDITIONS)]


def test_gate_requires_two_positive_intervals_and_complete_exact_parity() -> None:
    rows = cohort()
    assert summarize(rows, "test")["gate_pass"]
    for target in rows:
        target["individual"]["audio"]["sdr"] = 0.0
    assert not summarize(rows, "test")["gate_pass"]
    rows = cohort()
    rows[0]["unchanged"] = False
    assert not summarize(rows, "test")["gate_pass"]
    with pytest.raises(ValueError, match="Incomplete condition"):
        summarize(rows[:-1], "test")
    with pytest.raises(ValueError, match="Duplicate condition"):
        summarize([*rows, rows[0]], "test")


def test_gate_fails_with_wide_interval_even_if_mean_gain_positive() -> None:
    rows = [row(str(i), c, -0.15 if i < 2 else 0.1) for i in range(6) for c in CONDITIONS]
    result = summarize(rows, "test")
    assert result["keyboard_f1"]["mean_delta"] > 0
    assert result["keyboard_f1"]["ci95"][0] < 0
    assert not result["gate_pass"]


def test_parity_detects_single_changed_note_event_hash_or_decoder() -> None:
    model = {"id": SW, "runner": "msst", "sha256": "digest"}
    tracks = {
        part: {
            "sha256": part,
            "model_notes": [{"pitch": 60}],
            "events": [{"pitch": 60}],
            "transcription_backend": "auto",
            "guitar_from_mix": part == "guitar",
        }
        for part in CORE
    }
    original: Record = {"model": model, "tracks": tracks}
    improved: Record = {"model": {"components": {SW: model}}, "tracks": deepcopy(tracks)}
    assert parity_pass(core_parity(original, improved))
    for part in CORE:
        for field in PARITY_FIELDS:
            altered = deepcopy(improved)
            altered["tracks"][part][field] = "changed"
            assert not parity_pass(core_parity(original, altered))
    altered = deepcopy(improved)
    altered["model"]["components"][SW]["sha256"] = "changed"
    assert not parity_pass(core_parity(original, altered))
