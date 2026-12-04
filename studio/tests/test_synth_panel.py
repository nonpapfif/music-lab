from pathlib import Path

import numpy as np

from research.transcription_gt.synth_panel import (
    CONDITIONS,
    METRICS,
    decision,
    expected_ids,
    summarize,
)
from research.transcription_gt.synth_panel_data import (
    CLASSES,
    SECONDS,
    events,
    performance,
    write_midi,
)


def test_performance_panel_has_unique_notes_and_valid_key_events(tmp_path: Path) -> None:
    fingerprints = set()
    for ident in sorted(expected_ids()):
        kind = ident.split("-")[1]
        notes, tonic, bpm = performance(ident, kind)
        assert notes and (notes, tonic, bpm) == performance(ident, kind)
        assert 0 <= tonic < 12 and 88 <= bpm <= 150
        active = set()
        for msg, time in events(notes):
            assert 0 < time < SECONDS and 0 <= msg[1] <= 127
            if msg[0] == 0x90:
                assert msg[1] not in active
                active.add(msg[1])
            else:
                active.remove(msg[1])
        assert not active
        midi = tmp_path / f"{ident}.mid"
        write_midi(midi, notes)
        fingerprints.add(midi.read_bytes())
    assert len(fingerprints) == len(expected_ids()) == 80


def test_gate_requires_both_metrics_and_every_class_condition() -> None:
    summary = {
        condition: {
            group: {metric: {"delta": 0.12, "ci95": [0.03, 0.2]} for metric in METRICS}
            for group in ("overall", *CLASSES)
        }
        for condition in CONDITIONS
    }
    assert decision(summary)["adopt_tsumugi"]
    summary["separated"]["overall"]["onset"]["ci95"] = [0.0, 0.2]
    summary["clean"]["pad"]["offset"]["delta"] = -0.031
    summary["separated"]["bass"]["onset"]["ci95"] = [-0.10, 0.05]
    result = decision(summary)
    assert not result["adopt_tsumugi"]
    assert len(result["failures"]) == 3


def test_bootstrap_keeps_repeated_performances_in_patch_clusters() -> None:
    rows = []
    for patch, a, b in (("one", 0.6, 0.8), ("two", 0.6, 0.4)):
        for _ in range(2):
            rows.append(
                {
                    "engine": "example",
                    "class": "pad",
                    "patch": patch,
                    "metrics": {
                        model: {
                            "onset": {"f1": value},
                            "reference_count": 10,
                            "estimate_count": 10,
                            "onset_matches": int(value * 10),
                        }
                        for model, value in (("basic", a), ("tsumugi", b))
                    },
                }
            )
    result = summarize(rows, "onset")
    assert result["n"] == 4
    assert result["patches"] == 2
    np.testing.assert_allclose(result["ci95"], [-0.2, 0.2])
    assert abs(result["delta"]) < 1e-10
