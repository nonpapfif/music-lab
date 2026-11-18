import json
from pathlib import Path

from acoustic.quality import Attack, note_metrics
from checks.guitar_accuracy import pool, read_references


def test_parser_counts_every_string_and_ignores_other_namespaces(tmp_path: Path) -> None:
    path = tmp_path / "test.jams"
    row = {"time": 0.2, "value": 64}
    path.write_text(
        json.dumps(
            {
                "annotations": [
                    {"namespace": "pitch_contour", "data": {"value": [999]}},
                    {"namespace": "note_midi", "data": [row]},
                    {"namespace": "note_midi", "data": [row]},
                ]
            }
        )
    )
    assert read_references(path) == [Attack(64, 0.2), Attack(64, 0.2)]


def test_onset_matching_maximizes_one_to_one_cardinality() -> None:
    # Picking the shortest pair first would discard the second valid pairing.
    truth = [Attack(64, 1.0), Attack(64, 1.10)]
    pred = [Attack(64, 0.93), Attack(64, 1.04), Attack(65, 1.10)]
    raw = note_metrics(truth, pred, 0.08)
    assert raw["matches"] == 2
    assert raw["precision"] == 0.6667 and raw["recall"] == 1.0
    aggregate = pool([{"raw": raw}, {"raw": note_metrics([Attack(60, 0.0)], [], 0.08)}], "raw")
    assert aggregate == {
        "reference": 3,
        "estimated": 3,
        "matches": 2,
        "precision": 0.6667,
        "recall": 0.6667,
        "f1": 0.6667,
    }
