from pathlib import Path

import pytest

from research.meter_swing import clocked_bars, harmonix_case, quantized_notes


def test_annotation_transfer_measures_meter_and_xml(tmp_path: Path) -> None:
    data = tmp_path / "beats.txt"
    time = 0.0
    lines = []
    for measure, beats in enumerate([4, 4, 3, 7, 4], 1):
        for beat in range(1, beats + 1):
            lines.append(f"{time}\t{beat}\t{measure}")
            time += 0.5
    data.write_text("\n".join(lines))
    result = harmonix_case(data, 0.07)
    assert result["candidate"]["f1"] == 1
    assert result["candidate"]["correct_meter_recall"] == 1
    assert result["baseline"]["correct_meter_recall"] < 1
    assert result["exact_transfer"] and result["musicxml"]


def test_oracle_quantization_includes_attack_collisions_and_releases() -> None:
    _, bars = clocked_bars([0.0, 0.5, 1.0, 1.5], 2.0, 2, {"swing": 2 / 3})
    notes = quantized_notes(
        [
            {"pitch": 60.0, "start": 1 / 3, "end": 0.5},
            {"pitch": 60.0, "start": 0.34, "end": 0.49},
            {"pitch": 60.0, "start": 0.5, "end": 0.82},
        ],
        bars,
    )
    assert len(notes) == 2
    assert [note["start"] for note in notes] == pytest.approx([1 / 3, 0.5])
    assert [note["end"] for note in notes] == pytest.approx([0.5, 0.5 + 1 / 3])
