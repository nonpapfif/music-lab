from pathlib import Path
from typing import Any

import pytest

from research import meter_swing
from research.meter_swing import clocked_bars, harmonix_case, quantized_notes


def test_annotation_transfer_measures_meter_and_xml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "beats.txt"
    time = 0.0
    lines = []
    for measure, beats in enumerate([4, 4, 3, 7, 4], 1):
        for beat in range(1, beats + 1):
            lines.append(f"{time}\t{beat}\t{measure}")
            # The terminal beat is longer than twice the median but follows a ritardando.
            time += {5: 0.647, 6: 0.750, 7: 1.081}.get(beat, 0.5) if measure == 4 else 0.5
    data.write_text("\n".join(lines))
    actual_grid = meter_swing.recording_grid
    declarations = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        declarations.append(args[-1])
        return actual_grid(*args, **kwargs)

    monkeypatch.setattr(meter_swing, "recording_grid", spy)
    result = harmonix_case(data, 0.07)
    assert len(declarations) == 1
    assert "beat_times" in declarations[0]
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
