from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import soundfile as sf

from acoustic.note_model import MARGIN, OUTPUT_FRAMES, BasicPitch
from acoustic.transcription import GridTranscriber
from stem_transcription import write_candidates


def fake_model() -> BasicPitch:
    model = object.__new__(BasicPitch)
    activity = np.zeros((1, OUTPUT_FRAMES, 88), dtype=np.float32)
    attacks = np.zeros_like(activity)
    # A weak false positive and a strong true positive. Both meet minimum length.
    activity[0, MARGIN + 1 : MARGIN + 18, 19] = 0.40
    activity[0, MARGIN + 1 : MARGIN + 18, 24] = 0.60
    attacks[0, MARGIN + 1, (19, 24)] = 0.80
    model.session = Mock(run=Mock(return_value=(activity, attacks)))
    return model


def test_guitar_thresholds_do_not_change_other_families() -> None:
    model = fake_model()
    x = np.zeros(22050)
    baseline = model.predict(x)
    assert [n.pitch for n in baseline] == [40, 45]
    assert [n.pitch for n in model.predict(x, family="guitar")] == [45]
    for family in ("bass", "keys", "other", "vocals"):
        assert model.predict(x, family=family) == baseline


def test_guitar_note_splits_require_stronger_attack() -> None:
    model = fake_model()
    activity, attacks = model.session.run.return_value
    activity.fill(0)
    attacks.fill(0)
    activity[0, MARGIN + 1 : MARGIN + 25, 24] = 0.8
    attacks[0, MARGIN + 1, 24] = 0.8
    attacks[0, MARGIN + 12, 24] = 0.6
    x = np.zeros(22050)
    assert len(model.predict(x)) == 2
    assert len(model.predict(x, family="guitar")) == 1


def test_synth_lower_frame_threshold_and_longer_note_minimum() -> None:
    model = fake_model()
    activity, attacks = model.session.run.return_value
    activity.fill(0)
    attacks.fill(0)
    activity[0, MARGIN + 1 : MARGIN + 9, 19] = 0.8
    activity[0, MARGIN + 1 : MARGIN + 13, 24] = 0.25
    attacks[0, MARGIN + 1, (19, 24)] = 0.8
    x = np.zeros(22050)
    assert [n.pitch for n in model.predict(x)] == [40]
    assert [n.pitch for n in model.predict(x, family="synth")] == [45]


def test_grid_transcriber_routes_guitar_family() -> None:
    model = fake_model()
    predict = Mock(wraps=model.predict)
    model.predict = predict  # type: ignore[method-assign]
    x = np.zeros(22050)
    timeline: list[dict[str, Any]] = [
        {
            "bar": 1,
            "kind": "measure",
            "start": 0.0,
            "end": 1.0,
            "beats": [0.0, 0.5],
            "cell_starts": [0.0, 0.25, 0.5, 0.75],
        }
    ]
    GridTranscriber(model).transcribe("guitar", "user_supplied", x, timeline, 2)
    assert predict.call_args.kwargs == {"family": "guitar"}


def test_raw_stem_candidates_route_guitar_role(tmp_path: Path) -> None:
    model = fake_model()
    path = tmp_path / "guitar.flac"
    sf.write(path, np.zeros(22050), 22050)
    result = write_candidates(
        tmp_path,
        {
            "stem_paths": {"lead guitar": str(path)},
            "stems": {"lead guitar": {"path": path.name}},
        },
        ["lead guitar"],
        1.0,
        120,
        "basic-pitch",
        model,
        ([], 0, 0),
    )
    assert len(result) == 1
    import json

    record = json.loads((tmp_path / result[0]["notes"]["path"]).read_text())
    assert [n["pitch"] for n in record["notes"]] == [45]
