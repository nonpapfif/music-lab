from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from research.transcription_gt import basic, metrics


def note(start: float, end: float, pitch: int, **kwargs: Any) -> dict[str, Any]:
    return {"start": start, "end": end, "pitch": pitch, **kwargs}


@pytest.mark.skipif(importlib.util.find_spec("mir_eval") is None, reason="research dependency")
def test_pitch_and_offset_metric_and_disjoint_errors() -> None:
    ref = [
        note(0, 0.1, 40),
        note(1, 1.1, 42),
        note(2, 2.1, 44),
        note(3, 3.1, 46),
        note(4, 4.1, 48),
    ]
    est = [
        note(0.05, 0.15, 40),
        note(1, 1.5, 42),
        note(2, 2.1, 56),
        note(3, 3.1, 47),
        note(5, 5.1, 48),
    ]
    score = metrics.score(ref, est)
    assert score["onset_matches"] == 2
    assert score["offset_matches"] == 1
    assert score["onset"]["f1"] == 0.4
    assert score["octave_errors"] == 1
    assert score["pitch_class_errors"] == 1
    assert score["misses_after_pitch_errors"] == 1
    assert score["extras_after_pitch_errors"] == 1


@pytest.mark.skipif(importlib.util.find_spec("mir_eval") is None, reason="research dependency")
def test_same_pitch_on_different_strings_and_one_to_one() -> None:
    ref = [note(0, 0.1, 64, string=1, fret=0)]
    est = [note(0, 0.1, 64, string=2, fret=5), note(0, 0.1, 64, string=2, fret=5)]
    score = metrics.score(ref, est)
    assert score["onset_matches"] == 1
    assert score["tab_matches"] == 0
    assert score["extras_after_pitch_errors"] == 1


def test_basic_decoder_thresholds_and_minimum() -> None:
    activity = np.zeros((20, 2))
    attacks = activity.copy()
    activity[0:6, 0] = 0.7
    activity[8:17, 1] = 0.26
    attacks[8, 1] = 0.8
    assert not basic.decode_frames(activity, attacks, 6000, basic.DEFAULT)
    spans = basic.decode_frames(activity, attacks, 6000, basic.Settings(0.2, 0.52, 4))
    assert [s.pitch for s in spans] == [21, 22]
    assert len({s.name for s in basic.grid()}) == 36


@pytest.mark.skipif(importlib.util.find_spec("yaml") is None, reason="research dependency")
def test_separated_mixture_preserves_source_alignment_and_common_gain(tmp_path: Path) -> None:
    import soundfile as sf

    from research.transcription_gt.separated import make_mix, read_window, separation_target

    source = tmp_path / "source.flac"
    a = np.array([0.1, 0.4, 0.7, 0.8, -0.8], dtype=np.float32)
    sf.write(source, a, 44100, subtype="PCM_24")
    selected = read_window(source, 2, 3)
    np.testing.assert_allclose(selected, a[2:], atol=1e-6)
    stereo, gain = make_mix([selected, selected])
    assert gain < 1.0
    assert stereo.shape == (3, 2)
    np.testing.assert_allclose(stereo[:, 0], selected * 2 * gain)
    np.testing.assert_array_equal(stereo[:, 0], stereo[:, 1])
    assert np.max(np.abs(stereo)) <= 0.95 + 1e-8
    assert separation_target("guitar") == ("bs-roformer-sw-fixed-installed", "guitar")
    assert separation_target("synth-lead") == ("mvsep-mega-53", "synth")
    with pytest.raises(ValueError, match="complete sample window"):
        read_window(source, 2, 4)


@pytest.mark.skipif(
    importlib.util.find_spec("yaml") is None or importlib.util.find_spec("mir_eval") is None,
    reason="research dependency",
)
def test_muscriptor_resume_rejects_different_input(tmp_path: Path) -> None:
    from research.transcription_gt.muscriptor_eval import evaluate_item

    item = {
        "id": "frozen",
        "dataset": "guitarset",
        "part": "guitar",
        "source_sha256": "source-hash",
        "reference": [note(0.1, 0.5, 40)],
    }
    (tmp_path / "notes.json").write_text(
        json.dumps(
            {
                "model_sha256": "weights",
                "input_sha256": "source-hash",
                "notes": [note(0.1, 0.5, 40)],
            }
        )
    )
    model = Mock()
    assert evaluate_item(item, model, "weights", tmp_path)["onset"]["f1"] == 1.0
    model.transcribe.assert_not_called()
    with pytest.raises(ValueError, match="model or input"):
        evaluate_item({**item, "source_sha256": "changed"}, model, "weights", tmp_path)
