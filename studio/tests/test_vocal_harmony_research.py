"""Fast regression checks for the experimental harmony benchmark."""

from pathlib import Path

import numpy as np
import pytest

from acoustic.features import RATE
from research import vocal_harmony_eval
from research.vocal_harmony_data import clipped, frame_labels, gated
from research.vocal_harmony_decode import (
    Note,
    interval,
    mantra_candidate,
    multi_pitch,
    section_spans,
    spectrum,
    subtract_leakage,
    track_notes,
)
from research.vocal_harmony_eval import guard, paired, score
from research.vocal_harmony_mantra_truth import local_period


def test_gate_and_clipping() -> None:
    x = gated(np.ones(RATE), 0.2, 0.8)
    assert np.all(x[: round(0.2 * RATE)] == 0)
    assert np.all(x[round(0.8 * RATE) :] == 0)
    assert x[RATE // 2] == 1
    assert x[round(0.2 * RATE)] == 0
    assert clipped([(1.0, 2.0, 60.0), (2.0, 4.0, 62.0)], 1.5, 3.0, (0.2, 1.0)) == [
        (pytest.approx(0.2), 0.5, 60.0),
        (0.5, 1.0, 62.0),
    ]
    f0 = np.array([[0.0, 440.0], [0.01, 440.0], [1.0, 440.0]])
    assert list(frame_labels(np.array([0.0, 0.01, 0.5, 1.0]), f0)) == [440.0, 440.0, 0.0, 440.0]


def test_solo_period_refinement() -> None:
    t = np.arange(RATE) / RATE
    x = np.sin(2 * np.pi * 440 * t)
    assert local_period(x, 0.5, 69.0) == pytest.approx(69.0, abs=0.02)
    assert local_period(np.zeros(RATE), 0.5, 69.0) is None


def test_harmonic_pitches_and_coherent_leakage() -> None:
    t = np.arange(RATE * 2) / RATE

    def voice(p: int) -> np.ndarray:
        hz = 440 * 2 ** ((p - 69) / 12)
        return (
            np.sin(2 * np.pi * hz * t)
            + 0.3 * np.sin(4 * np.pi * hz * t)
            + 0.15 * np.sin(6 * np.pi * hz * t)
        )

    lead = voice(60)
    back = 0.6 * voice(64) + 0.5 * voice(67) + 0.4 * voice(71)
    out = subtract_leakage(back + 0.5 * lead, lead)
    assert np.linalg.norm(out - back) < np.linalg.norm(lead) * 0.03
    pitches, confidence = multi_pitch(spectrum(out), 3, 0.18)
    result = track_notes(pitches, confidence, 12)
    long = [n for n in result if n.end - n.start > 1.5]
    assert {round(n.pitch) for n in long} == {64, 67, 71}
    assert section_spans(long)[0][0] < 0.1
    assert section_spans(long)[0][1] > 1.9
    assert {interval(n, [Note(0, 2, 60)]) for n in long} == {4, 7, 11}


def test_diatonic_candidate() -> None:
    lead = [Note(i, i + 0.9, p) for i, p in enumerate([60, 62, 64, 65, 67, 69])]
    back = [Note(i, i + 0.9, p) for i, p in enumerate([64, 65, 67, 69, 71, 72])]
    key = {"mode": "major", "root": 0}
    result = mantra_candidate(lead, back, key)
    assert result["mode"] == "diatonic"
    assert [v["shift"] for v in result["voices"]] == [2]
    result = mantra_candidate(lead, [Note(n.start, n.end, n.pitch + 7) for n in lead], key)
    assert result["mode"] == "chromatic"
    assert [v["shift"] for v in result["voices"]] == [7]
    assert not mantra_candidate(lead, [], key)["voices"]


def test_frozen_guard_and_metrics(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires frozen"):
        guard([{"id": "x", "split": "test"}], "test", tmp_path / "frozen.json", "stems")
    with pytest.raises(ValueError, match="outside"):
        guard([{"id": "x", "split": "tune"}], "test", tmp_path / "frozen.json", "stems")
    r = {
        "lead_notes": [[0.0, 2.0, 60.0]],
        "voices": [[[0.2, 1.8, 64.0]]],
        "key": {"root": 0, "mode": "major"},
        "length": 2.0,
    }
    # mir_eval is used only by optional research runs.
    pytest.importorskip("mir_eval")
    s = score(r, [Note(0, 2, 60)], [Note(0.2, 1.8, 64)])
    for k in (
        "note_f1",
        "integer_f1",
        "offset_f1",
        "interval",
        "degree",
        "activity_f1",
        "boundary_f1",
        "voice_f1",
        "frame_f1",
    ):
        assert s[k] == pytest.approx(1.0), k
    assert s["boundary_error"] == 0
    assert paired([0.1, 0.2], [0.3, 0.4], ["a", "b"])["ci95"] == pytest.approx([0.2, 0.2])


def test_freeze_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "model"
    model.write_bytes(b"checkpoint")
    monkeypatch.setattr(vocal_harmony_eval, "MODEL", model)

    def record(split: str) -> dict[str, object]:
        audio = tmp_path / (split + ".wav")
        audio.write_bytes(b"input")
        truth = tmp_path / (split + ".json")
        truth.write_text("{}")
        return {
            "id": split,
            "split": split,
            "group": split,
            "paths": {"lead": str(audio)},
            "truth_path": str(truth),
        }

    tune, test = record("tune"), record("test")
    dst = tmp_path / "frozen.json"
    vocal_harmony_eval.freeze(dst, [tune, test], {"B0": {"kind": "B0"}}, 0.055, ["stems"])
    assert guard([test], "test", dst, "stems")["latency"] == 0.055
    assert guard([tune], "replay-tune", dst, "stems")["selected"] == {"B0": {"kind": "B0"}}
    with pytest.raises(FileExistsError):
        vocal_harmony_eval.freeze(dst, [tune, test], {}, 0.0, ["stems"])
    (tmp_path / "test.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity mismatch"):
        guard([test], "test", dst, "stems")
