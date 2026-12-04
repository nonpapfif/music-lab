"""Offline checks for effect routing, decoder boundaries, and the frozen evaluation."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from acoustic.features import RATE
from acoustic.note_model import NoteSpan
from research.qc_heavy_decode import Decoder, candidate, fit_route, route_features
from research.qc_heavy_eval import fast_score, real_test, write
from research.real_guitar_gt import score


def test_route_preserves_tuning_di_and_is_level_invariant() -> None:
    t = np.arange(RATE) / RATE
    dry = np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * t))
    crunch = np.tanh(5 * dry)
    assert np.allclose(route_features(dry), route_features(dry * 0.15))
    x = np.stack([route_features(dry), route_features(crunch)])
    route = fit_route(x, np.asarray([0.0, 1.0]))
    assert not route.applies(x[0])
    assert route.applies(x[1])


def test_candidate_trims_and_never_creates_negative_duration() -> None:
    activity = np.zeros((100, 88))
    attacks = activity.copy()
    activity[10:45, 19] = 0.9
    activity[50:80, 19] = 0.9
    attacks[12, 19] = 0.9
    attacks[51, 19] = 0.9
    raw = candidate(activity, attacks, 100 * 256, 256, Decoder(0.47, 0.7, 4, True))
    notes = candidate(
        activity, attacks, 100 * 256, 256, Decoder(0.47, 0.7, 4, True, trim=0.12, echo=True)
    )
    assert len(notes) == 2
    assert [n.start for n in notes] == [n.start for n in raw]
    assert all(n.start < n.end < r.end for n, r in zip(notes, raw, strict=True))
    assert notes[0].end <= notes[1].start


def test_fast_score_matches_real_harness() -> None:
    refs = [
        {"pitch": 64, "start": 0.0, "end": 0.4},
        {"pitch": 64, "start": 0.1, "end": 0.3},
        {"pitch": 67, "start": 0.2, "end": 0.4},
    ]
    estimated = [NoteSpan(64, 0.04, 0.31, 0.8), NoteSpan(64, 0.1, 0.31, 0.8)]
    metrics = score(refs, [asdict(n) for n in estimated])
    assert fast_score(refs, estimated) == (
        metrics["onset_pitch_f1"],
        metrics["onset_offset_f1"],
    )


def test_failed_gate_never_opens_qc(tmp_path: Path) -> None:
    write(tmp_path / "validation-summary.json", {"passed": False})
    with pytest.raises(ValueError, match="failed validation gate"):
        real_test(tmp_path, tmp_path / "not-accessible")
    assert not (tmp_path / "real").exists()


def test_changed_selection_blocks_final_test(tmp_path: Path) -> None:
    write(tmp_path / "validation-summary.json", {"passed": True, "selection_sha256": "old"})
    write(tmp_path / "selection.json", {"changed": True})
    with pytest.raises(ValueError, match="Selection changed"):
        real_test(tmp_path, tmp_path / "not-accessible")
