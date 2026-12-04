from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import soundfile as sf

from acoustic.note_model import BasicPitch, NoteSpan
from research.guitar_sep_notes import (
    estimate_notes,
    git_blob_sha1,
    reference_notes,
    score_wav,
    stem_instruments,
    summarize,
)
from research.separation_benchmark import dump
from stem_separation.runtime import file_sha256


def metadata() -> dict[str, Any]:
    return {
        "stems": {
            "S00": {"is_drum": True, "program_num": 128},
            "S01": {"is_drum": False, "program_num": 26},
            "S02": {"is_drum": False, "program_num": 33},
        }
    }


def test_stem_instruments_checks_order_and_programs() -> None:
    midi = SimpleNamespace(
        instruments=[
            SimpleNamespace(is_drum=True, program=0),
            SimpleNamespace(is_drum=False, program=26),
            SimpleNamespace(is_drum=False, program=33),
        ]
    )
    assert stem_instruments(midi, metadata()) == {"S00": 0, "S01": 1, "S02": 2}
    midi.instruments[2].program = 34
    with pytest.raises(ValueError, match="program"):
        stem_instruments(midi, metadata())
    midi.instruments.pop()
    with pytest.raises(ValueError, match="count"):
        stem_instruments(midi, metadata())


def test_git_blob_sha1_matches_git(tmp_path: Path) -> None:
    path = tmp_path / "x"
    path.write_bytes(b"hello\n")
    assert git_blob_sha1(path) == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_reference_notes_keep_excerpt_onsets_in_excerpt_time(tmp_path: Path) -> None:
    pretty_midi = pytest.importorskip("pretty_midi")
    midi = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    for program, notes in ((26, [(60, 0.5, 1.0), (62, 1.2, 3.5), (64, 3.1, 3.2)]), (33, [])):
        instrument = pretty_midi.Instrument(program=program)
        instrument.notes = [pretty_midi.Note(100, p, a, b) for p, a, b in notes]
        midi.instruments.append(instrument)
    directory = tmp_path / "validation/Track00001"
    directory.mkdir(parents=True)
    path = directory / "all_src.mid"
    midi.write(str(path))
    dump(
        directory / "receipt.json",
        {"file": {"sha256": file_sha256(path)}, "guitar_instruments": {"S00": 0}},
    )
    record = {
        "split": "validation",
        "track": "Track00001",
        "label_assignments": {"S00": "Guitar", "S01": "Bass"},
        "excerpt_start_frame": 44100,
        "excerpt_frames": 2 * 44100,
    }
    found = reference_notes(record, tmp_path)
    assert [n["pitch"] for n in found] == [62]
    assert found[0]["start"] == pytest.approx(0.2, abs=1e-3)
    assert found[0]["end"] == pytest.approx(2.0)
    record["label_assignments"] = {"S00": "Guitar", "S01": "Guitar"}
    with pytest.raises(ValueError, match="Guitar stems"):
        reference_notes(record, tmp_path)


class FakeModel:
    def __init__(self) -> None:
        self.inputs: list[np.ndarray] = []

    def predict(self, x: np.ndarray, **options: Any) -> list[NoteSpan]:
        assert options == {"family": "guitar", "guitar_from_mix": True}
        self.inputs.append(x)
        return [NoteSpan(60, 0.1, 9.0, 0.9), NoteSpan(61, -0.1, 0.2, 0.9)]


def test_estimate_notes_uses_product_route_and_delivery_gain(tmp_path: Path) -> None:
    wav = tmp_path / "guitar.wav"
    data = np.zeros((44100, 2))
    data[100, 1] = 2.0
    sf.write(wav, data, 44100, subtype="FLOAT")
    model = FakeModel()
    notes, factor = estimate_notes(cast(BasicPitch, model), wav, gain=True)
    assert factor == pytest.approx(0.49)
    assert notes == [{"pitch": 60, "start": 0.1, "end": 1.0, "score": 0.9}]
    _, factor = estimate_notes(cast(BasicPitch, model), wav, gain=False)
    assert factor == 1.0
    np.testing.assert_allclose(model.inputs[0], 0.49 * model.inputs[1])


def test_empty_reference_is_ineligible_with_zero_f1(tmp_path: Path) -> None:
    pytest.importorskip("mir_eval")
    wav = tmp_path / "guitar.wav"
    sf.write(wav, np.zeros((44100, 2)), 44100, subtype="FLOAT")
    row = score_wav(cast(BasicPitch, FakeModel()), [], wav, gain=False)
    assert not row["eligible"]
    assert row["reference_count"] == 0 and row["estimate_count"] == 1
    assert row["onset"]["f1"] == 0.0 and row["offset"]["f1"] == 0.0


def test_summary_averages_eligible_tracks_by_cohort() -> None:
    def row(cohort: str, f1: float, eligible: bool = True) -> dict[str, Any]:
        return {
            "method": "sw",
            "cohort": cohort,
            "eligible": eligible,
            "onset": {"f1": f1},
            "offset": {"f1": f1 / 2},
        }

    summary = summarize([row("a", 0.4), row("a", 0.0, False), row("b", 0.8)])["sw"]
    assert summary["all"] == {
        "tracks": 3,
        "eligible": 2,
        "onset_f1": pytest.approx(0.6),
        "offset_f1": pytest.approx(0.3),
    }
    assert summary["a"]["onset_f1"] == 0.4 and summary["a"]["eligible"] == 1
