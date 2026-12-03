from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from acoustic.features import RATE
from acoustic.note_model import MARGIN, OUTPUT_FRAMES, BasicPitch, NoteSpan
from acoustic.synth_pitch import (
    SHIFTS,
    WEIGHTS,
    correct_onsets,
    harmonic_bands,
    hypothesis_features,
    refine_synth_pitches,
    select_hypotheses,
    spectral_features,
)
from research.synth_pitch import calibrate, pitch_metrics


def test_detuned_layer_has_fundamental_and_unique_odd_partial_evidence() -> None:
    t = np.arange(RATE) / RATE
    base = 440 * 2 ** ((57 - 69) / 12)
    # Detuned oscillator pair plus octave layer.
    x = (
        np.sin(2 * np.pi * base * 0.988 * t)
        + np.sin(2 * np.pi * base * 1.012 * t)
        + 0.8 * np.sin(2 * np.pi * 2 * base * t)
    )
    f0, odd, harmonic, _ = harmonic_bands(x)
    i = len(f0) // 2
    assert f0[i, 57 - 21] > 5 * f0[i, 60 - 21]
    assert f0[i, 69 - 21] > 5 * f0[i, 72 - 21]
    assert odd[i, 57 - 21] > 0
    assert harmonic[i, 57 - 21] > f0[i, 57 - 21]
    notes = [NoteSpan(57, 0.3, 0.8, 0.8), NoteSpan(69, 0.3, 0.8, 0.6)]
    features = hypothesis_features(notes, spectral_features(x, notes))
    assert features.shape == (2, len(SHIFTS), len(WEIGHTS))
    assert np.isfinite(features).all()


def test_selector_reconciles_octave_and_semitone_without_extending_release() -> None:
    notes = [
        NoteSpan(48, 0.2, 0.71, 0.9),
        NoteSpan(60, 0.24, 0.65, 0.4),
        NoteSpan(61, 0.7, 1.1, 0.8),
        NoteSpan(21, 1.2, 1.6, 0.7),
        NoteSpan(82, 1.8, 2.2, 0.3),
    ]
    # Use controlled hypothesis logits to test the selection contract,
    # independent of learned coefficients and any model checkpoint.
    logits = np.full((len(notes), len(SHIFTS), 1), -10.0)
    logits[0, 1, 0] = 3
    logits[1, 0, 0] = 1
    logits[2, 4, 0] = 2
    logits[3, 2, 0] = 10  # Illegal 9 is excluded.
    logits[3, 0, 0] = 1
    result = select_hypotheses(notes, logits, np.array([1.0]))
    assert [(n.pitch, n.start, n.end) for n in result] == [
        (60, 0.2, 0.7),
        (60, 0.7, 1.1),
        (21, 1.2, 1.6),
    ]


def test_onset_backtracking_only_moves_start_and_respects_search_bound() -> None:
    t = np.arange(RATE) / RATE
    x = np.sin(2 * np.pi * 440 * t) * np.clip((t - 0.2) / 0.16, 0, 1)
    notes = [NoteSpan(69, 0.37, 0.8, 0.8)]
    corrected = correct_onsets(x, notes)
    assert 0.17 < corrected[0].start < 0.37
    assert corrected[0].end == 0.8
    assert corrected[0].pitch == 69
    assert notes[0].start == 0.37
    assert refine_synth_pitches(np.zeros(RATE), notes) == notes


def test_only_synth_enters_pitch_selector_after_release(monkeypatch: pytest.MonkeyPatch) -> None:
    from acoustic import general_synth_pitch, note_release, synth_pitch

    model = object.__new__(BasicPitch)
    activity = np.zeros((1, OUTPUT_FRAMES, 88), dtype=np.float32)
    attacks = np.zeros_like(activity)
    activity[0, MARGIN + 1 : MARGIN + 21, 39] = 0.8
    attacks[0, MARGIN + 1, 39] = 0.8
    model.session = Mock(run=Mock(return_value=(activity, attacks)))
    released = [NoteSpan(60, 0.015, 0.18, 0.8)]
    corrected = [NoteSpan(72, 0.015, 0.18, 0.8)]
    release = Mock(return_value=released)
    pitch = Mock(return_value=corrected)
    combined = Mock(return_value=corrected)
    monkeypatch.setattr(note_release, "refine_synth_releases", release)
    monkeypatch.setattr(synth_pitch, "refine_synth_pitches", pitch)
    monkeypatch.setattr(general_synth_pitch, "refine_general_synth_pitches", combined)
    x = np.ones(RATE)
    assert model.predict(x, family="synth") == released
    assert pitch.call_count == 0
    model.synth_pitch_ranker = True
    assert model.predict(x, family="synth") == corrected
    assert pitch.call_args.args[1] == released
    model.synth_pitch_ranker = False
    model.synth_pitch_combined = True
    assert model.predict(x, family="synth") == corrected
    assert combined.call_args.args[1] == released
    assert combined.call_args.args[2].shape[1] == 88
    for family in (None, "guitar", "keys", "bass", "other"):
        model.predict(x, family=family)
    assert pitch.call_count == 1
    assert combined.call_count == 1
    assert release.call_count == 3


def test_metrics_attribute_wrong_register_intervals_and_extra_layers() -> None:
    ref = [
        NoteSpan(60, 0, 0.5, 1),
        NoteSpan(64, 1, 1.5, 1),
        NoteSpan(67, 2, 2.5, 1),
        NoteSpan(72, 3, 3.5, 1),
    ]
    est = [
        NoteSpan(60, 0.02, 0.49, 1),
        NoteSpan(72, 0.02, 0.49, 1),
        NoteSpan(76, 1.01, 1.5, 1),
        NoteSpan(74, 2.01, 2.5, 1),
        NoteSpan(73, 3.02, 3.5, 1),
    ]
    result = pitch_metrics(ref, est)
    assert result["matched"] == 1
    assert (result["exact"], result["octave"], result["fifth"], result["semitone"]) == (1, 1, 1, 1)
    assert result["layer_extra"] == 1
    assert result["register_mae"] == 6
    assert result["misses"] == 0 and result["extras"] == 1


def test_calibration_refuses_held_out_manifest(tmp_path: Path) -> None:
    item = {"id": "held-out", "split": "test"}
    (tmp_path / "manifest.json").write_text(json.dumps([item]))
    (tmp_path / "held-out.json").write_text(json.dumps({"item": item, "notes": []}))
    with pytest.raises(ValueError, match="tuning"):
        calibrate(tmp_path, tmp_path / "weights.json")
    assert not (tmp_path / "weights.json").exists()


@pytest.mark.parametrize("mode", ("ranker", "combined"))
def test_studio_session_records_opt_in_and_preserves_default_on_reanalysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    import soundfile as sf

    from acoustic import analyzer, general_synth_pitch, note_release, synth_pitch
    from rearrange_studio.service import AnalysisOptions, Recording, StudioService

    # Real routing and service persistence, deterministic model candidates.
    model = object.__new__(BasicPitch)
    activity = np.zeros((1, OUTPUT_FRAMES, 88), dtype=np.float32)
    attacks = np.zeros_like(activity)
    activity[0, MARGIN + 1 : MARGIN + 21, 39] = 0.8
    attacks[0, MARGIN + 1, 39] = 0.8
    model.session = Mock(run=Mock(return_value=(activity, attacks)))

    def constructor(
        path: Path, *, synth_pitch_ranker: bool = False, synth_pitch_combined: bool = False
    ) -> BasicPitch:
        model.synth_pitch_ranker = synth_pitch_ranker
        model.synth_pitch_combined = synth_pitch_combined
        return model

    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.touch()
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    monkeypatch.setattr(analyzer, "BasicPitch", constructor)
    base = [NoteSpan(60, 0.12, 0.5, 0.8)]
    corrected = [NoteSpan(72, 0.12, 0.5, 0.8)]
    monkeypatch.setattr(note_release, "refine_synth_releases", Mock(return_value=base))
    monkeypatch.setattr(synth_pitch, "refine_synth_pitches", Mock(return_value=corrected))
    monkeypatch.setattr(
        general_synth_pitch, "refine_general_synth_pitches", Mock(return_value=corrected)
    )
    key = "synth_pitch_" + mode
    audio = tmp_path / "tone.wav"
    sf.write(audio, 0.2 * np.sin(2 * np.pi * 261.63 * np.arange(RATE) / RATE), RATE)
    service = StudioService(tmp_path / "runs")
    try:
        with audio.open("rb") as mix, audio.open("rb") as stem:
            job = service.import_audio(
                Recording(audio.name, mix),
                [("synth", Recording(audio.name, stem))],
                AnalysisOptions(
                    bpm=120,
                    first_downbeat=0,
                    synth_pitch_ranker=mode == "ranker",
                    synth_pitch_combined=mode == "combined",
                ),
            )
        job.future.result(timeout=90)
        state = service.detail(job.key)
        assert state["status"] == "ready", state.get("error")
        assert state[key] is True
        assert state["document"][key] is True
        assert state["document"]["tracks"][0]["model_notes"][0]["pitch"] == 72
        for setting, expected in ((None, True), (False, False)):
            options = AnalysisOptions(
                bpm=120,
                first_downbeat=0,
                synth_pitch_ranker=setting if mode == "ranker" else None,
                synth_pitch_combined=setting if mode == "combined" else None,
            )
            service.reanalyze(job.key, state["revision"], options).future.result(timeout=90)
            state = service.detail(job.key)
            assert state["status"] == "ready", state.get("error")
            assert state[key] is expected
            assert state["document"].get(key, False) is expected
            assert state["document"]["tracks"][0]["model_notes"][0]["pitch"] == (
                72 if expected else 60
            )
    finally:
        service.jobs.close()


@pytest.mark.parametrize("mode", ("ranker", "combined"))
def test_raw_stem_manifest_records_opt_in_only_when_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    import hashlib

    import soundfile as sf

    import stem_transcription

    audio = tmp_path / "synth.flac"
    sf.write(audio, np.zeros((44100, 2)), 44100)
    bundle = {
        "recording_id": "a" * 64,
        "timeline_revision": "b" * 64,
        "source_audio_sha256": "c" * 64,
        "sample_rate": 44100,
        "channels": 2,
        "frames": 44100,
        "layer_map": {},
        "model": {"id": "fixture"},
        "stems": {
            "synth": {"path": audio.name, "sha256": hashlib.sha256(audio.read_bytes()).hexdigest()}
        },
        "stem_paths": {"synth": str(audio)},
    }
    monkeypatch.setattr(stem_transcription, "inspect_stems", lambda _: bundle)
    models = []

    def constructor(
        path: Path,
        *,
        stage_error: object,
        synth_pitch_ranker: bool = False,
        synth_pitch_combined: bool = False,
    ) -> BasicPitch:
        model = object.__new__(BasicPitch)
        model.synth_pitch_ranker = synth_pitch_ranker
        model.synth_pitch_combined = synth_pitch_combined
        model.predict = Mock(  # type: ignore[method-assign]
            return_value=[
                NoteSpan(72 if synth_pitch_ranker or synth_pitch_combined else 60, 0.1, 0.6, 0.8)
            ]
        )
        models.append(model)
        return model

    monkeypatch.setattr(stem_transcription, "BasicPitch", constructor)
    manifest = tmp_path / "input.json"
    checkpoint = tmp_path / "model.onnx"
    for enabled in (False, True):
        output = tmp_path / f"run-{enabled}"
        path = stem_transcription.transcribe_stems(
            manifest,
            None,
            ["synth"],
            output,
            "basic-pitch",
            checkpoint,
            synth_pitch_ranker=enabled and mode == "ranker",
            synth_pitch_combined=enabled and mode == "combined",
        )
        result = json.loads(path.read_text())
        assert result["transcription"].get("synth_pitch_" + mode, False) is enabled
        notes = json.loads((output / result["layers"][0]["notes"]["path"]).read_text())
        assert notes["notes"][0]["pitch"] == (72 if enabled else 60)
    with pytest.raises(ValueError, match="requires Basic Pitch"):
        stem_transcription.transcribe_stems(
            manifest,
            None,
            ["synth"],
            tmp_path / "bad",
            "dsp",
            None,
            synth_pitch_ranker=mode == "ranker",
            synth_pitch_combined=mode == "combined",
        )
