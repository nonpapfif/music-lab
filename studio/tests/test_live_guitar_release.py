from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from xml.etree import ElementTree

import numpy as np
import pytest
import soundfile as sf
from scipy import ndimage, signal

from acoustic.features import RATE, Audio
from acoustic.note_model import BasicPitch, NoteSpan
from acoustic.note_release import (
    GUITAR_NOISE_CUTOFF,
    broadband_noise_ratio,
    guitar_release_input,
    match_release_candidates,
)


def waveforms() -> tuple[Audio, Audio]:
    t = np.arange(RATE) / RATE
    clean = 0.2 * np.sin(2 * np.pi * 440 * t)
    noisy = clean + np.random.default_rng(7).normal(0.0, 0.03, len(t))
    return clean, noisy


def test_noise_gate_does_not_mutate_samples_or_change_clock() -> None:
    clean, noisy = waveforms()
    original = noisy.copy()
    assert guitar_release_input(clean) is None
    assert guitar_release_input(np.zeros(RATE)) is None
    assert guitar_release_input(np.zeros(100)) is None
    filtered = guitar_release_input(noisy)
    assert filtered is not None and len(filtered) == len(noisy)
    assert np.isfinite(filtered).all()
    assert not np.array_equal(filtered, noisy)
    assert np.array_equal(noisy, original)


def test_broad_distorted_harmonics_are_not_stationary_noise() -> None:
    t = np.arange(2 * RATE) / RATE
    distorted = 0.2 * np.tanh(10 * sum(np.sin(2 * np.pi * f * t) for f in (82, 110, 147)))
    _, _, spec = signal.stft(distorted, fs=RATE, nperseg=1024, noverlap=768)
    power = np.abs(spec) ** 2
    local = ndimage.median_filter(power, size=(9, 1))
    assert broadband_noise_ratio(power, local) > GUITAR_NOISE_CUTOFF
    assert guitar_release_input(distorted) is None


def test_release_matching_never_moves_or_adds_an_admitted_attack() -> None:
    base = [
        NoteSpan(60, 0.2, 0.7, 0.8),
        NoteSpan(64, 0.3, 0.6, 0.9),
        NoteSpan(60, 0.8, 1.1, 0.7),
    ]
    alternate = [
        NoteSpan(60, 0.22, 0.95, 0.6),
        NoteSpan(64, 0.6, 0.8, 0.7),
        NoteSpan(60, 0.79, 1.0, 0.9),
        NoteSpan(65, 0.6, 0.8, 0.7),
    ]
    result = match_release_candidates(base, alternate, 1.0, 1.5)
    assert [(n.pitch, n.start, n.score) for n in result] == [
        (n.pitch, n.start, n.score) for n in base
    ]
    assert [n.end for n in result] == pytest.approx([0.8, 0.6, 1.0])


def test_basic_pitch_guitar_release_uses_second_inference_only_on_noisy_input() -> None:
    clean, noisy = waveforms()
    model = object.__new__(BasicPitch)
    activity = np.zeros((80, 88))
    attacks = np.zeros_like(activity)
    activity[10:20, 39] = 0.8
    attacks[10, 39] = 0.8
    alternate = np.zeros_like(activity)
    alt_attacks = np.zeros_like(activity)
    alternate[10:40, 39] = 0.3
    alt_attacks[10, 39] = 0.8
    alternate[25:45, 40] = 0.8
    alt_attacks[25, 40] = 0.8
    original = (activity, attacks, 256.0)
    second = (alternate, alt_attacks, 256.0)
    infer = Mock(return_value=original)
    model._activations = infer  # type: ignore[method-assign]
    baseline = model.predict(clean, family="guitar")
    assert infer.call_count == 1

    infer.reset_mock()
    infer.side_effect = [original, second]
    improved = model.predict(noisy, family="guitar")
    assert infer.call_count == 2
    assert len(improved) == len(baseline) == 1
    assert (improved[0].pitch, improved[0].start, improved[0].score) == (
        baseline[0].pitch,
        baseline[0].start,
        baseline[0].score,
    )
    assert improved[0].end > baseline[0].end
    infer.reset_mock()
    infer.side_effect = None
    assert model.predict(noisy, family="keys")
    assert infer.call_count == 1


def test_release_only_change_preserves_printed_regional_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from acoustic import analyzer
    from acoustic.harmony_map import apply_harmony_map
    from arrangement.score.clock import ScoreClock
    from arrangement.score.markings import ScoreMarkings
    from studio import main

    # A sparse admitted Eb/Ab/Bb progression has a global key but no local triad window.
    # Extending two notes in the first eight bars creates a local region and would
    # incorrectly clear the signature at the ninth bar if used as new key evidence.
    raw = []
    refined = []
    for bar in range(12):
        root = (51, 56, 58, 51)[bar % 4]
        start = 2 * bar + 0.02
        for index, pitch in enumerate((root, root + 4, root + 7)):
            note = NoteSpan(pitch, start, 2 * bar + 1.88 if index == 0 else start + 0.04, 0.9)
            raw.append(note)
            refined.append(replace(note, end=2 * bar + 1.75) if bar < 8 and index else note)
    audio = tmp_path / "guitar.wav"
    t = np.arange(24 * RATE) / RATE
    sf.write(audio, 0.2 * np.sin(2 * np.pi * 155.56 * t), RATE)
    checkpoint = tmp_path / "fake.onnx"
    checkpoint.touch()
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    monkeypatch.setattr(analyzer, "estimate_key", lambda x: "Eb major")
    monkeypatch.setattr(analyzer, "add_string_evidence", lambda *_: None)

    def run(
        tag: str, notes: list[NoteSpan]
    ) -> tuple[dict[str, Any], list[list[tuple[str, str | None, str | None]]]]:
        model = object.__new__(BasicPitch)

        def predict(
            x: Audio, *, family: str | None = None, guitar_baseline: list[NoteSpan] | None = None
        ) -> list[NoteSpan]:
            assert family == "guitar"
            if guitar_baseline is not None:
                guitar_baseline.extend(raw)
            return notes

        model.predict = Mock(side_effect=predict)  # type: ignore[method-assign]
        monkeypatch.setattr(analyzer, "BasicPitch", Mock(return_value=model))
        assert (
            main(
                [
                    "run",
                    str(audio),
                    str(tmp_path / tag),
                    "--backend",
                    "auto",
                    "--bpm",
                    "120",
                    "--first-downbeat",
                    "0",
                    "--profile",
                    "band-live",
                    "--stem",
                    f"guitar={audio}",
                ]
            )
            == 0
        )
        receipt = json.loads(capsys.readouterr().out)
        source = json.loads(Path(receipt["source"]).read_text())
        xml = ElementTree.parse(Path(receipt["arrangement"]) / "score.musicxml")
        schedules = [
            [
                (m.attrib["number"], k.findtext("fifths"), k.findtext("mode"))
                for m in part.findall("measure")
                for k in m.findall("attributes/key")
            ]
            for part in xml.findall("part")
        ]
        return source, schedules

    master, master_xml = run("master", raw)
    product, product_xml = run("product", refined)
    assert master["tracks"][0]["model_notes"] != product["tracks"][0]["model_notes"]
    assert master["local_key_candidates"] == product["local_key_candidates"] == []
    assert master_xml == product_xml
    assert any(schedule == [("1", "-3", "major")] for schedule in product_xml)
    assert product["timeline"][-1]["bar"] == 12
    # Check sensitivity: the refined grid itself can infer a partial key region.
    unprotected = deepcopy(product)
    unprotected.pop("key_sections", None)
    apply_harmony_map(unprotected)
    clock = ScoreClock.from_source(unprotected, len(unprotected["timeline"]))
    assert [
        (region["start_bar"], region["end_bar"], region["name"])
        for region in unprotected["local_key_candidates"]
    ] == [(1, 8, "Eb major")]
    assert ScoreMarkings(unprotected, clock).key_changes == {1: "Eb major"}
