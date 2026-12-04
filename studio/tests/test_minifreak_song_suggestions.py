"""Checks for rehearsal-only selection and score receipts."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from research.minifreak_song_suggestions import (
    choose_windows,
    describe_window,
    evaluate_section,
    sha,
    spectral_distribution,
    write,
)


def test_screen_rejects_bleed_and_buried() -> None:
    t = np.arange(44100) / 44100
    synth = np.column_stack([np.sin(2 * np.pi * 440 * t)] * 2) * 0.04
    guitar = np.column_stack([np.sin(2 * np.pi * 220 * t)] * 2) * 0.2
    mix = synth + guitar
    assert describe_window(mix, synth, {"guitar": guitar})["usable"]
    assert not describe_window(mix, guitar * 0.01, {"guitar": guitar})["usable"]
    assert not describe_window(mix, synth * 0.0001, {"guitar": guitar})["usable"]


def test_selects_anchor_and_distinct_sections() -> None:
    rows = [
        {"start": 0, "section_start": 0, "layer": "synth", "usable": True, "screen_score": -12},
        {"start": 6, "section_start": 0, "layer": "organ", "usable": True, "screen_score": -1},
        {"start": 12, "section_start": 12, "layer": "piano", "usable": True, "screen_score": -3},
        {"start": 24, "section_start": 24, "layer": "synth", "usable": False, "screen_score": 0},
    ]
    assert choose_windows(rows, []) == [rows[0], rows[2]]
    assert choose_windows(rows, [[6, "organ"], [24, "synth"]]) == [rows[1], rows[2]]


def test_transport_same_and_octave_shift(tmp_path: Path) -> None:
    t = np.arange(48000) / 48000
    paths = [tmp_path / f"{f}.wav" for f in (440, 880)]
    for path, f in zip(paths, (440, 880), strict=True):
        sf.write(path, np.sin(2 * np.pi * f * t), 48000, subtype="FLOAT")
    a, b = [spectral_distribution(p) for p in paths]
    assert np.sum(np.abs(a - a)) == 0
    assert float(np.sum(np.abs(a - b)) / 24) == pytest.approx(1, abs=0.05)


def test_receipt_write_is_exclusive(tmp_path: Path) -> None:
    path = tmp_path / "receipt.json"
    write(path, {"value": 1})
    with pytest.raises(FileExistsError):
        write(path, {"value": 2})
    assert '"value": 1' in path.read_text()


def test_evaluation_exports_only_new_verified_copies(tmp_path: Path) -> None:
    section = tmp_path / "section-01"
    section.mkdir()
    ref = section / "reference.wav"
    t = np.arange(48000) / 48000
    sf.write(ref, np.sin(2 * np.pi * 440 * t), 48000, subtype="FLOAT")
    write(section / "input.json", {"reference": str(ref), "midi": "fixture"})
    for mode in ("full", "adaptive"):
        folder = section / f"{mode}-1"
        folder.mkdir()
        manifest = {
            "status": "complete",
            "selected_source": {"source": "/factory", "source_sha256": "id", "name": "fixture"},
            "plugin_identity": "fixture",
            "comparison": {"improvement_evidence": "improved"},
            "timing": {},
            "tuning": {"selected_edits": {}},
        }
        for label in ("A", "B"):
            f = 440 if label == "B" and mode == "adaptive" else 880
            wav = folder / f"{label}.wav"
            sf.write(wav, np.sin(2 * np.pi * f * t), 48000, subtype="FLOAT")
            preset = folder / f"{label}.vstpreset"
            preset.write_bytes(f"{mode}-{label}".encode())
            manifest[label] = {
                "reload_validation_passed": True,
                "preset": preset.name,
                "preset_sha256": sha(preset),
                "fresh_reloads": [{"file": wav.name, "sha256": sha(wav)}],
                "reference_score_median": 0.25,
                "reference_score_range": [0.24, 0.26],
            }
        write(folder / "manifest.json", manifest)
    metadata = {"/factory": {"category": "Lead", "subtype": "Synth"}}
    result = evaluate_section(section, metadata)
    assert result["preferred"]["mode"] == "adaptive"
    assert len(list((tmp_path / "patches").glob("*.vstpreset"))) == 4
    with pytest.raises(FileExistsError):
        evaluate_section(section, metadata)
