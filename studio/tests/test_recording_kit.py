"""Tiny model-free receipts for the recording kit's labels, freeze and reporting."""

import csv
import json
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from research.recording_kit import evaluate, freeze, guitar_reference, midi_reference, report
from research.recording_kit_assets import RATE, click, performance


def fixture(root: Path) -> None:
    for name in ("captures", "labels", "midi", "patches"):
        (root / name).mkdir(parents=True)
    takes = [
        {
            "id": "g01",
            "song": "Fixture",
            "kind": "guitar",
            "bpm": 120,
            "bars": 1,
            "beats_per_bar": 4,
            "conditions": {"di": "validation", "qc": "holdout"},
        },
        {
            "id": "m01",
            "song": "Fixture",
            "kind": "synth",
            "bpm": 120,
            "bars": 2,
            "beats_per_bar": 4,
            "conditions": {"hw": "validation", "v": "validation"},
            "performance": {"type": "three_gate"},
        },
    ]
    (root / "kit.json").write_text(json.dumps({"takes": takes}))
    (root / "labels/g01.csv").write_text(
        "beat,duration_beats,string,fret,technique\n0,1,6,0,palm_mute\n1,1,5,2,\n"
    )
    performance(takes[1], root / "midi/m01.mid")
    with (root / "capture-notes.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "condition", "split", "confirmed", "latency_ms", "patch_file"])
        writer.writerow(["g01", "di", "validation", "yes", "0", ""])
        writer.writerow(["g01", "qc", "holdout", "yes", "0", ""])
        writer.writerow(["m01", "hw", "validation", "yes", "10", "fixture.mnfx"])
        writer.writerow(["m01", "v", "validation", "no", "0", ""])
    (root / "patches/fixture.mnfx").write_bytes(b"synthetic fixture patch")
    sf.write(root / "captures/g01--di.wav", np.zeros(3 * 8000), 8000)
    sf.write(root / "captures/m01--hw.wav", np.zeros(6 * 8000), 8000)
    # This deliberately unreadable item must never be parsed in the validation split.
    (root / "captures/g01--qc.wav").write_bytes(b"holdout")


def test_click_and_known_midi(tmp_path: Path) -> None:
    path = tmp_path / "click.wav"
    click(path, 120, 1, 4)
    wave, rate = sf.read(path)
    assert rate == RATE and len(wave) == 6 * RATE
    for beat in range(8):
        start = beat * RATE // 2
        assert np.max(np.abs(wave[start : start + RATE // 10])) > 0.1
    assert not np.any(wave[4 * RATE :])
    root = tmp_path / "kit"
    fixture(root)
    notes = midi_reference(root / "midi/m01.mid", 120, 8)
    assert len(notes) == 5
    assert sorted(n["pitch"] for n in notes) == [48, 60, 64, 67, 72]
    assert min(n["start"] for n in notes) == pytest.approx(0.05)
    assert max(n["end"] for n in notes) == pytest.approx(2.2)
    midi = root / "midi/m01.mid"
    file = mido.MidiFile(midi)
    assert all(
        msg.is_meta or msg.type in ("note_on", "note_off") for track in file.tracks for msg in track
    )
    with pytest.raises(ValueError, match="tempo"):
        midi_reference(root / "midi/m01.mid", 90, 8)
    file.tracks[-1].insert(0, mido.Message("program_change", program=80))
    file.save(midi)
    with pytest.raises(ValueError, match="program changes"):
        midi_reference(midi, 120, 8)


def test_freeze_split_confirmation_and_checksum(tmp_path: Path) -> None:
    root = tmp_path / "kit"
    fixture(root)
    frozen = freeze(root, tmp_path / "run", "validation", ["default"])
    guitar, synth = frozen["items"]
    assert guitar["id"] == "g01--di" and guitar["reference"][0]["pitch"] == 40
    assert synth["id"] == "m01--hw" and synth["patch_sha256"]
    assert synth["reference"][0]["start"] == pytest.approx(0.06)
    assert frozen["pending"] == [{"id": "m01--v", "reason": "Missing WAV, label, or confirmation"}]
    assert "g01--qc" not in (tmp_path / "run/FROZEN.json").read_text()
    (root / "labels/g01.csv").write_text("changed")
    with pytest.raises(ValueError, match="Frozen input changed"):
        evaluate(guitar, tmp_path / "result", "default")
    with pytest.raises(FileExistsError):
        freeze(root, tmp_path / "run", "validation", ["default"])


def test_report_exact_metrics_from_synthetic_fixture(tmp_path: Path) -> None:
    from research.real_guitar_gt import score

    root = tmp_path / "kit"
    fixture(root)
    frozen = freeze(root, tmp_path / "run", "validation", ["default"])
    guitar = frozen["items"][0]
    reference = guitar["reference"]
    predicted = [reference[0], dict(reference[1], pitch=45)]
    measures = score(reference, predicted)
    assert measures["onset_pitch_f1"] == 0.5 and measures["onset_only_f1"] == 1
    report(
        tmp_path / "run",
        frozen,
        [
            {
                "id": guitar["id"],
                "take": guitar["take"],
                "song": guitar["song"],
                "condition": "di",
                "decoder": "default",
                "raw": measures,
                "tab": score(reference, predicted, tab=True),
            }
        ],
        [],
    )
    output = (tmp_path / "run/REPORT.md").read_text()
    assert "g01--di | default | 2 | 2 | 0.500" in output
    assert "m01--v: Missing WAV, label, or confirmation" in output
    path = root / "labels/g01.csv"
    path.write_text("beat,duration_beats,string,fret,technique\n0,1,6,22,\n")
    with pytest.raises(ValueError, match="Invalid TAB"):
        guitar_reference(path, 120, 4)


def test_empty_confirmed_guitar_template_is_pending(tmp_path: Path) -> None:
    root = tmp_path / "kit"
    fixture(root)
    label = root / "labels/g01.csv"
    label.write_text("beat,duration_beats,string,fret,technique\n")
    frozen = freeze(root, tmp_path / "run", "validation", ["default"])
    assert [n["id"] for n in frozen["items"]] == ["m01--hw"]
    assert frozen["pending"][0]["id"] == "g01--di"
    assert "Empty" in frozen["pending"][0]["reason"]
    label.write_text("beat,duration_beats,string,fret,technique\n2/3,1/3,6,0,\n")
    note = guitar_reference(label, 120, 4)[0]
    assert note["start"] == pytest.approx(1 / 3)
    assert note["end"] == pytest.approx(0.5)
