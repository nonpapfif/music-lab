import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import mido
import numpy as np
import soundfile as sf


def write_json(path: Path, data: dict[str, Any], *, canonical: bool = False) -> str:
    encoded = (
        json.dumps(data, sort_keys=True, separators=(",", ":")) if canonical else json.dumps(data)
    ).encode()
    path.write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()


def test_dsp_exports_source_midi_and_arrangement_evidence(tmp_path: Path) -> None:
    stem = tmp_path / "keyboard.flac"
    rate = 44100
    tone = 0.2 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
    sf.write(stem, np.column_stack((tone, tone)), rate)
    sha256 = hashlib.sha256(stem.read_bytes()).hexdigest()
    clock = {"sample_rate": rate, "channels": 2, "frames": rate}
    timeline = {
        "coordinate_system": "prepared-audio-seconds",
        "tempo": 120,
        "beats_per_bar": 2,
        "steps_per_beat": 2,
        "sections": [],
        "bars": [
            {
                "bar": 1,
                "kind": "measure",
                "start": 0.0,
                "end": 1.0,
                "beats": [0.0, 0.5],
                "cell_starts": [0.0, 0.25, 0.5, 0.75],
            }
        ],
    }
    revision = write_json(tmp_path / "timeline.json", timeline, canonical=True)
    identity = {
        "recording_id": "a" * 64,
        "timeline_revision": revision,
        "source_audio_sha256": sha256,
    }
    recording = tmp_path / "recording.json"
    write_json(
        recording,
        {
            "schema_version": 1,
            **identity,
            "title": "Known tone",
            "source": {"identity_basis": "original-sha256"},
            "audio": {"path": stem.name, "sha256": sha256, **clock},
            "timeline": timeline,
        },
    )
    layer_map = tmp_path / "instrument-map.json"
    layer_hash = write_json(
        layer_map,
        {
            **identity,
            "coordinate_system": "prepared-audio-seconds",
            "layers": [{"layer_id": "keyboard", "review": "not_reviewed"}],
        },
    )
    manifest = tmp_path / "stems.json"
    write_json(
        manifest,
        {
            "schema_version": 1,
            **identity,
            **clock,
            "stems": {"keyboard": {"path": stem.name, "sha256": sha256}},
            "model": {"id": "generated-fixture", "listening_verified": False},
            "layer_map": {"path": layer_map.name, "sha256": layer_hash},
        },
    )
    output = tmp_path / "candidates"
    command = [
        sys.executable,
        "-m",
        "audio_transcription",
        "transcribe",
        str(manifest),
        "--recording",
        str(recording),
        "--stem",
        "keyboard",
        "--method",
        "dsp",
        "--output",
        str(output),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    written = json.loads((output / "manifest.json").read_bytes())
    notes = output / written["layers"][0]["notes"]["path"]
    midi = output / written["layers"][0]["midi"]["path"]
    source = output / written["arrangement_source"]["path"]
    source_json = json.loads(source.read_bytes())
    assert all(written[key] == value for key, value in identity.items())
    assert written["listening_verified"] is False
    assert (
        written["arrangement_source"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    assert source_json["timeline"] == timeline["bars"]
    assert source_json["original_sha256"] == identity["recording_id"]
    assert source_json["mix_sha256"] == sha256
    assert source_json["key_candidate"] is None
    assert source_json["tracks"][0]["name"] == "keyboard"
    assert source_json["phrases"][0]["cells"] == [[69], [69], [69], [69]]
    predicted = json.loads(notes.read_bytes())["notes"]
    assert [(note["pitch"], note["start_seconds"], note["end_seconds"]) for note in predicted] == [
        (69, 0.0, 1.0)
    ]
    messages = mido.MidiFile(midi).tracks[0]
    assert [(message.type, message.note) for message in messages if hasattr(message, "note")] == [
        ("note_on", 69),
        ("note_off", 69),
    ]

    repeated = subprocess.run(command, check=False, capture_output=True, text=True)
    assert repeated.returncode == 2
    assert (
        hashlib.sha256(source.read_bytes()).hexdigest() == written["arrangement_source"]["sha256"]
    )
