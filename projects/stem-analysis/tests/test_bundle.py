import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from stem_separation import bundle
from stem_separation.separation_model_worker import file_sha256


def test_publishes_verified_bundle_and_allows_failed_extraction_to_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "mix.flac"
    output = tmp_path / "separation"
    audio = np.full((10_000, 2), 0.125)
    sf.write(source, audio, 44100)
    record: dict[str, Any] = {
        "audio": {"sha256": file_sha256(source)},
        "audio_path": str(source),
        "recording_id": "a" * 64,
        "timeline_revision": "b" * 64,
        "timeline": {"bars": [{"bar": 1, "start": 0, "end": len(audio) / 44100}]},
    }
    frames = len(audio) - 1

    def extract(
        _source: Path, work: Path, model: str, _targets: list[str], _source_hash: str
    ) -> tuple[dict[str, Path], dict[str, str]]:
        stem = work / "vocals.wav"
        sf.write(stem, audio[:frames], 44100, subtype="FLOAT")
        return {"vocals": stem}, {"id": model}

    monkeypatch.setattr(bundle, "_extract", extract)
    with pytest.raises(RuntimeError, match="sample clock"):
        bundle.separate_bundle(record, output, "msst-6", ["vocals"])
    assert not output.exists()

    frames = len(audio)
    result = bundle.separate_bundle(record, output, "msst-6", ["vocals"])
    assert result == json.loads((output / "manifest.json").read_text())
    assert result["source_audio_sha256"] == file_sha256(source)
    stem = result["stems"]["vocals"]
    assert stem["sha256"] == file_sha256(output / stem["path"])
    info = sf.info(output / stem["path"])
    assert (info.frames, info.channels, info.samplerate) == (frames, 2, 44100)
    layer_map = output / result["layer_map"]["path"]
    assert result["layer_map"]["sha256"] == file_sha256(layer_map)
    layers = json.loads(layer_map.read_text())
    assert layers["recording_id"] == record["recording_id"]
    assert layers["layers"][0]["presence"] == "unresolved"
    assert layers["layers"][0]["regions"][0]["relative_mix_db"] == 0.0
    assert layers["mix_minus_selected_stems_db"] < -95
    with pytest.raises(FileExistsError):
        bundle.separate_bundle(record, output, "msst-6", ["vocals"])


def test_rhythm_is_guitar_minus_lead(tmp_path: Path) -> None:
    source = tmp_path / "guitar.flac"
    lead = tmp_path / "Lead.wav"
    sf.write(source, np.full((256, 2), 0.375), 44100)
    sf.write(lead, np.full((256, 2), 0.125), 44100, subtype="FLOAT")
    outputs = bundle._guitar_outputs(source, tmp_path, ["lead-guitar", "rhythm-guitar"])
    assert outputs["lead-guitar"] == lead
    residual, rate = sf.read(outputs["rhythm-guitar"], dtype="float32")
    assert rate == 44100
    np.testing.assert_array_equal(residual, np.full((256, 2), 0.25))


def test_bundle_publishes_one_bass_layer_at_the_timeline_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rate = 22050
    bars = [{"bar": 4, "start": 0.0, "end": 0.1}, {"bar": 5, "start": 0.1, "end": 0.2}]
    t = np.arange(rate // 5) / rate
    tracks = {
        "bass": 0.125 * np.sin(2 * np.pi * 80 * t),
        "other": 0.125 * np.sin(2 * np.pi * 440 * t),
        "drums": 0.0625 * np.sin(2 * np.pi * 140 * t),
    }
    source = tmp_path / "mix.flac"
    sf.write(source, sum(tracks.values()), rate)
    record = {
        "audio": {"sha256": file_sha256(source)},
        "audio_path": str(source),
        "recording_id": "a" * 64,
        "timeline_revision": "b" * 64,
        "timeline": {"bars": bars},
    }

    def extract(
        _source: Path, work: Path, model: str, targets: list[str], _source_hash: str
    ) -> tuple[dict[str, Path], dict[str, str]]:
        paths = {name: work / f"{name}.wav" for name in targets}
        for name, path in paths.items():
            sf.write(path, tracks[name], rate, subtype="FLOAT")
        return paths, {"id": model}

    monkeypatch.setattr(bundle, "_extract", extract)
    output = tmp_path / "bundle"
    result = bundle.separate_bundle(record, output, "msst-6", list(tracks))
    layers = json.loads((output / result["layer_map"]["path"]).read_text())["layers"]
    bass = [layer for layer in layers if layer["family"] == "bass"]
    assert len(bass) == 1
    assert bass[0]["layer_id"] == "bass"
    assert [
        (row["bar"], row["start_seconds"], row["end_seconds"]) for row in bass[0]["regions"]
    ] == [(4, 0.0, 0.1), (5, 0.1, 0.2)]
