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


def test_live_profile_uses_fixed_routing_and_average(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "mix.wav"
    audio = np.full((4410, 2), 0.1)
    sf.write(source, audio, 44100, subtype="FLOAT")
    calls = []

    def extract(
        _source: Path, work: Path, model: str, targets: list[str], _source_hash: str
    ) -> tuple[dict[str, Path], dict[str, str]]:
        calls.append((model, targets))
        paths = {name: work / f"{name}.wav" for name in targets}
        for name, path in paths.items():
            value = (
                1.25
                if model == "bs-roformer-sw-fixed-installed" and name == "piano"
                else (0.25 if model == "bs-roformer-sw-fixed-installed" else 0.5)
            )
            sf.write(path, np.full_like(audio, value), 44100, subtype="FLOAT")
        return paths, {"id": model, "sha256": "a" * 64}

    monkeypatch.setattr(bundle, "_extract", extract)
    work = tmp_path / "work"
    work.mkdir()
    files, evidence = bundle._extract_live_profile(
        source, work, ["guitar", "keys", "bass"], file_sha256(source)
    )
    assert calls == [
        ("bs-roformer-sw-fixed-installed", ["guitar", "piano", "bass"]),
        ("mvsep-mega-53", ["keys"]),
    ]
    np.testing.assert_allclose(sf.read(files["guitar"])[0], 0.25)
    np.testing.assert_allclose(sf.read(files["keys"])[0], (0.98 + 0.5) / 2, atol=1e-7)
    np.testing.assert_allclose(sf.read(files["bass"])[0], 0.25)
    assert evidence["id"] == bundle.LIVE_MODEL
    assert evidence["routes"] == {
        "guitar": "sw",
        "keys": "sw-piano-delivery-gain-and-mega-keys-equal-average",
        "bass": "sw",
    }
    assert len(evidence["sha256"]) == 64
    with pytest.raises(ValueError, match="overlaps"):
        bundle._extract_live_profile(source, work, ["keys", "synth"], file_sha256(source))


def test_live_profile_rejects_misaligned_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "mix.wav"
    sf.write(source, np.full((1000, 2), 0.125), 44100, subtype="FLOAT")

    def extract(
        _source: Path, work: Path, model: str, targets: list[str], _source_hash: str
    ) -> tuple[dict[str, Path], dict[str, str]]:
        name = targets[0]
        path = work / f"{name}.wav"
        frames = 1000 if model == "bs-roformer-sw-fixed-installed" else 999
        sf.write(path, np.full((frames, 2), 0.1), 44100, subtype="FLOAT")
        return {name: path}, {"id": model}

    monkeypatch.setattr(bundle, "_extract", extract)
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(RuntimeError, match="sample clocks"):
        bundle._extract_live_profile(source, work, ["keys"], file_sha256(source))


def test_live_profile_individual_keyboard_targets_use_only_mega(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "mix.wav"
    sf.write(source, np.full((1000, 2), 0.125), 44100, subtype="FLOAT")

    def extract(
        _source: Path, work: Path, model: str, targets: list[str], _source_hash: str
    ) -> tuple[dict[str, Path], dict[str, str]]:
        assert model == "mvsep-mega-53"
        assert targets == ["piano", "synth"]
        paths = {name: work / f"{name}.wav" for name in targets}
        for path in paths.values():
            sf.write(path, np.full((1000, 2), 0.1), 44100, subtype="FLOAT")
        return paths, {"id": model}

    monkeypatch.setattr(bundle, "_extract", extract)
    work = tmp_path / "work"
    work.mkdir()
    paths, evidence = bundle._extract_live_profile(
        source, work, ["piano", "synth"], file_sha256(source)
    )
    assert set(paths) == {"piano", "synth"}
    assert evidence["routes"] == {"piano": "mega", "synth": "mega"}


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
