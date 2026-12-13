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


@pytest.mark.parametrize(
    ("fault", "message"),
    [("short", "sample clocks"), ("absent", "Missing live-profile"), ("nan", "non-finite")],
)
def test_live_profile_rejects_invalid_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, message: str
) -> None:
    source = tmp_path / "mix.wav"
    sf.write(source, np.full((1000, 2), 0.125), 44100, subtype="FLOAT")

    def extract(
        _source: Path, work: Path, model: str, targets: list[str], _source_hash: str
    ) -> tuple[dict[str, Path], dict[str, str]]:
        name = targets[0]
        path = work / f"{name}.wav"
        data = np.full((1000, 2), 0.1)
        if model == "mvsep-mega-53":
            if fault == "absent":
                return {}, {"id": model}
            if fault == "short":
                data = data[:-1]
            if fault == "nan":
                data[-1, 1] = np.nan
        sf.write(path, data, 44100, subtype="FLOAT")
        return {name: path}, {"id": model}

    monkeypatch.setattr(bundle, "_extract", extract)
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(RuntimeError, match=message):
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


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    from recording_timeline.bundle import prepare

    source = tmp_path / "tone.wav"
    t = np.arange(44100 * 3) / 44100
    tone = 0.375 * np.sin(2 * np.pi * 220 * t)
    sf.write(source, np.column_stack((tone, tone)), 44100)
    folder = tmp_path / "recording"
    prepare(folder, title="Tone", original=source, start=0.25, end=2.75, bpm=120, first_downbeat=0)
    return folder / "manifest.json"


def test_separate_cli_retries_partial_workers_and_measures_raw_before_delivery_gain(
    recording: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import subprocess
    import sys
    from types import SimpleNamespace

    from audio_transcription import inspect_stems
    from stem_analysis import main

    assets = tmp_path / "assets"
    runtime = assets / "environments/msst/bin/python"
    runtime.parent.mkdir(parents=True)
    runtime.touch()
    registry = assets / "registry.json"
    model = {
        "id": "msst-6",
        "targets": ["vocals", "other"],
        "runner": "msst",
        "environment": "msst",
        "assets": [],
    }
    registry.write_text(json.dumps({"models": [model]}))
    monkeypatch.setattr(bundle, "PACKAGED_REGISTRY", registry)
    monkeypatch.setenv("MCOPY_ASSETS_ROOT", str(tmp_path / "unselected"))
    output = tmp_path / "extracted"
    args = [
        "stem_analysis",
        "separate",
        str(recording),
        str(output),
        "--model",
        "msst-6",
        "--targets",
        "vocals",
        "other",
        "--assets-root",
        str(assets),
    ]
    monkeypatch.setattr(sys, "argv", args)
    prepared = recording.parent / "audio.flac"
    before = prepared.read_bytes()
    original = json.loads(recording.read_text())
    samples, rate = sf.read(prepared)

    def worker(args: list[str], *, stdout: Any, **kwargs: object) -> subprocess.CompletedProcess:
        assert Path(args[0]) == runtime
        job = json.loads(Path(args[-1]).read_text())
        assert job["targets"] == ["vocals", "other"]
        assert job["input_sha256"] == original["audio"]["sha256"]
        assert Path(job["input"]).read_bytes() == before
        work = Path(job["output"])
        sf.write(work / "vocals.wav", 6 * samples, rate, subtype="FLOAT")
        if fault == "crash":
            stdout.write("starting\ninterrupted after vocals\n")
            return subprocess.CompletedProcess(args, 7)
        if fault != "missing":
            other = -5 * samples
            if fault == "mono":
                other = other[:, 0]
            sf.write(work / "other.wav", other, 48000 if fault == "rate" else rate, subtype="FLOAT")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(
        bundle,
        "subprocess",
        SimpleNamespace(run=worker, DEVNULL=subprocess.DEVNULL, STDOUT=subprocess.STDOUT),
    )
    for fault, reason in [
        ("crash", "interrupted after vocals"),
        ("missing", "Missing requested stems: other"),
        ("mono", "sample clock: other"),
        ("rate", "sample clock: other"),
    ]:
        with pytest.raises(SystemExit) as exited:
            main()
        assert exited.value.code != 0
        streams = capsys.readouterr()
        assert not streams.out and reason in streams.err
        assert not output.exists() and not list(tmp_path.glob(".extracted-*"))
        assert prepared.read_bytes() == before

    fault = "none"
    main()
    assert Path(capsys.readouterr().out.strip()) == output / "manifest.json"
    moved = output.rename(tmp_path / "relocated")
    checked = inspect_stems(moved / "manifest.json", recording)
    assert checked["recording_id"] == original["recording_id"]
    assert checked["timeline_revision"] == original["timeline_revision"]
    assert checked["frames"] == len(samples)
    assert set(checked["stems"]) == {"vocals", "other"}
    assert checked["stems"]["vocals"]["listening_gain"] == pytest.approx(
        0.98 / np.max(abs(6 * samples))
    )
    delivered, delivered_rate = sf.read(checked["stem_paths"]["vocals"])
    assert delivered_rate == rate and delivered.shape == samples.shape
    assert np.max(abs(delivered)) == pytest.approx(0.98, abs=2e-5)
    evidence = json.loads((moved / checked["layer_map"]["path"]).read_text())
    assert evidence["review"] == "not_reviewed"
    assert evidence["mix_minus_selected_stems_db"] < -95
    voice = next(layer for layer in evidence["layers"] if layer["layer_id"] == "vocals")
    assert voice["presence"] == "unresolved"
    assert [(r["start_seconds"], r["end_seconds"]) for r in voice["regions"]] == [(0, 2), (2, 2.5)]
    for region in voice["regions"]:
        assert region["relative_mix_db"] == pytest.approx(20 * np.log10(6), abs=0.02)
    monkeypatch.setattr(sys, "argv", [str(moved) if arg == str(output) else arg for arg in args])
    with pytest.raises(SystemExit) as refused:
        main()
    assert refused.value.code != 0 and "already exists" in capsys.readouterr().err
    assert inspect_stems(moved / "manifest.json", recording) == checked


def test_separation_refuses_reference_replaced_after_worker_started(
    recording: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stem_analysis import inspect_timeline

    reference = inspect_timeline(recording)
    output = tmp_path / "separated"

    def extract(
        source: Path, work: Path, model: str, targets: list[str], digest: str
    ) -> tuple[dict[str, Path], dict[str, str]]:
        data, rate = sf.read(source)
        stem = work / "vocals.wav"
        sf.write(stem, data, rate, subtype="FLOAT")
        sf.write(source, -data, rate)
        return {"vocals": stem}, {"id": model}

    monkeypatch.setattr(bundle, "_extract", extract)
    with pytest.raises(RuntimeError, match="Reference audio changed"):
        bundle.separate_bundle(reference, output, "msst-6", ["vocals"])
    assert not output.exists() and not list(tmp_path.glob(".separated-*"))


def test_rejects_conflicting_or_unavailable_outputs_before_worker(
    recording: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stem_analysis import inspect_timeline

    monkeypatch.setenv("MCOPY_ASSETS_ROOT", str(tmp_path))
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    reference = inspect_timeline(recording)
    output = tmp_path / "separated"
    for model, targets, message in [
        ("msst-6", ["vocals", "vocals"], "unique"),
        ("mvsep-mega-53", ["bowed_strings", "strings"], "duplicate layer"),
        ("mvsep-mega-53", ["snare"], "Unsupported targets"),
        ("htdemucs", ["piano"], "Unsupported targets"),
        ("htdemucs_6s", ["piano"], "Missing Demucs checkpoint"),
        (bundle.GUITAR_MODEL, ["guitar"], "lead-guitar"),
        (bundle.LIVE_MODEL, ["other"], "Unsupported target"),
        (bundle.LIVE_MODEL, ["keys", "piano"], "overlaps"),
        ("unknown", ["vocals"], "Unknown local model"),
        ("msst-6", ["vocals"], "Missing model or runtime"),
    ]:
        with pytest.raises(ValueError, match=message):
            bundle.separate_bundle(reference, output, model, targets)
        assert not output.exists() and not list(tmp_path.glob(".separated-*"))


def test_demucs_requires_a_stable_checkpoint_and_inspectable_stems(
    recording: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from audio_transcription import inspect_stems
    from stem_analysis import inspect_timeline
    from stem_separation.demucs import EvidenceTrack

    record = inspect_timeline(recording)
    model = "htdemucs_6s"
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    checkpoint = tmp_path / "hub/checkpoints" / bundle.DEMUCS_MODELS[model]
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"fixture")
    output = tmp_path / "stems"

    def extract(source: Path, work: Path) -> list[EvidenceTrack]:
        data, rate = sf.read(source)
        path = work / "piano.wav"
        sf.write(path, data, rate, subtype="FLOAT")
        if change:
            checkpoint.write_bytes(b"replacement")
        return [EvidenceTrack("piano", path, "fixture")]

    monkeypatch.setattr(bundle, "DemucsSeparator", Mock(return_value=Mock(extract=extract)))
    change = True
    with pytest.raises(RuntimeError, match="checkpoint changed"):
        bundle.separate_bundle(record, output, model, ["piano"])
    assert not output.exists()
    change = False
    with pytest.raises(RuntimeError, match="Missing requested stems: bass"):
        bundle.separate_bundle(record, output, model, ["bass", "piano"])
    assert not output.exists()
    result = bundle.separate_bundle(record, output, model, ["piano"])
    assert result["model"]["sha256"] == file_sha256(checkpoint)
    path = output / "manifest.json"
    checked = inspect_stems(path, recording)
    piano = Path(checked["stem_paths"]["piano"])
    data, rate = sf.read(piano)
    sf.write(piano, -data, rate)
    with pytest.raises(ValueError, match=r"stems.piano.sha256"):
        inspect_stems(path, recording)
    piano.unlink()
    with pytest.raises(FileNotFoundError):
        inspect_stems(path, recording)


def test_guitar_worker_checks_asset_and_prediction_before_publishing(
    recording: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    from types import SimpleNamespace

    from audio_transcription import inspect_stems
    from stem_analysis import inspect_timeline

    record = inspect_timeline(recording)
    output = tmp_path / "stems"
    asset = tmp_path / "checkpoint"
    asset.write_bytes(b"model")
    model = {
        "id": bundle.GUITAR_MODEL,
        "targets": ["Lead"],
        "environment": "fake",
        "runner": "msst",
        "input_role": "guitar-stem",
        "assets": [{"path": asset.name, "sha256": file_sha256(asset)}],
    }
    (tmp_path / "guitar-models.json").write_text(json.dumps({"models": [model]}))
    python = tmp_path / "environments/fake/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setenv("MCOPY_ASSETS_ROOT", str(tmp_path))
    monkeypatch.setattr(bundle, "RESOURCES", tmp_path)
    fault = "valid"

    def worker(args: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        job = json.loads(Path(args[-1]).read_text())
        assert Path(args[0]) == python
        assert job["selected_outputs"] == ["Lead"]
        data, rate = sf.read(job["input"])
        lead = data / 4
        if fault == "nan":
            lead[-1, 1] = np.nan
        if fault == "short":
            lead = lead[:-1]
        sf.write(Path(job["output"]) / "Lead.wav", lead, rate, subtype="FLOAT")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(
        bundle,
        "subprocess",
        SimpleNamespace(run=worker, DEVNULL=subprocess.DEVNULL, STDOUT=subprocess.STDOUT),
    )
    targets = list(bundle.GUITAR_TARGETS)
    asset.write_bytes(b"changed")
    with pytest.raises(ValueError, match="recorded hash"):
        bundle.separate_bundle(record, output, bundle.GUITAR_MODEL, targets)
    asset.write_bytes(b"model")
    for fault, message in [("short", "sample clock"), ("nan", "non-finite")]:
        with pytest.raises(RuntimeError, match=message):
            bundle.separate_bundle(record, output, bundle.GUITAR_MODEL, targets)
        assert not output.exists()
    fault = "valid"
    bundle.separate_bundle(record, output, bundle.GUITAR_MODEL, targets)
    checked = inspect_stems(output / "manifest.json", recording)
    assert checked["model"]["input_role"] == "guitar-stem"
    assert checked["stems"]["lead-guitar"]["model_output"] == "Lead"
    assert checked["stems"]["rhythm-guitar"]["model_output"] == "input-minus-lead"
    lead, rhythm = (sf.read(checked["stem_paths"][name])[0] for name in targets)
    np.testing.assert_allclose(lead + rhythm, sf.read(record["audio_path"])[0], atol=1e-6)
