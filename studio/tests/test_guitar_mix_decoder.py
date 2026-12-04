from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from acoustic.file_identity import file_sha256
from acoustic.guitar_mix_decoder import decode_guitar_mix
from acoustic.note_model import MARGIN, OUTPUT_FRAMES, BasicPitch, NoteSpan
from acoustic.transcription import GridTranscriber
from acoustic.transcription_instruments import SW_FIXED_ID, SW_FIXED_SHA256, sw_guitar_stems
from audio_transcription import inspect_stems
from research.guitar_mix_notes import STEP, Policy, decode_policy
from stem_transcription import write_candidates

SELECTED = Policy(frame=0.38, onset=0.70, minimum=4, anchor=7, method="onset", gap=2)


def live_model(component: dict[str, Any], route: str = "sw") -> dict[str, Any]:
    identity = {
        "profile": "live-video-ensemble",
        "version": 1,
        "components": {SW_FIXED_ID: component},
        "routes": {"guitar": route},
    }
    return {
        "id": "live-video-ensemble",
        "runner": "local-ensemble",
        **identity,
        "sha256": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
    }


@pytest.fixture
def alternate_sw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    from acoustic import transcription_instruments
    from stem_separation import registry
    from stem_separation import separation_model_worker as worker

    root = tmp_path / "assets"
    root.mkdir()
    (root / "config.yaml").write_text("settings")
    (root / "weights.ckpt").write_bytes(b"weights")
    alternate = tmp_path / "alternate-assets"
    alternate.symlink_to(root, target_is_directory=True)
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": SW_FIXED_ID,
                        "runner": "msst",
                        "model_dir": ".",
                        "config": "config.yaml",
                        "checkpoint": "weights.ckpt",
                        "assets": [{"path": "config.yaml"}, {"path": "weights.ckpt"}],
                        "device": "mps",
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(registry, "PACKAGED_REGISTRY", registry_path)
    monkeypatch.setenv("MCOPY_ASSETS_ROOT", str(root))
    original = registry.read_models(registry_path)[0]
    original_assets = worker.model_asset_hashes(original)
    native = worker.model_identity_sha256(original, original_assets)
    portable = worker.model_functional_sha256(original, original_assets, root)
    monkeypatch.setattr(transcription_instruments, "SW_FIXED_FUNCTIONAL_SHA256", portable)
    monkeypatch.setenv("MCOPY_ASSETS_ROOT", str(alternate))
    moved = registry.read_models(registry_path)[0]
    moved_assets = worker.model_asset_hashes(moved)
    moved_native = worker.model_identity_sha256(moved, moved_assets)
    assert native != moved_native
    assert worker.model_functional_sha256(moved, moved_assets, alternate) == portable
    return {"id": SW_FIXED_ID, "runner": "msst", "sha256": moved_native}


def test_alternate_root_requires_both_native_receipt_and_functional_identity(
    alternate_sw: dict[str, str],
    tmp_path: Path,
) -> None:
    from stem_separation import registry
    from stem_separation import separation_model_worker as worker

    bundle = {
        "model": alternate_sw,
        "source_audio_sha256": "1" * 64,
        "stems": {"guitar": {"sha256": "2" * 64}},
    }
    assert sw_guitar_stems(bundle) == {"guitar": "2" * 64}
    assert sw_guitar_stems({**bundle, "model": {**alternate_sw, "sha256": "0" * 64}}) == {}
    # A changed config with a freshly valid native receipt is still not the evaluated model.
    (tmp_path / "assets/config.yaml").write_text("changed")
    changed = registry.read_models(registry.PACKAGED_REGISTRY)[0]
    new_native = worker.model_sha256(changed)
    assert new_native != alternate_sw["sha256"]
    assert sw_guitar_stems({**bundle, "model": {**alternate_sw, "sha256": new_native}}) == {}
    assert sw_guitar_stems(bundle) == {}
    (tmp_path / "assets/config.yaml").write_text("settings")
    (tmp_path / "assets/weights.ckpt").write_bytes(b"different weights")
    assert (
        sw_guitar_stems(
            {**bundle, "model": {**alternate_sw, "sha256": worker.model_sha256(changed)}}
        )
        == {}
    )


def test_live_ensemble_requires_declared_sw_route_component_and_output() -> None:
    sw = {"id": SW_FIXED_ID, "runner": "msst", "sha256": SW_FIXED_SHA256}
    model = live_model(sw)
    bundle = {
        "model": model,
        "source_audio_sha256": "1" * 64,
        "stems": {"lead-guitar-1": {"sha256": "2" * 64, "model_output": "guitar"}},
    }
    assert sw_guitar_stems(bundle) == {"lead-guitar-1": "2" * 64}
    assert sw_guitar_stems({**bundle, "model": live_model(sw, "mega")}) == {}
    assert sw_guitar_stems({**bundle, "model": live_model({**sw, "id": "unknown"})}) == {}
    assert sw_guitar_stems({**bundle, "model": {**model, "sha256": "0" * 64}}) == {}
    assert sw_guitar_stems({**bundle, "stems": {"guitar": {"sha256": "2" * 64}}}) == {}
    assert (
        sw_guitar_stems(
            {
                **bundle,
                "stems": {"guitar": {"sha256": "2" * 64, "model_output": "piano"}},
            }
        )
        == {}
    )


def model_with_short_note() -> BasicPitch:
    model = object.__new__(BasicPitch)
    frames = np.zeros((1, OUTPUT_FRAMES, 88), dtype=np.float32)
    attacks = np.zeros_like(frames)
    frames[0, MARGIN + 10 : MARGIN + 15, 19] = 0.7
    attacks[0, MARGIN + 10, 19] = 0.9
    model.session = Mock(run=Mock(return_value=(frames, attacks)))
    return model


def test_short_guitar_attacks_only_change_mixed_guitar() -> None:
    model = model_with_short_note()
    audio = np.zeros(22050)
    assert model.predict(audio, family="guitar") == []
    notes = model.predict(audio, family="guitar", guitar_from_mix=True)
    assert [note.pitch for note in notes] == [40]
    assert notes[0].start == 10 * STEP
    assert notes[0].end == 15 * STEP
    for family in ("keys", "bass", "synth", "other", "vocals", None):
        assert model.predict(audio, family=family, guitar_from_mix=True) == model.predict(
            audio, family=family
        )


def test_mixed_admission_is_captured_before_live_release_refinement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from acoustic import note_release

    model = object.__new__(BasicPitch)
    activity = np.zeros((80, 88))
    attacks = np.zeros_like(activity)
    activity[10:15, 19] = 0.7
    attacks[10, 19] = 0.9
    alternate = activity.copy()
    alternate[15:35, 19] = 0.3
    infer = Mock(side_effect=[(activity, attacks, 256.0), (alternate, attacks, 256.0)])
    model._activations = infer  # type: ignore[method-assign]
    monkeypatch.setattr(note_release, "guitar_release_input", lambda x: x.copy())
    admitted: list[NoteSpan] = []
    result = model.predict(
        np.zeros(22050), family="guitar", guitar_from_mix=True, guitar_baseline=admitted
    )
    assert infer.call_count == 2
    assert len(admitted) == len(result) == 1
    assert admitted[0].pitch == result[0].pitch == 40
    assert admitted[0].start == result[0].start
    assert admitted[0].end < result[0].end


def test_production_decoder_matches_frozen_experiment() -> None:
    rng = np.random.default_rng(20261203)
    activity = np.zeros((180, 88))
    attacks = np.zeros_like(activity)
    for _ in range(100):
        onset = int(rng.integers(0, 160))
        end = onset + int(rng.integers(1, 20))
        pitch = int(rng.integers(0, 88))
        activity[onset:end, pitch] = rng.uniform(0.25, 0.95, size=end - onset)
        attacks[onset, pitch] = rng.uniform(0.25, 1.0)
    count = int(180 * STEP * 22050)
    data = {"activity": activity, "attacks": attacks, "count": count}
    assert decode_guitar_mix(activity, attacks, count, STEP) == decode_policy(data, SELECTED)


def test_grid_transcriber_uses_context_only_for_guitar() -> None:
    model = model_with_short_note()
    audio = np.zeros(22050)
    timeline: list[dict[str, Any]] = [
        {
            "bar": 1,
            "kind": "measure",
            "start": 0.0,
            "end": 1.0,
            "beats": [0.0, 0.5],
            "cell_starts": [0.0, 0.25, 0.5, 0.75],
        }
    ]
    ordinary = GridTranscriber(model).transcribe("guitar", "user_supplied", audio, timeline, 2)
    mixed = GridTranscriber(model, guitar_from_mix=True).transcribe(
        "lead-guitar", "user_supplied", audio, timeline, 2
    )
    piano = GridTranscriber(model, guitar_from_mix=True).transcribe(
        "piano", "user_supplied", audio, timeline, 2
    )
    assert ordinary["model_notes"] == []
    assert [n["pitch"] for n in mixed["model_notes"]] == [40]
    assert piano["model_notes"] == []


@pytest.mark.parametrize(("verified", "tsumugi"), [(False, False), (True, False), (True, True)])
def test_analyzer_routes_only_verified_separation_to_guitar_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verified: bool, tsumugi: bool
) -> None:
    from acoustic import analyzer

    model = model_with_short_note()
    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.touch()
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    monkeypatch.setattr(analyzer, "BasicPitch", Mock(return_value=model))
    monkeypatch.setattr(analyzer, "add_string_evidence", Mock())
    monkeypatch.setattr(analyzer, "validate_part_assets", Mock())
    monkeypatch.setattr(
        analyzer, "transcribe_part", Mock(return_value=[NoteSpan(64, 0.1, 0.5, 0.8)])
    )
    paths = {}
    tone = 0.05 * np.sin(np.arange(44100) * (2 * np.pi * 110 / 44100))
    for stem in ("mix", "guitar", "bass"):
        path = tmp_path / f"{stem}.flac"
        wave = tone * (2 if stem == "mix" else 1)
        sf.write(path, np.column_stack((wave, wave)), 44100)
        paths[stem] = path
    provenance: dict[str, Any] = {
        "model": {"id": "bs-roformer-sw-fixed-installed", "sha256": SW_FIXED_SHA256},
        "source_audio_sha256": file_sha256(paths["mix"]),
        "stems": {"guitar": {"sha256": file_sha256(paths["guitar"])}},
    }
    source = analyzer.AudioAnalyzer().analyze(
        paths["mix"],
        tmp_path / "analysis",
        bpm=120,
        first_downbeat=0,
        backend="auto",
        stems={name: paths[name] for name in ("guitar", "bass")},
        guitar_mix_provenance=provenance if verified else None,
        tsumugi_guitar=tsumugi,
    )
    tracks = {track["name"]: track for track in source["tracks"]}
    assert [note["pitch"] for note in tracks["guitar"]["model_notes"]] == (
        [64] if tsumugi else [40] if verified else []
    )
    assert tracks["bass"]["model_notes"] == []
    assert tracks["guitar"].get("guitar_from_mix", False) is (verified and not tsumugi)
    if tsumugi:
        assert tracks["guitar"]["transcription_backend"] == "tsumugi_and_spectrum"
        assert tracks["guitar"]["sha256"] == provenance["stems"]["guitar"]["sha256"]
    assert "guitar_from_mix" not in tracks["bass"]


@pytest.mark.parametrize(
    ("companions", "model_id", "model_hash", "expected"),
    [
        (["bass"], "multitrack-import", "", []),
        (["drums"], "htdemucs_6s", SW_FIXED_SHA256, []),
        (["rhythm-guitar"], "generated-fixture", "", []),
        ([], "guitar-bsroformer", SW_FIXED_SHA256, [40]),
        (["bass"], "bs-roformer-sw-fixed-installed", SW_FIXED_SHA256, [40]),
        (["bass"], "bs-roformer-sw-fixed-installed", "0" * 64, []),
        ([], "isolated", "", []),
    ],
)
def test_raw_guitar_context_does_not_require_selecting_companion(
    tmp_path: Path, companions: list[str], model_id: str, model_hash: str, expected: list[int]
) -> None:
    paths = {}
    for stem in ["guitar", *companions]:
        path = tmp_path / f"{stem}.flac"
        sf.write(path, np.zeros(22050), 22050)
        paths[stem] = str(path)
    result = write_candidates(
        tmp_path,
        {
            "stem_paths": paths,
            "model": {"id": model_id, "sha256": model_hash},
            "source_audio_sha256": "1" * 64,
            "stems": {
                name: {"path": path, "sha256": file_sha256(Path(path))}
                for name, path in paths.items()
            },
        },
        ["guitar"],
        1.0,
        120,
        "basic-pitch",
        model_with_short_note(),
        ([], 0, 0),
    )
    record = json.loads((tmp_path / result[0]["notes"]["path"]).read_text())
    assert [n["pitch"] for n in record["notes"]] == expected
    assert result[0].get("guitar_from_mix", False) is bool(expected)


@pytest.mark.parametrize("companions", [[], ["bass"]])
@pytest.mark.parametrize("producer", ["direct", "ensemble", "alternate", "alternate-ensemble"])
def test_studio_cli_imports_verified_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    companions: list[str],
    producer: str,
    request: pytest.FixtureRequest,
) -> None:
    from acoustic import analyzer
    from studio import main

    model = model_with_short_note()
    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.touch()
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    monkeypatch.setattr(analyzer, "BasicPitch", Mock(return_value=model))
    monkeypatch.setattr(analyzer, "add_string_evidence", Mock())
    mix = tmp_path / "mix.flac"
    sf.write(mix, np.zeros((44100, 2)), 44100)
    stems = {}
    for name in ["lead-guitar-1", *companions]:
        path = tmp_path / f"{name}.flac"
        sf.write(path, np.full((44100, 2), 0.01), 44100)
        stems[name] = {
            "path": path.name,
            "sha256": file_sha256(path),
            "model_output": "guitar" if name == "lead-guitar-1" else name,
        }
    evidence = (
        request.getfixturevalue("alternate_sw")
        if producer.startswith("alternate")
        else {"id": SW_FIXED_ID, "runner": "msst", "sha256": SW_FIXED_SHA256}
    )
    if "ensemble" in producer:
        evidence = live_model(evidence)
    identity = {
        "recording_id": file_sha256(mix),
        "source_audio_sha256": file_sha256(mix),
        "timeline_revision": "a" * 64,
    }
    layers = tmp_path / "layers.json"
    layers.write_text(
        json.dumps(
            {
                **identity,
                "coordinate_system": "prepared-audio-seconds",
                "layers": [{"layer_id": name} for name in stems],
            }
        )
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                **identity,
                "schema_version": 1,
                "sample_rate": 44100,
                "channels": 2,
                "frames": 44100,
                "model": evidence,
                "stems": stems,
                "layer_map": {"path": layers.name, "sha256": file_sha256(layers)},
            }
        )
    )
    inspected = inspect_stems(manifest)
    assert inspected["stem_paths"]["lead-guitar-1"]
    raw = tmp_path / "raw"
    raw.mkdir()
    written = write_candidates(
        raw, inspected, ["lead-guitar-1"], 1.0, 120, "basic-pitch", model, ([], 0, 0)
    )
    record = json.loads((raw / written[0]["notes"]["path"]).read_text())
    assert [n["pitch"] for n in record["notes"]] == [40]
    assert (
        main(
            [
                "run",
                str(mix),
                str(tmp_path / "library"),
                "--backend",
                "auto",
                "--bpm",
                "120",
                "--first-downbeat",
                "0",
                "--stem-bundle",
                str(manifest),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    source = json.loads(Path(result["source"]).read_text())
    track = next(t for t in source["tracks"] if t["name"] == "lead-guitar-1")
    assert [note["pitch"] for note in track["model_notes"]] == [40]
    assert track["guitar_from_mix"] is True

    if producer == "direct" and companions == ["bass"]:
        from rearrange_studio.service import AnalysisOptions, StudioService

        monkeypatch.setattr(analyzer, "validate_part_assets", Mock())
        monkeypatch.setattr(
            analyzer, "transcribe_part", Mock(return_value=[NoteSpan(64, 0.1, 0.5, 0.8)])
        )
        assert (
            main(
                [
                    "run",
                    str(mix),
                    str(tmp_path / "library"),
                    "--backend",
                    "auto",
                    "--bpm",
                    "120",
                    "--first-downbeat",
                    "0",
                    "--stem-bundle",
                    str(manifest),
                    "--tsumugi-guitar",
                ]
            )
            == 0
        )
        key = json.loads(capsys.readouterr().out)["session"]
        service = StudioService(tmp_path / "library")
        try:
            state = service.detail(key)
            changed = next(t for t in state["document"]["tracks"] if t["name"] == "lead-guitar-1")
            assert changed["sha256"] == track["sha256"]
            assert changed["transcription_backend"] == "tsumugi_and_spectrum"
            assert "guitar_from_mix" not in changed
            service.reanalyze(
                key,
                state["revision"],
                AnalysisOptions("auto", bpm=120, first_downbeat=0, tsumugi_guitar=False),
            ).future.result(timeout=30)
            revised = service.detail(key)
            restored = next(
                t for t in revised["document"]["tracks"] if t["name"] == "lead-guitar-1"
            )
            assert revised["status"] == "ready", revised["error"]
            assert changed["sha256"] == restored["sha256"]
            assert restored["guitar_from_mix"] is True
            assert restored["transcription_backend"] == "basic_pitch_onnx_and_spectrum"
            assert revised["steps_per_beat"] == revised["document"]["steps_per_beat"] == 4
        finally:
            service.jobs.close()
