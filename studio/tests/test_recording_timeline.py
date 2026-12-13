"""Regression checks for the migrated timing analysis and reference preparation."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from acoustic.clock_features import RATE, _db
from acoustic.section_features import key_section_ranges
from recording_timeline import audio
from recording_timeline.bundle import prepare, timeline_hash


def test_tempo_click_track(tmp_path: Path) -> None:
    spacing = round(RATE * 0.6)
    samples = np.zeros(spacing * 24)
    click = np.random.default_rng(12).normal(0, 0.2, 300) * np.exp(-np.arange(300) / 80)
    for beat in range(24):
        samples[beat * spacing : beat * spacing + 300] = click
    path = tmp_path / "click.wav"
    sf.write(path, samples, RATE)
    timeline = prepare(tmp_path / "result", title="Click", original=path)["timeline"]
    assert timeline["tempo"] == pytest.approx(100, abs=1)
    assert timeline["tempo_source"] == "onset"
    assert timeline["bars"][2]["start"] == pytest.approx(4.8, abs=0.05)
    assert timeline["section_basis"] == "bar-activity"


@pytest.mark.parametrize("pickup", [False, True])
def test_accented_downbeat_after_leadin_or_pickup(tmp_path: Path, pickup: bool) -> None:
    first = 0.70
    samples = np.zeros(round((first + 8) * RATE))
    t = np.arange(round(0.13 * RATE)) / RATE
    for beat in range(16):
        index = round((first + beat * 0.5) * RATE)
        hz = 62 if beat % 4 == 0 else 400
        amplitude = 0.65 if beat % 4 == 0 else 0.12
        samples[index : index + len(t)] += amplitude * np.sin(2 * np.pi * hz * t) * np.exp(-t * 23)
    if pickup:
        index = round((first - 0.5) * RATE)
        samples[index : index + len(t)] = 0.06 * np.sin(2 * np.pi * 660 * t)
    path = tmp_path / "accented.wav"
    sf.write(path, samples, RATE)
    timeline = prepare(tmp_path / "result", title="Lead-in", original=path)["timeline"]
    evidence = timeline["first_downbeat"]
    assert evidence["seconds"] == pytest.approx(first, abs=0.04)
    assert evidence["method"] == "repeated_meter_accents"
    assert timeline["bars"][0]["kind"] == ("pickup" if pickup else "preroll")
    assert timeline["bars"][1]["start"] == evidence["seconds"]
    assert timeline["bars"][-1]["end"] == pytest.approx(len(samples) / RATE)


def make_tone(path: Path, rate: int = 48000) -> None:
    t = np.arange(5 * rate) / rate
    sf.write(path, 0.25 * np.sin(2 * np.pi * 220 * t), rate, subtype="PCM_16")


@pytest.mark.parametrize(
    "start,end,duration",
    [(1.0, 4.25, 3.25), (1.0, None, 4.0), (None, 4.25, 4.25), (None, 5.05, 5.0)],
)
def test_prepare_trim_and_publish(
    tmp_path: Path, start: float | None, end: float | None, duration: float
) -> None:
    original = tmp_path / "input.wav"
    make_tone(original)
    original_sha = audio.file_hash(original)
    folder = tmp_path / "reference"
    manifest = prepare(
        folder,
        title="Calibration",
        original=original,
        version="test",
        source_url="https://example.test/reference",
        start=start,
        end=end,
        bpm=120,
        first_downbeat=0,
        steps=4,
    )
    assert json.loads((folder / "manifest.json").read_text()) == manifest
    assert manifest["recording_id"] == original_sha == audio.file_hash(original)
    assert manifest["audio"]["path"] == "audio.flac"
    assert manifest["audio"]["sha256"] == audio.file_hash(folder / "audio.flac")
    assert manifest["audio"]["sample_rate"] == 44100
    assert manifest["audio"]["channels"] == 2
    assert manifest["audio"]["duration_seconds"] == pytest.approx(duration)
    # FFmpeg's default mono-to-stereo conversion attenuates each channel by sqrt(2).
    assert manifest["audio"]["peak"] == pytest.approx(0.25 * 10 ** (-4 / 20) / 2**0.5, abs=0.001)
    assert manifest["source"]["trim_offset_seconds"] == (start or 0)
    assert manifest["source"]["url"] == "https://example.test/reference"
    assert manifest["source"]["trim_end_seconds"] == pytest.approx((start or 0) + duration)
    assert manifest["source"]["boundary_verified"] == (start is not None and end is not None)
    assert manifest["timeline_revision"] == timeline_hash(manifest["timeline"])
    bars = manifest["timeline"]["bars"]
    assert bars[0]["cell_starts"][:4] == [0.0, 0.125, 0.25, 0.375]
    assert bars[-1]["end"] == pytest.approx(duration)
    with pytest.raises(FileExistsError):
        prepare(folder, title="Different", original=original)


def test_reject_invalid_timing_without_publishing(tmp_path: Path) -> None:
    original = tmp_path / "input.wav"
    make_tone(original)
    with pytest.raises(ValueError, match="Crop start"):
        prepare(tmp_path / "bad-trim", title="Invalid", original=original, start=float("nan"))
    with pytest.raises(ValueError, match="first_downbeat"):
        prepare(tmp_path / "bad-beat", title="Invalid", original=original, first_downbeat=5)
    silence = tmp_path / "silence.wav"
    sf.write(silence, np.zeros(RATE), RATE)
    with pytest.raises(ValueError, match="silent"):
        prepare(tmp_path / "bad-silence", title="Invalid", original=silence)
    assert all(not (tmp_path / name).exists() for name in ("bad-trim", "bad-beat", "bad-silence"))


@pytest.mark.parametrize("original_available", [False, True])
def test_import_existing_flac_without_resampling(tmp_path: Path, original_available: bool) -> None:
    audio_path = tmp_path / "input.flac"
    t = np.arange(88200) / 44100
    data = 0.15 * np.sin(2 * np.pi * 220 * t)
    sf.write(audio_path, np.column_stack([data, data]), 44100)
    digest = audio.file_hash(audio_path)
    metadata = {"sha256": digest, "gain_db": -4, "source_start_seconds": 31.0}
    if original_available:
        metadata["original_sha256"] = "7" * 64
        metadata["start_seconds"] = metadata.pop("source_start_seconds")
    source = tmp_path / "source.json"
    source.write_text(json.dumps(metadata))
    output = tmp_path / "imported"
    manifest = prepare(output, title="Cast", original=audio_path, prepared_source=source)
    assert manifest["source"]["trim_offset_seconds"] == 31.0
    assert manifest["source"]["identity_basis"] == (
        "original-sha256" if original_available else "prepared-sha256"
    )
    assert manifest["recording_id"] == ("7" * 64 if original_available else digest)
    assert (output / "audio.flac").read_bytes() == audio_path.read_bytes()
    metadata["sha256"] = "0" * 64
    source.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="saved SHA-256"):
        prepare(tmp_path / "tampered", title="Cast", original=audio_path, prepared_source=source)


def test_section_evidence_requires_the_same_clock(tmp_path: Path) -> None:
    original = tmp_path / "input.wav"
    make_tone(original)
    first = prepare(
        tmp_path / "first", title="Fixture", original=original, bpm=120, first_downbeat=0
    )
    sections = tmp_path / "legacy-source.json"
    phrases = [
        {
            "instrument": "guitar",
            "bar": b["bar"],
            "cells": [[60], [], [62], []],
            "continuations": [[], [], [], []],
            "relative_bar_db": -10,
            "bar_rms_dbfs": -25,
            "role": "hook",
            "required": True,
        }
        for b in first["timeline"]["bars"]
    ]
    sections.write_text(
        json.dumps(
            {
                "mix_sha256": first["audio"]["sha256"],
                "timeline": first["timeline"]["bars"],
                "phrases": phrases,
            }
        )
    )
    second = prepare(
        tmp_path / "second",
        title="Fixture",
        original=original,
        bpm=120,
        first_downbeat=0,
        section_evidence=sections,
    )
    assert second["timeline"]["section_basis"] == "bar-activity-and-phrases"
    assert second["timeline_revision"] != first["timeline_revision"]
    with pytest.raises(ValueError, match="different clock"):
        prepare(
            tmp_path / "wrong",
            title="Fixture",
            original=original,
            bpm=110,
            first_downbeat=0,
            section_evidence=sections,
        )


def test_full_song_section_revision_preserves_prepared_audio_and_bars(tmp_path: Path) -> None:
    time = np.arange(2 * RATE) / RATE
    a = 0.15 * np.sin(2 * np.pi * 220 * time)
    b = 0.3 * np.sin(2 * np.pi * 330 * time) + 0.2 * np.sin(2 * np.pi * 660 * time)
    path = tmp_path / "song.wav"
    sf.write(path, np.concatenate([np.tile(part, 8) for part in (a, b, a, b)]), RATE)
    first_folder = tmp_path / "first"
    first = prepare(first_folder, title="Song", original=path, bpm=120, first_downbeat=0)
    bars = first["timeline"]["bars"]
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(
            {
                "mix_sha256": first["audio"]["sha256"],
                "timeline": bars,
                "phrases": [
                    {
                        "instrument": "guitar",
                        "bar": bar["bar"],
                        "cells": [[60], [], [62], []],
                        "continuations": [[], [], [], []],
                        "relative_bar_db": -10,
                        "bar_rms_dbfs": -25,
                        "role": "hook",
                        "required": True,
                    }
                    for bar in bars
                ],
            }
        )
    )
    adoption = tmp_path / "adoption.json"
    adoption.write_text(
        json.dumps(
            {
                "sha256": first["audio"]["sha256"],
                "gain_db": first["source"]["gain_db"],
                "original_sha256": first["recording_id"],
            }
        )
    )
    second = prepare(
        tmp_path / "second",
        title="Song",
        original=first_folder / "audio.flac",
        prepared_source=adoption,
        bpm=120,
        first_downbeat=0,
        section_evidence=source,
    )
    assert second["recording_id"] == first["recording_id"]
    assert second["audio"]["sha256"] == first["audio"]["sha256"]
    assert second["timeline"]["bars"] == bars
    assert "spectral recurrence" in first["timeline"]["section_basis"]
    samples = audio.decode_reference(first_folder / "audio.flac")
    energies = [_db(samples[round(b["start"] * RATE) : round(b["end"] * RATE)]) for b in bars]
    assert first["timeline"]["key_sections"] == key_section_ranges(bars, energies, [])
    assert second["timeline"]["key_sections"] == key_section_ranges(
        bars, energies, json.loads(source.read_text())["phrases"]
    )
    assert "supporting phrase similarity" in second["timeline"]["section_basis"]
    assert second["timeline_revision"] != first["timeline_revision"]
    assert second["timeline"]["section_evidence_sha256"] == audio.file_hash(source)
    assert any(
        "phrase_distance" in match
        for section in second["timeline"]["sections"]
        for match in section["evidence"]["similar_passages"]
    )


def test_youtube_source_uses_the_explicit_downloader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = tmp_path / "fixture.wav"
    make_tone(original)
    watched = "https://www.youtube.com/watch?v=Example"

    def download(url: str, output: Path) -> Path:
        assert url == watched
        raw = output / "download.wav"
        raw.write_bytes(original.read_bytes())
        return raw

    monkeypatch.setattr("recording_timeline.bundle.download_youtube", download)
    folder = tmp_path / "reference"
    result = prepare(folder, title="Fixture", url=watched)
    assert result["source"]["kind"] == "youtube"
    assert result["source"]["url"] == watched
    assert audio.file_hash(folder / "download.wav") == result["recording_id"]
    with pytest.raises(ValueError, match="Only YouTube"):
        audio.download_youtube("https://example.test/watch?v=Example", tmp_path)


def test_cli_prints_manifest_location(tmp_path: Path) -> None:
    original = tmp_path / "fixture.wav"
    make_tone(original)
    destination = tmp_path / "new bundle"
    cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "recording_timeline",
            str(destination),
            "--title",
            "Fixture",
            "--input",
            str(original),
            "--bpm",
            "120",
            "--first-downbeat",
            "0",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert Path(cli.stdout.strip()) == destination / "manifest.json"


def test_prepare_ffmpeg_decodable_m4a(tmp_path: Path) -> None:
    original = tmp_path / "source.wav"
    make_tone(original, rate=44100)
    container = tmp_path / "source.m4a"
    subprocess.run(
        [
            audio.imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(original),
            "-c:a",
            "aac",
            str(container),
        ],
        check=True,
    )
    before = audio.file_hash(container)
    manifest = prepare(tmp_path / "bundle", title="AAC", original=container, start=1, end=3)
    assert manifest["recording_id"] == before == audio.file_hash(container)
    assert manifest["audio"]["duration_seconds"] == 2


def test_import_rejects_inconsistent_gain_and_duration(tmp_path: Path) -> None:
    original = tmp_path / "input.wav"
    make_tone(original)
    reference = tmp_path / "reference"
    prepare(reference, title="Fixture", original=original)
    audio_file = reference / "audio.flac"
    metadata = tmp_path / "source.json"
    saved = {
        "sha256": audio.file_hash(audio_file),
        "gain_db": -4,
        "source_start_seconds": 31.0,
        "source_end_seconds": 36.0,
        "boundary_basis": "Historical boundary evidence",
        "in_song_mv_sound_effects_removed": False,
    }
    metadata.write_text(json.dumps(saved))
    accepted = prepare(
        tmp_path / "accepted", title="Fixture", original=audio_file, prepared_source=metadata
    )["source"]
    assert accepted["boundary_basis"] == saved["boundary_basis"]
    assert accepted["in_song_mv_sound_effects_removed"] is False
    for field, value, error in [
        ("gain_db", float("inf"), "Invalid imported gain"),
        ("source_end_seconds", 37, "Saved trim end"),
        ("version", 12, "source.version must be text"),
    ]:
        metadata.write_text(json.dumps(saved | {field: value}))
        with pytest.raises(ValueError, match=error):
            prepare(
                tmp_path / "rejected",
                title="Fixture",
                original=audio_file,
                prepared_source=metadata,
            )


def test_trim_offset_uses_the_original_sample_clock(tmp_path: Path) -> None:
    original = tmp_path / "input.wav"
    rate = 8000
    t = np.arange(2 * rate) / rate
    sf.write(original, 0.2 * np.sin(2 * np.pi * 220 * t), rate)
    manifest = prepare(
        tmp_path / "bundle",
        title="Low-rate source",
        original=original,
        start=0.10006,
        bpm=120,
    )
    source = manifest["source"]
    assert source["requested_trim_start_seconds"] == 0.10006
    assert source["trim_offset_seconds"] == 0.1
    assert source["trim_end_seconds"] == pytest.approx(2, abs=1 / 44100)


def test_trim_preserves_the_exact_stereo_sample_slice(tmp_path: Path) -> None:
    rate = 44100
    first, last = 5513, 38517
    samples = np.random.default_rng(13).uniform(-0.25, 0.25, (rate, 2)).astype(np.float32)
    original = tmp_path / "stereo.wav"
    sf.write(original, samples, rate, subtype="FLOAT")

    output = tmp_path / "bundle"
    manifest = prepare(
        output, title="Stereo trim", original=original, start=first / rate, end=last / rate, bpm=120
    )
    decoded, decoded_rate = sf.read(output / manifest["audio"]["path"], always_2d=True)
    assert decoded_rate == rate
    gain = 10 ** (manifest["source"]["gain_db"] / 20)
    np.testing.assert_allclose(decoded, samples[first:last] * gain, rtol=0, atol=2e-5)


def test_declared_pickup_swing_and_final_beat_survive_cli_retry(tmp_path: Path) -> None:
    from stem_analysis import inspect_timeline

    original = tmp_path / "fixture.wav"
    make_tone(original, 44100)
    output = tmp_path / "new recording"
    mapping = tmp_path / "meter.json"
    args = [
        sys.executable,
        "-m",
        "recording_timeline",
        str(output),
        "--title",
        "Swing",
        "--input",
        str(original),
        "--start",
        "1",
        "--end",
        "4.5",
        "--steps-per-beat",
        "4",
        "--meter-map",
        str(mapping),
    ]
    beats = [0.25, 0.75, 1.25, 1.75, 2.25, 2.75]
    mapping.write_text(json.dumps({"beat_times": [*beats, 3.5]}))
    failed = subprocess.run(args, check=False, capture_output=True, text=True)
    assert failed.returncode != 0 and not failed.stdout and "beat" in failed.stderr
    assert not output.exists() and not list(tmp_path.glob(".recording-*"))

    mapping.write_text(
        json.dumps(
            {
                "beat_times": beats,
                "changes": [{"measure": 2, "beats": 2}],
                "swing": 2 / 3,
            }
        )
    )
    done = subprocess.run(args, capture_output=True, text=True, check=True)
    assert Path(done.stdout.strip()) == output / "manifest.json"
    moved = output.rename(tmp_path / "노래")
    result = inspect_timeline(moved / "manifest.json")
    assert Path(result["audio_path"]) == moved.resolve() / "audio.flac"
    assert result["audio"]["path"] == "audio.flac"
    assert result["source"]["trim_offset_seconds"] == 1
    clock = result["timeline"]
    assert (clock["tempo"], clock["tempo_source"]) == (120, "user")
    assert clock["first_downbeat"]["seconds"] == 0.25
    pickup, first, last = clock["bars"]
    assert pickup["kind"] == "pickup"
    assert (first["bar"], first["beats_per_bar"], last["beats_per_bar"]) == (2, 4, 2)
    assert first["beats"] + last["beats"] == beats
    assert first["beat_clock"] == last["beat_clock"] == "declared"
    assert last["cell_starts"][-4:] == pytest.approx([2.75, 3, 3.25, 3.375])
    assert last["end"] == result["audio"]["duration_seconds"] == 3.5
    for section in clock["sections"]:
        assert section["start"] == clock["bars"][section["start_bar"] - 1]["start"]
        assert section["end"] == clock["bars"][section["end_bar"] - 1]["end"]


def test_live_grid_distinguishes_worker_faults_from_unusable_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from acoustic.live_beat_worker import MODEL_SHA256, MODEL_VERSION
    from recording_timeline import live_clock
    from stem_analysis import inspect_timeline

    beats = [0.25, 0.75, 1.25, 1.8, 2.3, 2.75, 3.25, 3.75, 4.25, 4.75, 5.25]
    samples = np.zeros(RATE * 6)
    t = np.arange(1200) / RATE
    for beat in beats:
        start = round(beat * RATE)
        samples[start : start + len(t)] = 0.5 * np.sin(2 * np.pi * 110 * t) * np.exp(-60 * t)
    path = tmp_path / "clicks.wav"
    sf.write(path, samples, RATE)
    output = tmp_path / "live"
    checkpoint = tmp_path / "models/transcription/beat_this-final0.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    monkeypatch.setenv("MCOPY_ASSETS_ROOT", str(tmp_path))
    monkeypatch.setenv("MCOPY_BEAT_PYTHON", str(tmp_path / "unavailable"))
    with pytest.raises(FileNotFoundError, match="Beat This requires"):
        prepare(output, title="Live", original=path, live_clock="auto")
    assert not output.exists()

    runtime = tmp_path / "mock-worker"
    runtime.touch()
    monkeypatch.setenv("MCOPY_BEAT_PYTHON", str(runtime))
    receipt = {
        "raw_beats": beats,
        "raw_downbeats": beats[1::3],
        "model_version": MODEL_VERSION,
        "model_sha256": MODEL_SHA256,
    }

    def worker(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert args[0] == str(runtime)
        assert Path(args[-2]).name == "audio.flac"
        assert Path(args[-1]) == checkpoint
        return subprocess.CompletedProcess(args, code, json.dumps(reply), "log\nworker failed\n")

    monkeypatch.setattr(live_clock, "subprocess", SimpleNamespace(run=worker))
    for code, reply, mode, error, message in [
        (7, receipt, "auto", RuntimeError, "worker failed"),
        (0, receipt | {"model_sha256": "0" * 64}, "auto", ValueError, "receipt"),
        (0, receipt | {"raw_downbeats": []}, "beat-this", ValueError, "coherent"),
    ]:
        with pytest.raises(error, match=message):
            prepare(output, title="Live", original=path, live_clock=mode, meter=3)
        assert not output.exists() and not list(tmp_path.glob(".recording-*"))

    code, reply = 0, receipt
    prepare(output, title="Live", original=path, live_clock="auto", meter=3)
    result = inspect_timeline(output / "manifest.json")
    clock = result["timeline"]
    assert (clock["tempo_source"], clock["tempo"], clock["beats_per_bar"]) == ("beat-this", 120, 3)
    evidence = clock["first_downbeat"]
    assert evidence["model_sha256"] == MODEL_SHA256
    assert evidence["model_version"] == MODEL_VERSION
    assert evidence["uncertain"] is True
    assert evidence["observed_pickup_beats"] == [0.25]
    bars = clock["bars"]
    assert bars[0]["kind"] == "pickup" and bars[0]["end"] == 0.75
    assert bars[1]["cell_starts"] == pytest.approx([0.75, 1, 1.25, 1.525, 1.8, 2.05])
    assert [t for bar in bars[1:] for t in bar["beats"]] == [*beats[1:], 5.75]
    assert bars[-1]["end"] == 6


def test_auto_abstains_on_short_tone_but_manual_override_still_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MCOPY_ASSETS_ROOT", str(tmp_path))
    monkeypatch.delenv("MCOPY_BEAT_PYTHON", raising=False)
    path = tmp_path / "tone.wav"
    make_tone(path)
    automatic = prepare(tmp_path / "auto", title="Tone", original=path, end=0.15, live_clock="auto")
    assert automatic["timeline"]["tempo_source"] == "fallback"
    assert automatic["timeline"]["tempo"] == 120
    manual = prepare(
        tmp_path / "manual", title="Tone", original=path, end=0.15, live_clock="beat-this", bpm=90
    )
    assert manual["timeline"]["tempo_source"] == "user"
    assert manual["timeline"]["tempo"] == 90
    assert automatic["audio"]["sha256"] == manual["audio"]["sha256"]
    assert automatic["timeline_revision"] != manual["timeline_revision"]


def test_music_copy_import_and_measurement_sidecar_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recording_timeline import measurements
    from recording_timeline.legacy import prepare_legacy_audio
    from stem_analysis import inspect_timeline

    original = tmp_path / "source.wav"
    make_tone(original)
    prepared = tmp_path / "old.flac"
    metadata = prepare_legacy_audio(original, prepared, start=1, end=4)
    source = tmp_path / "source.json"
    source.write_text(json.dumps(metadata))
    folder = tmp_path / "recording"
    before = prepared.read_bytes()

    def measure(path: Path) -> dict:
        assert path.read_bytes() == before
        return {"estimated_bpm": candidate, "meter_verified": False}

    monkeypatch.setattr(measurements, "measure", measure)
    candidate = float("nan")
    with pytest.raises(ValueError):
        prepare(
            folder,
            title="Old",
            original=prepared,
            prepared_source=source,
            legacy_measurements=True,
            bpm=90,
        )
    assert not folder.exists() and not list(tmp_path.glob(".recording-*"))
    candidate = 115.0
    prepare(
        folder,
        title="Old",
        original=prepared,
        prepared_source=source,
        legacy_measurements=True,
        bpm=90,
    )
    inspected = inspect_timeline(folder / "manifest.json")
    assert inspected["recording_id"] == audio.file_hash(original)
    assert inspected["source"]["trim_offset_seconds"] == 1
    assert inspected["source"]["trim_end_seconds"] == 4
    assert inspected["timeline"]["tempo"] == 90
    assert (folder / "audio.flac").read_bytes() == prepared.read_bytes() == before
    sidecar = json.loads((folder / "measurements.json").read_text())
    assert sidecar["source_sha256"] == audio.file_hash(prepared)
    assert sidecar["estimated_bpm"] == candidate


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"bpm": 301}, "bpm"),
        ({"meter": 0}, "meter"),
        ({"steps": 3}, "steps"),
        ({"live_clock": "unknown"}, "live grid"),
        ({"start": 0.5, "end": 0.500001}, "samples"),
        ({"prepared_source": Path("source.json"), "start": 0}, "without a new trim"),
    ],
)
def test_bad_preparation_request_leaves_no_partial_output(
    tmp_path: Path, options: dict, reason: str
) -> None:
    path = tmp_path / "input.wav"
    make_tone(path)
    with pytest.raises(ValueError, match=reason):
        prepare(tmp_path / "new", title="Fixture", original=path, **options)
    assert list(tmp_path.iterdir()) == [path]


def test_source_selection_rejects_conflicting_provenance(tmp_path: Path) -> None:
    output = tmp_path / "new"
    with pytest.raises(ValueError, match="exactly one"):
        prepare(output, title="Missing")
    with pytest.raises(ValueError, match="provenance"):
        prepare(output, title="Two URLs", url="url", source_url="source")
    with pytest.raises(ValueError, match="title"):
        prepare(output, title=" ", original=tmp_path / "input.wav")
    assert not output.exists()


def test_prepared_import_rejects_wrong_format_offset_or_identity(tmp_path: Path) -> None:
    path = tmp_path / "tone.flac"
    make_tone(path, 44100)
    source = tmp_path / "source.json"
    data, rate = sf.read(path)
    cases: list[tuple[dict, str]] = [
        ({}, "stereo"),
        ({"start_seconds": -1}, "offset"),
        ({"original_sha256": "unknown"}, "original"),
    ]
    for changes, message in cases:
        if changes:
            sf.write(path, np.column_stack((data, data)), rate)
        metadata = {"sha256": audio.file_hash(path), "gain_db": -4, **changes}
        source.write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match=message):
            prepare(tmp_path / "new", title="Old", original=path, prepared_source=source)
        assert not (tmp_path / "new").exists()


def test_downloaded_reference_preserves_the_native_clock_and_source_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    url = "https://youtu.be/Fixture"
    source = tmp_path / "fixture.wav"
    make_tone(source, RATE)
    samples, _ = sf.read(source)
    np.testing.assert_allclose(audio.decode_reference(source), samples, atol=1e-7)

    def download(args: list[str], **kwargs: object) -> None:
        assert args[-1] == url
        target = Path(args[args.index("--output") + 1]).parent / "download.wav"
        target.write_bytes(source.read_bytes())

    fake = SimpleNamespace(run=download, DEVNULL=subprocess.DEVNULL)
    monkeypatch.setattr(audio, "subprocess", fake)
    downloaded = audio.download_youtube(url, tmp_path)
    assert downloaded == tmp_path / "download.wav"
    assert audio.file_hash(downloaded) == audio.file_hash(source)


def test_never_publish_audio_changed_during_render_or_prepared_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    original = tmp_path / "input.wav"
    make_tone(original)
    output = tmp_path / "recording"
    inspect = audio.inspect_audio

    def replace_original(path: Path) -> dict:
        result = inspect(path)
        if path.name == "audio.flac":
            make_tone(original, 44100)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(audio, "inspect_audio", replace_original)
        with pytest.raises(ValueError, match="Source changed"):
            prepare(output, title="Tone", original=original)
    assert not output.exists() and not list(tmp_path.glob(".recording-*"))

    prepare(output, title="Tone", original=original)
    flac = output / "audio.flac"
    source = tmp_path / "source.json"
    digest = audio.file_hash(flac)
    source.write_text(json.dumps({"sha256": digest, "gain_db": -4}))

    def incomplete_copy(source: Path, target: Path) -> None:
        target.write_bytes(source.read_bytes()[:42])

    monkeypatch.setattr(
        "recording_timeline.bundle.shutil", SimpleNamespace(copyfile=incomplete_copy)
    )
    imported = tmp_path / "imported"
    with pytest.raises(ValueError, match="changed during import"):
        prepare(imported, title="Copy", original=flac, prepared_source=source)
    assert not imported.exists() and not list(tmp_path.glob(".recording-*"))
    assert audio.file_hash(flac) == digest


def test_tiny_trim_offsets_reach_ffmpeg_without_exponents() -> None:
    from acoustic.legacy_audio import reference_flac_command

    args = reference_flac_command("ffmpeg", Path("a.wav"), Path("b.flac"), 1 / 44100, 1e-5)
    assert "e" not in args[args.index("-ss") + 1] and "e" not in args[args.index("-t") + 1]


def test_beat_map_at_exactly_300_bpm_keeps_300() -> None:
    from acoustic.rhythm import recording_grid

    x = np.zeros(int(1.6 * RATE))
    tempo, *_ = recording_grid(x, None, 4, None, 4, {"beat_times": [i / 5 for i in range(8)]})
    assert tempo == 300.0


@pytest.mark.parametrize("mapping", [{}, {"swing": 0.6}, {"changes": [{"measure": 1, "beats": 3}]}])
def test_live_grid_rejects_a_meter_map_without_beat_times(tmp_path: Path, mapping: dict) -> None:
    source = tmp_path / "tone.wav"
    t = np.arange(5 * 44100) / 44100
    sf.write(source, np.stack([np.sin(2 * np.pi * 220 * t)] * 2, 1) * 0.3, 44100)
    with pytest.raises(ValueError, match="beat_times"):
        prepare(
            tmp_path / "out", title="T", original=source, live_clock="beat-this", meter_map=mapping
        )


def test_live_grid_with_bpm_keeps_manual_clock_and_meter_map(tmp_path: Path) -> None:
    source = tmp_path / "tone.wav"
    t = np.arange(5 * 44100) / 44100
    sf.write(source, np.stack([np.sin(2 * np.pi * 220 * t)] * 2, 1) * 0.3, 44100)
    result = prepare(
        tmp_path / "out",
        title="T",
        original=source,
        bpm=120,
        live_clock="beat-this",
        meter_map={"swing": 0.6},
    )
    assert result["timeline"]["tempo"] == 120
