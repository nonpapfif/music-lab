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
