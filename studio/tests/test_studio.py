import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import wave
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import Mock
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import soundfile as sf

from rearrange_studio import service as studio_service
from rearrange_studio.audit import AuditLog, safe_message
from rearrange_studio.service import (
    AnalysisOptions,
    ArrangementRequest,
    Edit,
    Recording,
    StudioService,
)
from rearrange_studio.store import read
from rearrange_studio.workflow import presets
from studio import main


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Missing /secret/path; set MCOPY_PYTHON", "Missing [path]; set MCOPY_PYTHON"),
        ("Missing C:\\secret\\path.", "Missing [path]."),
        ("File unavailable at /secret/path.wav", "File unavailable at [path]"),
        ("Unchanged   message", "Unchanged message"),
    ],
)
def test_safe_message_preserves_path_punctuation(message: str, expected: str) -> None:
    assert safe_message(ValueError(message)) == expected


@pytest.mark.parametrize(
    "name", ["Takes[1]", "Takes with spaces[1]", "Takes'[1]", 'Singers\' "Private Take".wav']
)
def test_safe_message_masks_entire_quoted_filename(tmp_path: Path, name: str) -> None:
    with pytest.raises(FileNotFoundError) as error:
        (tmp_path / name).read_bytes()
    quote = repr(str(tmp_path / name))[0]
    assert safe_message(error.value) == f"[Errno 2] No such file or directory: {quote}[path]{quote}"


def test_safe_message_keeps_diagnostic_after_trailing_backslash(tmp_path: Path) -> None:
    missing = f"{tmp_path}/missing\\"
    with pytest.raises(argparse.ArgumentTypeError) as error:
        argparse.FileType("rb")(missing)
    assert safe_message(error.value) == (
        "can't open '[path]': [Errno 2] No such file or directory: '[path]'"
    )


def test_safe_message_masks_rename_target_and_keeps_relative_text(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as error:
        (tmp_path / "take").rename(tmp_path / "take-private.wav")
    assert safe_message(error.value) == (
        "[Errno 2] No such file or directory: '[path]' -> '[path]'"
    )
    with pytest.raises(FileNotFoundError) as error:
        Path("directory").read_bytes()
    assert safe_message(error.value) == ("[Errno 2] No such file or directory: '[path]'")


def test_safe_message_masks_file_name_inside_wrapped_message(tmp_path: Path) -> None:
    missing = tmp_path / 'Singers\' "Private Take".wav'
    with pytest.raises(argparse.ArgumentTypeError) as error:
        argparse.FileType("rb")(str(missing))
    message = safe_message(error.value)
    assert "Private" not in message and message.startswith("can't open ")


def test_safe_message_stops_on_a_cyclic_cause(tmp_path: Path) -> None:
    error = FileNotFoundError(2, "No such file or directory", str(tmp_path / "take"))
    error.__cause__ = error
    assert safe_message(error) == "[Errno 2] No such file or directory: '[path]'"
    AuditLog(tmp_path).record("job", "analyze", "failed", error=error)
    assert "[path]" in (tmp_path / "audit.jsonl").read_text()


def test_safe_message_keeps_punctuation_outside_quoted_path() -> None:
    error = ValueError("Missing '/secret/Takes[1].'; set MCOPY_PYTHON")
    assert safe_message(error) == "Missing '[path]'; set MCOPY_PYTHON"


def test_repository_revision_and_failure_survive_restart(tmp_path: Path) -> None:
    service = StudioService(tmp_path)
    demo = service.demo()
    demo.future.result(timeout=30)
    state = service.detail(demo.key)
    source = service.repo.folder(demo.key) / state["source"]
    original = source.read_bytes()
    change: Edit = {"bar": 2, "id": "tail", "cells": [[52], [], [], []], "required": True}
    profile = presets()["two-keys"]
    job = service.render(demo.key, ArrangementRequest(1, profile, [change]))
    job.future.result(timeout=60)
    revised = service.detail(demo.key)
    assert revised["status"] == "ready", revised["error"]
    record = revised["arrangements"][0]
    score = service.repo.artifact(demo.key, "score.pdf", record["id"])
    assert score.read_bytes().startswith(b"%PDF")
    with pytest.raises(RuntimeError):
        service.render(demo.key, ArrangementRequest(1, profile, []))
    bad = service.render(demo.key, ArrangementRequest(2, {}, []))
    bad.future.result(timeout=30)
    service.jobs.close()
    restored = StudioService(tmp_path)
    failed = restored.detail(demo.key)
    assert failed["status"] == "failed"
    assert failed["revision"] == 2
    assert source.read_bytes() == original
    assert record == failed["arrangements"][0]
    repaired = restored.render(demo.key, ArrangementRequest(2, presets()["two-guitars"], []))
    repaired.future.result(timeout=60)
    repaired_state = restored.detail(demo.key)
    assert repaired_state["revision"] == 3
    new_id = Path(repaired_state["source"]).parent.name
    assert new_id != record["id"]
    assert [item["id"] for item in repaired_state["arrangements"]] == [record["id"], new_id]
    restored.jobs.close()
    events = [json.loads(s) for s in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert any(e["status"] == "failed" and e["error_type"] for e in events)
    assert [e["revision"] for e in events if e["status"] == "ready"] == [1, 2, 3]


def test_queue_and_duplicate_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = Event()
    service = StudioService(tmp_path)

    def fake(directory: Path, state: dict) -> dict:
        assert gate.wait(timeout=15)
        return {"revision": 1}

    monkeypatch.setattr(studio_service, "analyze", fake)
    jobs = [service.demo() for _ in range(4)]
    try:
        with pytest.raises(RuntimeError):
            service.retry(jobs[0].key)
        before = set(tmp_path.iterdir())
        with pytest.raises(RuntimeError, match="queue"):
            service.demo()
        stream = BytesIO(b"unread upload")
        with pytest.raises(RuntimeError, match="queue"):
            service.import_audio(Recording("reference.wav", stream), [], AnalysisOptions())
        assert stream.tell() == 0
        assert set(tmp_path.iterdir()) == before
        pending = service.library()
        assert len(pending) == 4
        assert {item["id"] for item in pending} == {job.key for job in jobs}
        assert {item["status"] for item in pending} == {"analyzing"}
    finally:
        gate.set()
        service.jobs.close()


def test_import_validation_and_audited_errors(tmp_path: Path) -> None:
    service = StudioService(tmp_path)
    try:
        assert presets()["six-piece"]["players"]
        with pytest.raises(ValueError, match="supported audio"):
            service.import_audio(Recording("bad.exe", BytesIO(b"x")), [], AnalysisOptions())
        for lookup in (service.repo.folder, service.detail):
            with pytest.raises(KeyError):
                lookup("unknown")
        job = service.demo()
        job.future.result(timeout=30)
        audio = service.repo.artifact(job.key, "Reference")
        assert audio.read_bytes()[:4] == b"RIFF"
        with pytest.raises(KeyError):
            service.repo.artifact(job.key, "session.json", "unknown")
        with pytest.raises(RuntimeError):
            service.render(job.key, ArrangementRequest(0, {}, []))
        assert service.detail(job.key)["document"]["title"] == "Window Steps"
    finally:
        service.jobs.close()
    operations = {
        json.loads(s)["operation"] for s in (tmp_path / "audit.jsonl").read_text().splitlines()
    }
    assert "import" in operations


def test_cli_input_failure_is_audited(tmp_path: Path) -> None:
    library = tmp_path / "library"
    assert main(["run", str(tmp_path / "missing.wav"), str(library)]) == 1
    assert read(library / "audit.jsonl")["operation"] == "cli"


@pytest.fixture
def recording_flac(tmp_path: Path) -> Path:
    audio = tmp_path / "audio.flac"
    tone = 0.3 * np.sin(np.arange(44100) * (2 * np.pi * 220 / 44100))
    sf.write(audio, np.column_stack((tone, tone)), 44100)
    return audio


def test_cli_timeline_title_survives_reanalysis(tmp_path: Path, recording_flac: Path) -> None:
    full_title = "Prepared recording " + "a" * 120
    title = full_title[:120]
    digest = hashlib.sha256(recording_flac.read_bytes()).hexdigest()
    timeline = {
        "coordinate_system": "prepared-audio-seconds",
        "tempo": 120,
        "tempo_source": "user",
        "tempo_candidates": [],
        "beats_per_bar": 2,
        "steps_per_beat": 2,
        "first_downbeat": {"seconds": 0.0, "method": "user"},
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
        "sections": [],
        "section_basis": "Test timeline",
    }
    timeline_bytes = json.dumps(timeline, sort_keys=True, separators=(",", ":")).encode()
    revision = hashlib.sha256(timeline_bytes).hexdigest()
    manifest = recording_flac.with_name("manifest.json")
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "title": full_title,
                "recording_id": digest,
                "timeline_revision": revision,
                "source": {
                    "kind": "prepared",
                    "identity_basis": "prepared-sha256",
                    "boundary_verified": True,
                    "gain_db": 0,
                    "trim_offset_seconds": 0.0,
                    "trim_end_seconds": 1.0,
                },
                "audio": {
                    "path": recording_flac.name,
                    "sha256": digest,
                    "duration_seconds": 1.0,
                    "frames": 44100,
                    "sample_rate": 44100,
                    "channels": 2,
                },
                "timeline": timeline,
            }
        )
    )
    library = tmp_path / "library"
    cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "studio",
            "run",
            str(manifest),
            str(library),
            "--backend",
            "dsp",
            "--profile",
            "two-keys",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(cli.stdout)
    score = Path(result["arrangement"]) / "score.musicxml"
    source = read(Path(result["source"]))
    assert source["recording_id"] == digest
    assert source["timeline_revision"] == revision
    assert source["steps_per_beat"] == timeline["steps_per_beat"]
    assert source["timeline"] == timeline["bars"]
    assert source["title"] == ET.parse(score).findtext("work/work-title") == title

    service = StudioService(library)
    try:
        key = result["session"]
        state = service.detail(key)
        assert state["title"] == title
        service.reanalyze(key, state["revision"], AnalysisOptions("dsp", 2, 135, 0)).future.result(
            timeout=30
        )
        revised = service.detail(key)
        assert revised["status"] == "ready", revised["error"]
        assert revised["prepared_reference"] is None
        assert revised["document"]["tempo"] == 135
        assert revised["steps_per_beat"] == revised["document"]["steps_per_beat"] == 2
        assert revised["title"] == revised["document"]["title"] == title
        assert read(Path(result["source"])) == source
        request = ArrangementRequest(revised["revision"], presets()["two-keys"], [])
        service.render(key, request).future.result(timeout=60)
        rendered = service.detail(key)
        assert rendered["status"] == "ready", rendered["error"]
        later_score = service.repo.artifact(
            key, "score.musicxml", rendered["arrangements"][-1]["id"]
        )
        assert ET.parse(later_score).findtext("work/work-title") == title
    finally:
        service.jobs.close()


@pytest.mark.parametrize(
    ("bpm", "requested_grid", "result_grid", "retain_clock"),
    [(130, None, 4, False), (120, 2, 2, False), (120, 4, 4, True), (120, None, 4, True)],
)
def test_preupgrade_prepared_session_uses_effective_grid(
    tmp_path: Path, bpm: int, requested_grid: int | None, result_grid: int, retain_clock: bool
) -> None:
    fixture = Path(__file__).parent / "fixtures" / "legacy_prepared_session"
    legacy = read(fixture / "session.json")
    key = legacy["id"]
    library = tmp_path / "library"
    folder = library / key
    old_source = folder / legacy["source"]
    old_source.parent.mkdir(parents=True)
    shutil.copyfile(fixture / "session.json", folder / "session.json")
    shutil.copyfile(fixture / "source.json", old_source)
    reference = folder / legacy["inputs"]["mix"]
    with wave.open(str(reference), "wb") as stream:
        stream.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
        stream.writeframes(b"".join(struct.pack("<h", (i % 200 - 100) * 40) for i in range(88200)))
    assert (
        hashlib.sha256(reference.read_bytes()).hexdigest()
        == (legacy["prepared_reference"]["audio"]["sha256"])
    )
    mix = old_source.parent / read(old_source)["mix_path"]
    mix.parent.mkdir()
    shutil.copyfile(reference, mix)
    original = old_source.read_bytes()
    service = StudioService(library)
    try:
        state = service.detail(key)
        assert state["steps_per_beat"] == 2
        assert state["document"]["steps_per_beat"] == 4
        assert state["prepared_reference"]["timeline"]["steps_per_beat"] == 4
        service.reanalyze(
            key,
            state["revision"],
            AnalysisOptions("dsp", bpm=bpm, first_downbeat=0, steps_per_beat=requested_grid),
        ).future.result(timeout=30)
        revised = service.detail(key)
        assert revised["status"] == "ready", revised["error"]
        assert revised["revision"] == 2
        assert revised["steps_per_beat"] == revised["document"]["steps_per_beat"] == result_grid
        assert revised["document"]["tempo"] == bpm
        assert bool(revised["prepared_reference"]) is retain_clock
        if retain_clock:
            assert revised["document"]["timeline"] == state["document"]["timeline"]
        assert old_source.read_bytes() == original
    finally:
        service.jobs.close()


@pytest.mark.parametrize(
    ("status", "detail"),
    [
        ("checkpoint_absent", "missing-nmp.onnx"),
        ("runtime_absent", "onnxruntime"),
        ("ready", None),
        ("dsp_requested", None),
        ("no_eligible_instrument", None),
        ("custom_transcriber", None),
    ],
)
def test_cli_note_model_status(
    tmp_path: Path,
    recording_flac: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    detail: str | None,
) -> None:
    from acoustic import analysis, analyzer
    from acoustic.transcription import GridTranscriber

    checkpoint = tmp_path / "missing-nmp.onnx"
    if status != "checkpoint_absent":
        checkpoint.write_bytes(b"fake checkpoint")
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    find_spec = analyzer.importlib.util.find_spec
    if status == "runtime_absent":
        monkeypatch.setattr(
            analyzer.importlib.util,
            "find_spec",
            lambda name: None if name == "onnxruntime" else find_spec(name),
        )
    monkeypatch.setattr(
        analyzer, "BasicPitch", Mock(return_value=Mock(predict=Mock(return_value=[])))
    )
    if status == "custom_transcriber":
        monkeypatch.setattr(
            analysis, "AudioAnalyzer", lambda: analyzer.AudioAnalyzer(transcriber=GridTranscriber())
        )
    backend = "dsp" if status == "dsp_requested" else "auto"
    stem = "drums" if status == "no_eligible_instrument" else "guitar"
    assert (
        main(
            [
                "run",
                str(recording_flac),
                str(tmp_path / "library"),
                "--backend",
                backend,
                "--bpm",
                "120",
                "--first-downbeat",
                "0",
                "--profile",
                "two-keys",
                "--stem",
                f"{stem}={recording_flac}",
            ]
        )
        == 0
    )
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert set(result) == {"session", "source", "arrangement"}
    source = read(Path(result["source"]))
    assert source["title"] == recording_flac.stem
    assert source["note_model_status"] == status
    assert (Path(result["arrangement"]) / "score.musicxml").is_file()
    service = StudioService(tmp_path / "library")
    try:
        key = result["session"]
        state = service.detail(key)
        original = service.repo.folder(key) / state["original_source"]
        document = read(original)
        assert (
            service.repo.artifact(key, "Reference")
            == (original.parent / document["mix_path"]).resolve()
        )
        track = next(item for item in document["tracks"] if item["name"] == stem)
        assert service.repo.artifact(key, stem) == (original.parent / track["path"]).resolve()
        assert state["document"]["note_model_status"] == status
    finally:
        service.jobs.close()
    if detail:
        assert err.count("Warning:") == 1
        assert "Basic Pitch" in err and "simpler" in err and detail in err
        if status == "checkpoint_absent":
            assert str(checkpoint) in err
    else:
        assert "Warning:" not in err


def test_uploaded_audio_reanalysis_keeps_published_variant(tmp_path: Path) -> None:
    from rearrange_studio.demo import demo_source

    sample = tmp_path / "sample"
    sample.mkdir()
    demo_source(sample)
    service = StudioService(tmp_path / "library")
    options = AnalysisOptions("dsp", 4, 104, 0.125)
    with (sample / "reference.wav").open("rb") as stream:
        job = service.import_audio(Recording("Passage.wav", stream), [], options)
    try:
        job.future.result(timeout=30)
        state = service.detail(job.key)
        assert state["status"] == "ready", state["error"]
        assert state["steps_per_beat"] == state["document"]["steps_per_beat"] == 4
        assert state["document"]["first_downbeat"]["seconds"] == pytest.approx(0.125)
        service.render(job.key, ArrangementRequest(1, presets()["two-keys"], [])).future.result(
            timeout=60
        )
        first = service.detail(job.key)
        assert first["revision"] == 2, first["error"]
        variant = first["arrangements"][0]
        old_source = service.repo.artifact(job.key, "source.json", variant["id"])
        old_audio = (old_source.parent / read(old_source)["mix_path"]).resolve()
        assert old_audio.is_file()
        service.reanalyze(job.key, 2, AnalysisOptions("dsp", 3, 100, 0.3, 4)).future.result(
            timeout=30
        )
        second = service.detail(job.key)
        assert second["revision"] == 3, second["error"]
        assert second["analysis_id"] != state["analysis_id"]
        assert second["document"]["beats_per_bar"] == 3
        assert second["document"]["first_downbeat"]["seconds"] == pytest.approx(0.3)
        assert service.repo.artifact(job.key, "source.json", variant["id"]) == old_source
        assert old_audio.is_file()
        assert second["arrangements"] == first["arrangements"]
        assert second["document"]["steps_per_beat"] == 4
        assert len(second["analyses"]) == 2
        assert [archived["revision"] for archived in second["analyses"]] == [1, 3]
        for archived in second["analyses"]:
            midi = service.repo.analysis_file(job.key, archived["id"], "mix")
            assert midi.suffix == ".mid"
            assert midi.read_bytes().startswith(b"MThd")
        with pytest.raises(KeyError):
            service.repo.analysis_file(job.key, first["analysis_id"], "../session.json")
        assert (old_source.parent / read(old_source)["tracks"][0]["midi_path"]).resolve().is_file()
    finally:
        service.jobs.close()


@pytest.mark.parametrize("initial_grid", [None, 1, 2, 4])
def test_reanalysis_inherits_saved_grid_and_accepts_explicit_change(
    tmp_path: Path, recording_flac: Path, initial_grid: int | None
) -> None:
    service = StudioService(tmp_path / "library")
    try:
        with recording_flac.open("rb") as audio:
            job = service.import_audio(
                Recording(recording_flac.name, audio),
                [],
                AnalysisOptions("dsp", bpm=120, first_downbeat=0, steps_per_beat=initial_grid or 2),
            )
        job.future.result(timeout=30)
        original = service.detail(job.key)
        original_file = service.repo.folder(job.key) / original["source"]
        expected = original_file.read_bytes()
        if initial_grid is None:
            # A legacy session may not save the grid field at all.
            manifest = service.repo.folder(job.key) / "session.json"
            state = read(manifest)
            state.pop("steps_per_beat")
            manifest.write_text(json.dumps(state))
        for selected, grid in [(None, initial_grid or 2), (4, 4), (2, 2)]:
            state = service.detail(job.key)
            service.reanalyze(
                job.key,
                state["revision"],
                AnalysisOptions("dsp", bpm=120, first_downbeat=0, steps_per_beat=selected),
            ).future.result(timeout=30)
            state = service.detail(job.key)
            assert state["status"] == "ready", state["error"]
            assert state["steps_per_beat"] == state["document"]["steps_per_beat"] == grid
        assert original_file.read_bytes() == expected
    finally:
        service.jobs.close()


def test_chained_stage_failure_records_cause_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = StudioService(tmp_path)
    original = studio_service.analyze

    def fail(directory: Path, state: dict) -> dict:
        try:
            raise OSError("File unavailable at /secret/path.wav")
        except OSError as exc:
            raise RuntimeError("Decode failed") from exc

    monkeypatch.setattr(studio_service, "analyze", fail)
    job = service.demo()
    job.future.result(timeout=5)
    assert service.jobs.state(job.key)["revision"] == 0
    event = service.audit.events(job.key)[-1]
    assert event["cause"] == "File unavailable at [path]"
    assert event["error_type"] == "RuntimeError"
    monkeypatch.setattr(studio_service, "analyze", original)
    service.retry(job.key).future.result(timeout=20)
    assert service.jobs.state(job.key)["revision"] == 1
    service.jobs.close()


@pytest.mark.parametrize("failure", ["audit", "state", "submit"])
def test_failed_job_admission_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from unittest.mock import Mock

    service = StudioService(tmp_path)
    job = service.demo()
    job.future.result(timeout=20)
    request = ArrangementRequest(1, presets()["two-keys"], [])
    owner, attr = {
        "audit": (service.audit, "record"),
        "state": (service.repo, "update"),
        "submit": (service.jobs.workers, "submit"),
    }[failure]
    with monkeypatch.context() as swap:
        swap.setattr(owner, attr, Mock(side_effect=OSError("Storage unavailable")))
        with pytest.raises(OSError, match="Storage unavailable"):
            service.render(job.key, request)
    assert not service.jobs.active
    assert not service.jobs.reserved
    service.render(job.key, request).future.result(timeout=60)
    assert service.detail(job.key)["revision"] == 2
    service.jobs.close()


def test_partial_bar_rejects_padded_notes(tmp_path: Path) -> None:
    from rearrange_studio.store import save

    service = StudioService(tmp_path)
    try:
        job = service.demo()
        job.future.result(timeout=20)
        state = service.detail(job.key)
        path = service.repo.folder(job.key) / state["source"]
        source = read(path)
        source["timeline"][-1]["cell_starts"] = [source["timeline"][-1]["start"]]
        source["phrases"] = [p for p in source["phrases"] if p["bar"] != 8] + [
            {
                "id": "tail",
                "bar": 8,
                "required": True,
                "role": "melody",
                "level": 1,
                "cells": [[], [], [], []],
                "cell_states": ["rest", "padding", "padding", "padding"],
            }
        ]
        save(path, source)
        original = path.read_bytes()
        edit: Edit = {"bar": 8, "id": "tail", "required": True, "cells": [[], [], [], [60]]}
        with pytest.raises(ValueError, match="padding"):
            service.render(job.key, ArrangementRequest(1, presets()["two-keys"], [edit]))
        assert path.read_bytes() == original and service.detail(job.key)["revision"] == 1
        from rearrange_studio.workflow import apply_edit

        phrase = source["phrases"][-1]
        apply_edit(phrase, [[60], [], [], []], 4, 1)
        assert phrase["cell_states"] == ["pitched", "padding", "padding", "padding"]
    finally:
        service.jobs.close()


def test_backing_staff_and_practice_manifest_preserve_same_owner(tmp_path: Path) -> None:
    from rearrange_studio.store import save

    service = StudioService(tmp_path)
    try:
        job = service.demo()
        job.future.result(timeout=20)
        state = service.detail(job.key)
        folder = service.repo.folder(job.key)
        source = read(folder / state["source"])
        source["phrases"].append(
            {
                **source["phrases"][0],
                "id": "support",
                "role": "backing",
                "cells": [[60], [], [], []],
            }
        )
        save(folder / state["source"], source)
        profile = presets()["two-keys"]
        profile["players"][0].update(can_sing_backing=True, backing_range=[48, 72], backing_level=3)
        service.render(job.key, ArrangementRequest(1, profile, [])).future.result(timeout=60)
        variant = service.detail(job.key)["arrangements"][0]
        owner = profile["players"][0]["id"]
        assert variant["staves"]["P4"] == {"owner": owner, "name": f"{owner} (backing vocals)"}
        for name in ("parts/P4.pdf", "practice/P1-minus-one.flac"):
            assert (
                service.repo.artifact(job.key, name, variant["id"]) == folder / variant["id"] / name
            )
        report = read(service.repo.artifact(job.key, "review.json", variant["id"]))
        assert {
            r["phrase"] for r in report["decisions"] if r["owner"] == owner and r["bar"] == 1
        } >= {"support", "pulse"}
        assert len(report["practice_tracks"]) == len(variant["players"]) == 3
        old = service.repo.state(job.key)
        del old["arrangements"][0]["staves"]
        save(folder / "session.json", old)
        assert service.detail(job.key)["arrangements"][0]["staves"] == variant["staves"]
        assert "staves" not in service.repo.state(job.key)["arrangements"][0]
    finally:
        service.jobs.close()


def test_reviewed_sustain_edit_keeps_original_evidence_and_unedited_ties(tmp_path: Path) -> None:
    from rearrange_studio.workflow import reviewed_source

    cells = [[60], [60], [62], [62]]
    line = {
        "id": "piano",
        "bar": 1,
        "level": 1,
        "cells": cells,
        "continuations": [[], [60], [], [62]],
        "cell_states": ["pitched"] * 4,
    }
    path = tmp_path / "source.json"
    path.write_text(json.dumps({"tempo": 120, "phrases": [line]}))
    original = path.read_bytes()
    edit = {"id": "piano", "bar": 1, "cells": [[64, 67], [60], [62], [62]], "required": True}
    state = {"source": path.name}
    assert reviewed_source(tmp_path, state, [])["phrases"] == [line]
    revised = reviewed_source(tmp_path, state, [edit, edit])
    row = revised["phrases"][0]
    assert row["original_cells"] == cells
    assert row["musician_edited_steps"] == [0]
    assert row["level"] == 2 and row["required"]
    assert row["continuations"] == [[], [], [], [62]]
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("bar", True, "phrase ID and bar"),
        ("id", "stale-take", "Unknown or incomplete"),
        ("cells", [[60], [], [128], []], "valid MIDI"),
        ("cells", [[60], [], [True], []], "valid MIDI"),
        ("required", 1, "Required must be true or false"),
    ],
)
def test_invalid_review_never_stages_a_variant(
    tmp_path: Path, field: str, value: object, message: str
) -> None:
    from rearrange_studio.workflow import reviewed_source

    path = tmp_path / "input.json"
    phrase = {"bar": 1, "id": "take", "level": 1, "cells": [[60], [], [], []], "required": True}
    path.write_text(json.dumps({"tempo": 100, "phrases": [phrase]}))
    original = path.read_bytes()
    with pytest.raises(ValueError, match=message):
        reviewed_source(tmp_path, {"source": path.name}, [{**phrase, field: value}])
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == original


def test_analysis_midi_stays_bound_to_its_original_revision(tmp_path: Path) -> None:
    from rearrange_studio.store import RunRepository

    repo = RunRepository(tmp_path)
    key, first, second = "1" * 32, "a" * 32, "b" * 32
    folder, _ = repo.create("Piano revisions", key)
    analyses = []
    for revision in (first, second):
        (folder / revision).mkdir()
        (folder / revision / "keys.mid").write_bytes(b"MThd" + revision.encode())
        tracks = {"keys": {"path": "keys.mid"}, "synth": {"path": "absent.mid"}}
        analyses.append({"id": revision, "midi": tracks})
    repo.update(folder, analysis_id=second, analyses=analyses)
    assert repo.analysis_file(key, first, "keys") == folder / first / "keys.mid"
    assert repo.analysis_file(key, second, "keys") == folder / second / "keys.mid"
    for invalid in ("", "c" * 32):
        with pytest.raises(KeyError, match="Unknown analysis"):
            repo.analysis_file(key, invalid, "keys")
    with pytest.raises(KeyError, match="Missing source artifact"):
        repo.analysis_file(key, first, "synth")
    with pytest.raises(KeyError, match="Unknown source MIDI"):
        repo.analysis_file(key, first, "guitar")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (AnalysisOptions(meter=17), "meter"),
        (AnalysisOptions(steps_per_beat=3), "steps per beat"),
        (AnalysisOptions(bpm=301), "Tempo"),
        (AnalysisOptions(first_downbeat=-0.1), "downbeat"),
        (
            AnalysisOptions(prepared_reference={"title": "Take"}, meter_map={"swing": 0.6}),
            "not both",
        ),
    ],
)
def test_bad_grid_fails_before_reading_the_mix(
    tmp_path: Path, options: AnalysisOptions, message: str
) -> None:
    service = StudioService(tmp_path)
    stream = BytesIO(b"fixture")
    try:
        with pytest.raises(ValueError, match=message):
            service.import_audio(Recording("mix.wav", stream), [], options)
        assert stream.tell() == 0 and not service.library()
        assert not service.jobs.reserved
        assert read(tmp_path / "audit.jsonl")["operation"] == "import"
    finally:
        service.jobs.close()


@pytest.mark.parametrize(
    ("labels", "limit", "reason"),
    [
        (["guitar", "guitar"], 10, "unique label"),
        (["keys", "bass"], 2, "upload limit"),
        ([f"track{i}" for i in range(9)], 10, "at most eight"),
    ],
)
def test_rejected_stems_leave_no_partial_session_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, labels: list[str], limit: int, reason: str
) -> None:
    monkeypatch.setattr(studio_service, "MAX_BYTES", limit)
    service = StudioService(tmp_path)
    stems = [(name, Recording(f"{name}.wav", BytesIO(b"x"))) for name in labels]
    try:
        with pytest.raises(ValueError, match=reason):
            service.import_audio(Recording("mix.wav", BytesIO(b"x")), stems, AnalysisOptions())
        (entry,) = service.library()
        folder = service.repo.folder(entry["id"])
        assert entry["status"] == "failed" and entry["revision"] == 0
        assert list(folder.iterdir()) == [folder / "session.json"]
        with pytest.raises(RuntimeError, match="unprocessed reference"):
            service.retry(entry["id"])
        with pytest.raises(RuntimeError, match="uploaded reference"):
            service.reanalyze(entry["id"], 0, AnalysisOptions())
    finally:
        service.jobs.close()


def test_reopening_an_unfinished_render_does_not_publish_it(tmp_path: Path) -> None:
    service = StudioService(tmp_path)
    try:
        key = "a" * 32
        folder, _ = service.repo.create("Unfinished", key)
        service.repo.update(folder, status="rendering", revision=4)
        state = service.detail(key)
        assert state["status"] == "interrupted" and state["revision"] == 4
        assert not state["arrangements"]
        assert service.repo.state(key)["status"] == "rendering"
    finally:
        service.jobs.close()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--stem", "guitar"], "NAME=PATH"),
        (["--stem", "guitar=riff.wav", "--stem-bundle", "stems.json"], "not both"),
    ],
)
def test_cli_rejects_ambiguous_stems_before_opening_audio(
    tmp_path: Path, arguments: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["run", str(tmp_path / "mix.wav"), str(tmp_path), *arguments]) == 1
    assert message in capsys.readouterr().err
    assert message in read(tmp_path / "audit.jsonl")["message"]
    assert not list(tmp_path.glob("*/session.json"))


def test_cli_reports_a_missing_music_copy_environment_without_launching_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "absent-python"
    monkeypatch.setenv("MCOPY_PYTHON", str(missing))
    assert main(["copy", "--help"]) == 1
    error = capsys.readouterr().err
    assert "MCOPY_PYTHON" in error and str(missing) not in error
