"""Pitch and envelope evidence must mark only the realized guitar attack."""

import json
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf
from pypdf import PdfReader

from acoustic import analyzer
from acoustic.features import RATE, Audio
from acoustic.guitar_techniques import LEGACY_METHOD, METHOD, STRICT_METHOD, detect, project
from acoustic.media import EvidenceTrack, _digest
from acoustic.note_model import NoteSpan
from arrangement.allocation import arrange, parts
from arrangement.domain import Record
from arrangement.score.clock import ScoreClock
from arrangement.score.guitar_marks import guitar_marks
from arrangement.score.notation import score_xml
from arrangement.score.tablature import tab_pdf, tab_xml
from rearrange_studio.service import AnalysisOptions, ArrangementRequest, StudioService
from rearrange_studio.workflow import presets
from recording_timeline.bundle import prepare
from research.guitar_dead_note import onset_refs, prepare_controls
from research.guitar_technique import count, pairs
from research.guitar_technique_score import CachedBasicPitch
from studio import main


@pytest.mark.parametrize(
    ("kind", "expected"),
    [("normal", []), ("vibrato", []), ("tremolo", []), ("palm", ["palm_mute"])],
)
def test_note_linked_signal_evidence(kind: str, expected: list[str]) -> None:
    t = np.arange(RATE) / RATE
    u = np.maximum(0, t - 0.1)
    f = (
        440 * 2 ** (0.15 * np.sin(2 * np.pi * 6 * u) / 12)
        if kind == "vibrato"
        else np.full(len(t), 440.0)
    )
    env = np.exp(-u * (30 if kind == "palm" else 1)) * (t >= 0.1)
    if kind == "tremolo":
        env *= 0.6 + 0.4 * np.sin(2 * np.pi * 6 * u)
    x = 0.5 * env * np.sin(2 * np.pi * np.cumsum(f) / RATE)
    note = NoteSpan(69, 0.1, 0.25 if kind == "palm" else 0.9, 0.9)
    marks = detect(x, [note])
    assert [m["kind"] for m in marks] == expected
    assert all(m["pitch"] == note.pitch and m["start"] == note.start for m in marks)


def phrase() -> Record:
    return {
        "id": "guitar-1",
        "instrument": "guitar",
        "role": "pulse",
        "level": 2,
        "required": True,
        "cells": [[69], [69], [67], []],
        "continuations": [[], [69], [], []],
        "bar": 1,
    }


def mark(pitch: int, start: float, end: float, kind: str) -> Record:
    return {
        "pitch": pitch,
        "start": start,
        "end": end,
        "kind": kind,
        "score": 2.0,
        "attack_anchor": start,
        "method": METHOD,
    }


@pytest.mark.parametrize("alias", ["lead-guitar", "rhythm-guitar", "lead guitar"])
@pytest.mark.parametrize("profile_name", ["band-live", "six-piece", "five-piece"])
def test_named_guitar_realization_keeps_harmony_and_prints_marks(
    alias: str, profile_name: str
) -> None:
    p = phrase()
    p.update(
        role="harmony",
        base_role="harmony",
        instrument=alias,
        guitar_technique_evidence=[{"step": 2, **mark(67, 1.02, 1.2, "palm_mute")}],
    )
    source: Record = {
        "title": "Named guitar",
        "tempo": 120,
        "phrases": [{**deepcopy(p), "id": f"guitar-{bar}", "bar": bar} for bar in range(1, 4)],
        "guitar_palm_mute": True,
    }
    profile = presets()[profile_name]
    rows = arrange(source, profile)
    assert len(rows) == 3
    for row in rows:
        assert row["instrument"] == "guitar" and row["base_role"] == "harmony"
        assert row["source_instrument"] == alias
        assert "cover_role" not in row and "cover_sound" not in row
    xml = score_xml(source["title"], 120, list(parts(source, profile, rows)), rows, source)
    assert xml.count(b"P.M.") == 3
    for item in source["phrases"]:
        item["instrument"] = "guitar"
    canonical = arrange(source, profile)
    assert [{**row, "source_instrument": "guitar"} for row in rows] == canonical
    xml = score_xml(
        source["title"], 120, list(parts(source, profile, canonical)), canonical, source
    )
    assert xml.count(b"P.M.") == 3


def test_named_guitars_can_share_one_guitar_and_one_keyboard_player() -> None:
    lead = {**phrase(), "role": "harmony", "instrument": "lead-guitar"}
    rhythm = {**lead, "id": "guitar-2", "instrument": "rhythm-guitar"}
    source = {"title": "Two lines", "tempo": 120, "phrases": [lead, rhythm]}
    rows = arrange(source, presets()["band-live"])
    assert len(rows) == 2 and all(row["status"] == "assigned" for row in rows)
    assert {row["instrument"] for row in rows} == {"guitar", "keys"}


def test_source_grid_projection_rejects_collision_and_hold() -> None:
    p = phrase()
    timeline = [{"bar": 1, "cell_starts": [0, 0.5, 1, 1.5], "end": 2}]
    notes = [NoteSpan(69, 0.01, 0.95, 0.9), NoteSpan(67, 1.02, 1.2, 0.9)]
    duplicate = NoteSpan(67, 1.03, 1.24, 0.9)
    project(
        [p],
        timeline,
        [*notes, duplicate],
        [
            mark(69, 0.01, 0.95, "vibrato"),
            mark(69, 0.01, 0.95, "palm_mute"),
            mark(69, 0.5, 0.9, "palm_mute"),
            mark(67, 1.02, 1.2, "palm_mute"),
        ],
    )
    assert p["guitar_technique_evidence"] == [
        {"step": 0, **mark(69, 0.01, 0.95, "palm_mute"), "method": METHOD}
    ]


def test_realized_musicxml_and_pdf_preserve_notes_and_ties(tmp_path: Path) -> None:
    p = phrase()
    p["guitar_technique_evidence"] = [
        {"step": 0, **mark(69, 0.01, 0.95, "vibrato"), "method": METHOD},
        {"step": 2, **mark(67, 1.02, 1.2, "palm_mute"), "method": METHOD},
    ]
    source: Record = {
        "title": "Articulation",
        "tempo": 120,
        "phrases": [p],
        "guitar_palm_mute": True,
    }
    profile = {
        "name": "Guitar",
        "players": [
            {
                "id": "Guitar",
                "instrument": "guitar",
                "roles": ["pulse"],
                "level": 3,
                "range": [40, 85],
                "polyphony": 5,
                "simplify": True,
            }
        ],
    }
    base = deepcopy(source)
    base["phrases"][0].pop("guitar_technique_evidence")
    decisions = arrange(source, profile)
    assert decisions == arrange(base, profile)
    tracks = list(parts(source, profile, decisions))
    xml = score_xml(source["title"], 120, tracks, decisions, source, part_only=True)
    tab = tab_xml(xml, "guitar")
    assert [el.text for el in ET.fromstring(tab).findall(".//other-technical")] == ["P.M."]
    xml_root = ET.fromstring(xml)
    for tech in xml_root.findall(".//technical"):
        for el in tech.findall("other-technical"):
            tech.remove(el)
    ET.indent(xml_root)
    original = ET.fromstring(score_xml(source["title"], 120, tracks, decisions, base, True))
    ET.indent(original)
    assert ET.tostring(xml_root) == ET.tostring(original)
    pdf = tmp_path / "tab.pdf"
    tab_pdf(source, tracks[0][0], decisions, ScoreClock.from_source(source, 1), pdf, xml)
    printed = "\n".join(page.extract_text() for page in PdfReader(pdf).pages)
    assert "Vib." not in printed
    assert "Step 3 / string 1: P.M." in printed
    assignment = decisions[0]
    # Sources saved before the explicit opt-in may contain valid v2 evidence.
    # Without the opt-in flag even they must render the unchanged notation.
    source.pop("guitar_palm_mute")
    base.pop("guitar_palm_mute")
    default_xml = score_xml(source["title"], 120, tracks, decisions, source, True)
    assert default_xml == score_xml(source["title"], 120, tracks, decisions, base, True)
    assert tab_xml(default_xml, "guitar") == tab_xml(
        score_xml(source["title"], 120, tracks, decisions, base, True), "guitar"
    )
    default_pdf = tmp_path / "default.pdf"
    tab_pdf(
        source, tracks[0][0], decisions, ScoreClock.from_source(source, 1), default_pdf, default_xml
    )
    assert "P.M." not in "\n".join(page.extract_text() for page in PdfReader(default_pdf).pages)
    assert guitar_marks(p, assignment, (0.5,) * 4) == {}
    p["musician_edited_steps"] = [2]
    assert guitar_marks(p, assignment, (0.5,) * 4, enabled=True) == {}
    p["musician_edited_steps"] = []
    assert guitar_marks(p, assignment, (0.5,) * 4, enabled=True) == {(2, 67): ["P.M."]}
    p["guitar_technique_evidence"][1]["method"] = "guitar-articulation-v1"
    assert guitar_marks(p, assignment, (0.5,) * 4, enabled=True) == {}
    p["guitar_technique_evidence"][1]["method"] = LEGACY_METHOD
    assert guitar_marks(p, assignment, (0.5,) * 4, enabled=True) == {}
    p["guitar_technique_evidence"][1]["method"] = METHOD
    p["guitar_technique_evidence"][1]["score"] = 0.99
    assert guitar_marks(p, assignment, (0.5,) * 4, enabled=True) == {}
    p["guitar_technique_evidence"][1]["score"] = float("nan")
    assert guitar_marks(p, assignment, (0.5,) * 4, enabled=True) == {}
    p["guitar_technique_evidence"][1]["score"] = 2.0
    assignment["cells"][2] = [67, 70]
    assert guitar_marks(p, assignment, (0.5,) * 4, enabled=True) == {}
    p["guitar_technique_evidence"] = None
    assert guitar_marks(p, assignment, (0.5,) * 4, enabled=True) == {}


@pytest.fixture
def muted_signal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Audio:
    t = np.arange(RATE * 2) / RATE
    u = np.maximum(0, t - 0.5)
    muted = 0.5 * np.exp(-30 * u) * (t >= 0.5) * np.sin(2 * np.pi * 440 * t)
    note = NoteSpan(69, 0.5, 0.65, 0.9)
    assert detect(muted, [note])[0]["kind"] == "palm_mute"
    model = CachedBasicPitch([note])
    model_path = tmp_path / "nmp.onnx"
    model_path.touch()
    monkeypatch.setattr(analyzer, "MODEL", model_path)
    monkeypatch.setattr(analyzer, "BasicPitch", lambda _: model)
    monkeypatch.setattr(analyzer, "add_string_evidence", lambda *_: None)

    return muted


@pytest.mark.parametrize(
    ("stem", "mode", "expected_marks"),
    [
        ("guitar", "dedicated", 1),
        ("guitar", "default", 1),
        ("lead-guitar", "dedicated", 1),
        ("rhythm-guitar", "dedicated", 1),
        ("acoustic-guitar", "dedicated", 1),
        ("electric-guitar", "dedicated", 1),
        ("guitars", "dedicated", 1),
        ("Lead_Guitar_2", "dedicated", 1),
        ("guitar", "forwarded_separation", 0),
        ("guitar", "built_in_separation", 0),
        ("guitar", "prepared_reference", 0),
    ],
)
def test_source_gate_and_supported_aliases_reach_real_tab(
    tmp_path: Path,
    muted_signal: Audio,
    stem: str,
    mode: str,
    expected_marks: int,
) -> None:
    muted = muted_signal
    t = np.arange(len(muted)) / RATE
    guitar = tmp_path / "guitar.wav"
    reference = tmp_path / "reference.wav"
    sf.write(guitar, muted, RATE)
    mix = muted + 0.1 * np.sin(2 * np.pi * 220 * t) if mode == "forwarded_separation" else muted
    sf.write(reference, mix, RATE)

    class Estimate:
        def extract(self, mix: Path, folder: Path) -> list[EvidenceTrack]:
            path = folder / "estimate.wav"
            path.write_bytes(guitar.read_bytes())
            return [EvidenceTrack(stem, path, "test_estimate")]

    separator = Estimate() if mode == "built_in_separation" else None
    prepared = None
    if mode == "prepared_reference":
        digest = _digest(reference)
        prepared = {
            "audio": {"sha256": digest, "duration_seconds": 2.0},
            "title": "Prepared",
            "recording_id": digest,
            "timeline_revision": "fixture",
            "timeline": {
                "tempo": 120,
                "beats_per_bar": 4,
                "steps_per_beat": 4,
                "tempo_candidates": [],
                "tempo_source": "user",
                "first_downbeat": {"seconds": 0.0, "method": "user"},
                "section_basis": "fixture",
                "sections": [],
                "bars": [
                    {
                        "bar": 1,
                        "kind": "measure",
                        "start": 0.0,
                        "end": 2.0,
                        "beats": [0.0, 0.5, 1.0, 1.5],
                        "cell_starts": [i / 8 for i in range(16)],
                    }
                ],
            },
        }
    source = analyzer.AudioAnalyzer(separator=separator).analyze(
        reference,
        tmp_path / "session",
        bpm=120,
        first_downbeat=0,
        steps_per_beat=4,
        stems=None if separator else {stem: guitar},
        prepared_reference=prepared,
        guitar_palm_mute=mode != "default",
    )
    assert sum(len(p.get("guitar_technique_evidence", [])) for p in source["phrases"]) == (
        expected_marks
    )
    profile = {
        "name": "Guitar",
        "players": [
            {
                "id": "Guitar",
                "instrument": "guitar",
                "roles": ["pulse", "harmony", "hook", "melody"],
                "level": 3,
                "range": [40, 85],
                "polyphony": 5,
                "simplify": True,
            }
        ],
    }
    decisions = arrange(source, profile)
    tracks = list(parts(source, profile, decisions))
    xml = score_xml(source["title"], 120, tracks, decisions, source, part_only=True)
    tab = ET.fromstring(tab_xml(xml, "guitar"))
    assert [el.text for el in tab.findall(".//other-technical")] == ["P.M."] * expected_marks
    pdf = tmp_path / "tab.pdf"
    tab_pdf(source, tracks[0][0], decisions, ScoreClock.from_source(source, 1), pdf, xml)
    printed = "\n".join(page.extract_text() for page in PdfReader(pdf).pages)
    assert printed.count("P.M.") == expected_marks

    # An abstention must not remove musical notes.
    if mode != "built_in_separation":
        assert tab.findall(".//note/pitch")


def test_prepared_guitar_provenance_survives_clock_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    t = np.arange(RATE * 2) / RATE
    u = np.maximum(0, t - 0.25)
    f = 440 * 2 ** ((71 - 2 * (u >= 0.25) - 69) / 12)
    phase = 2 * np.pi * np.cumsum(f) / RATE
    signal = (
        0.15
        * np.exp(-2.5 * u)
        * np.minimum(u / 0.006, 1)
        * sum(np.sin(k * phase) * np.exp(-0.8 * k * u) / k**1.2 for k in range(1, 9))
        * (u < 0.9)
    )
    v = np.maximum(0, t - 1.5)
    signal += 0.5 * np.exp(-30 * v) * (t >= 1.5) * np.sin(2 * np.pi * 440 * t)
    guitar = tmp_path / "guitar.wav"
    sf.write(guitar, signal, RATE)
    bundle = tmp_path / "prepared"
    prepare(bundle, title="Prepared guitar", original=guitar, bpm=120, first_downbeat=0, steps=2)

    notes = [
        NoteSpan(71, 0.25, 0.5, 0.9),
        NoteSpan(69, 0.5, 1.15, 0.9),
        NoteSpan(69, 1.5, 1.65, 0.9),
    ]
    model_path = tmp_path / "nmp.onnx"
    model_path.touch()
    monkeypatch.setattr(analyzer, "MODEL", model_path)
    monkeypatch.setattr(analyzer, "BasicPitch", lambda _: CachedBasicPitch(notes))
    monkeypatch.setattr(analyzer, "add_string_evidence", lambda *_: None)

    library = tmp_path / "library"
    audio = bundle / "audio.flac"
    args = ["--profile", "band-live", "--stem", f"lead-guitar={audio}"]
    # Default on the identical waveform must print strict PM but never a pull-off.
    assert (
        main(["run", str(audio), str(library), "--bpm", "120", "--first-downbeat", "0", *args]) == 0
    )
    default = json.loads(capsys.readouterr().out)
    default_tab = (Path(default["arrangement"]) / "parts/P2.tab.musicxml").read_text()
    assert "P from fret" not in default_tab
    assert "P.M." in default_tab
    # The opted-in direct upload must still activate both real detectors.
    assert (
        main(
            [
                "run",
                str(audio),
                str(library),
                "--bpm",
                "120",
                "--first-downbeat",
                "0",
                "--guitar-pull-off",
                *args,
            ]
        )
        == 0
    )
    direct = json.loads(capsys.readouterr().out)
    assert "P from fret" in (Path(direct["arrangement"]) / "parts/P2.tab.musicxml").read_text()
    assert "P.M." in (Path(direct["arrangement"]) / "parts/P2.tab.musicxml").read_text()
    for name in ("guide.mid", "guide.wav"):
        assert (Path(direct["arrangement"]) / name).read_bytes() == (
            Path(default["arrangement"]) / name
        ).read_bytes()
    direct_source = json.loads(Path(direct["source"]).read_text())
    default_source = json.loads(Path(default["source"]).read_text())
    assert direct_source["guitar_pull_off"] is True
    assert "guitar_pull_off" not in default_source
    assert {
        m["kind"] for p in default_source["phrases"] for m in p.get("guitar_technique_evidence", [])
    } == {"palm_mute"}
    assert {
        m["kind"] for p in direct_source["phrases"] for m in p.get("guitar_technique_evidence", [])
    } == {"palm_mute", "pull_off"}

    assert (
        main(["run", str(bundle / "manifest.json"), str(library), "--guitar-pull-off", *args]) == 0
    )
    prepared = json.loads(capsys.readouterr().out)
    key = prepared["session"]

    def assert_abstains(state: Record) -> None:
        assert state["status"] == "ready", state.get("error")
        assert not any(p.get("guitar_technique_evidence") for p in state["document"]["phrases"])

    def assert_rendered(service: StudioService, state: Record) -> None:
        path = service.repo.artifact(key, "parts/P2.tab.musicxml", state["arrangements"][-1]["id"])
        xml = ET.parse(path)
        assert xml.findall(".//note/pitch")
        assert not xml.findall(".//other-technical")

    service = StudioService(library)
    try:
        state = service.detail(key)
        assert state["document"]["steps_per_beat"] == 2
        assert state["guitar_pull_off"] is True
        assert_abstains(state)
        assert_rendered(service, state)
        service.reanalyze(
            key, state["revision"], AnalysisOptions("auto", 4, 120, 0, 4)
        ).future.result(timeout=60)
        state = service.detail(key)
        assert state["prepared_reference"] is None
        assert state["document"]["steps_per_beat"] == 4
        assert state["guitar_pull_off"] is True
        assert_abstains(state)

        # Emulate an earlier faulty saved analysis on this clock, then re-render it.
        saved = service.repo.folder(key) / state["source"]
        source = state["document"]
        direct_source = json.loads(Path(direct["source"]).read_text())
        previous_evidence = {
            (p["bar"], p["id"]): p["guitar_technique_evidence"]
            for p in direct_source["phrases"]
            if p.get("guitar_technique_evidence")
        }
        assert previous_evidence
        for p in source["phrases"]:
            if (p["bar"], p["id"]) in previous_evidence:
                p["guitar_technique_evidence"] = previous_evidence[p["bar"], p["id"]]
        assert any(p.get("guitar_technique_evidence") for p in source["phrases"])
        saved.write_text(json.dumps(source))
        service.render(
            key, ArrangementRequest(state["revision"], presets()["band-live"], [])
        ).future.result(timeout=60)
        rendered = service.detail(key)
        assert_abstains(rendered)
        assert_rendered(service, rendered)
        assert json.loads(saved.read_text()) == source
    finally:
        service.jobs.close()

    # Reopening and changing the clock again must not lose the staged input's origin.
    service = StudioService(library)
    try:
        state = service.detail(key)
        service.reanalyze(
            key,
            state["revision"],
            AnalysisOptions("auto", 4, 120, 0, 2, guitar_palm_mute=True, guitar_pull_off=True),
        ).future.result(timeout=60)
        state = service.detail(key)
        assert state["document"]["steps_per_beat"] == 2
        assert_abstains(state)
        service.render(
            key, ArrangementRequest(state["revision"], presets()["band-live"], [])
        ).future.result(timeout=60)
        assert_rendered(service, service.detail(key))

        # On reopening an opted-in direct session, keep the selection unless changed.
        # Broad PM is independent, and cannot implicitly enable pull-offs.
        direct_key = direct["session"]
        for choice, expected in ((None, True), (False, False), (None, False), (True, True)):
            state = service.detail(direct_key)
            service.reanalyze(
                direct_key,
                state["revision"],
                AnalysisOptions(
                    "auto", 4, 120, 0, 4, guitar_palm_mute=True, guitar_pull_off=choice
                ),
            ).future.result(timeout=60)
            state = service.detail(direct_key)
            assert state["status"] == "ready", state.get("error")
            assert state["guitar_pull_off"] is expected
            assert (state["document"].get("guitar_pull_off") is True) == expected
            evidence = [
                m
                for p in state["document"]["phrases"]
                for m in p.get("guitar_technique_evidence", [])
            ]
            assert bool([m for m in evidence if m["kind"] == "pull_off"]) == expected
            assert any(m["method"] == METHOD and m["kind"] == "palm_mute" for m in evidence)
    finally:
        service.jobs.close()


def test_cli_palm_mute_opt_in_and_saved_session(
    tmp_path: Path,
    muted_signal: Audio,
    capsys: pytest.CaptureFixture[str],
) -> None:
    guitar = tmp_path / "guitar.wav"
    sf.write(guitar, muted_signal, RATE)
    profile = {
        "name": "Guitar",
        "players": [
            {
                "id": "Guitar",
                "instrument": "guitar",
                "roles": ["pulse", "harmony"],
                "level": 3,
                "range": [40, 85],
                "polyphony": 5,
                "simplify": True,
            }
        ],
    }
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile))
    library = tmp_path / "library"
    args = [
        "run",
        str(guitar),
        str(library),
        "--bpm",
        "120",
        "--first-downbeat",
        "0",
        "--profile",
        str(profile_path),
        "--stem",
        f"lead-guitar={guitar}",
    ]
    with pytest.raises(SystemExit) as help_exit:
        main(["run", "--help"])
    assert help_exit.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--guitar-palm-mute" in help_text
    assert "85.37%" in help_text and "91.18%" in help_text and "80%" in help_text
    assert "--guitar-pull-off" in help_text and "default off" in help_text
    assert (
        "100%" in help_text
        and "4/4" in help_text
        and "3/3" in help_text
        and "3.06/min" in help_text
    )

    service = StudioService(library)
    try:
        arrangements = []
        for enabled in (False, True):
            extra = ["--guitar-palm-mute"] if enabled else []
            assert main([*args, *extra]) == 0
            receipt = json.loads(capsys.readouterr().out)
            key = receipt["session"]
            folder = Path(receipt["arrangement"])
            arrangements.append(folder)
            state = service.detail(key)
            assert (state.get("guitar_palm_mute") is True) == enabled
            source = state["document"]
            assert (source.get("guitar_palm_mute") is True) == enabled
            evidence = [
                m for p in source["phrases"] for m in p.get("guitar_technique_evidence", [])
            ]
            assert len(evidence) == 1
            assert evidence[0]["method"] == (METHOD if enabled else STRICT_METHOD)
            assert (folder / "score.musicxml").read_text().count("P.M.") == 1
            for file in (folder / "parts").glob("*.tab.musicxml"):
                assert file.read_text().count("P.M.") == 1
            for file in (folder / "parts").glob("*.tab.pdf"):
                printed = "\n".join(page.extract_text() for page in PdfReader(file).pages)
                assert printed.count("P.M.") == 1
        default, opted = arrangements
        for name in ("guide.mid", "guide.wav"):
            assert (default / name).read_bytes() == (opted / name).read_bytes()
        assert (
            json.loads((default / "review.json").read_text())["decisions"]
            == json.loads((opted / "review.json").read_text())["decisions"]
        )

        # Re-analysis retains an earlier explicit choice unless explicitly disabled.
        # A default new session never has that choice.
        state = service.detail(key)
        for selection, expected in ((None, True), (False, False), (None, False)):
            service.reanalyze(
                key,
                state["revision"],
                AnalysisOptions(
                    bpm=120, first_downbeat=0, steps_per_beat=4, guitar_palm_mute=selection
                ),
            ).future.result(timeout=30)
            state = service.detail(key)
            assert state["status"] == "ready"
            assert state["guitar_palm_mute"] is expected
            assert (state["document"].get("guitar_palm_mute") is True) == expected
        service.render(key, ArrangementRequest(state["revision"], profile, [])).future.result(
            timeout=30
        )
        state = service.detail(key)
        assert state["status"] == "ready"
        folder = service.repo.folder(key) / state["arrangements"][-1]["id"]
        assert (folder / "score.musicxml").read_text().count("P.M.") == 1
        assert all(
            m["method"] == STRICT_METHOD
            for p in state["document"]["phrases"]
            for m in p.get("guitar_technique_evidence", [])
        )
    finally:
        service.jobs.close()


def test_technique_metrics_pair_once_and_distinguish_interval() -> None:
    reference = [
        {"pitch": 60, "start": 0.1, "end": 0.5, "kinds": ["vibrato"]},
        {"pitch": 60, "start": 1.0, "end": 1.5, "kinds": []},
    ]
    estimated = [
        {"pitch": 60, "start": 0.12, "end": 0.3, "kinds": ["vibrato"]},
        {"pitch": 60, "start": 0.13, "end": 0.5, "kinds": ["vibrato"]},
    ]
    assert pairs(reference[:1], estimated) == [(0, 0)]
    assert pairs(reference[:1], estimated, interval=True) == [(0, 1)]
    assert count({"reference": reference, "seconds": 2}, estimated, "vibrato", 0.05) == {
        "tp": 1,
        "fp": 1,
        "fn": 0,
        "seconds": 2,
    }


def test_dead_control_references_are_pitch_free_and_clock_checked(tmp_path: Path) -> None:
    refs = onset_refs(
        [
            {"pitch": 40, "start": 0.5, "end": 0.55, "kinds": ["dead_note"]},
            {"pitch": 52, "start": 0.51, "end": 0.56, "kinds": []},
            {"pitch": 65, "start": 0.8, "end": 1.1, "kinds": []},
        ]
    )
    assert refs == [
        {"pitch": 0, "start": 0.5, "end": 0.55, "dead": True},
        {"pitch": 0, "start": 0.8, "end": 1.1, "dead": False},
    ]
    archive = tmp_path / "fixture.zip"
    prefix = "IDMT-SMT-GUITAR_V2/dataset4/Career SG/fast/classical/"
    with ZipFile(archive, "w") as z:
        for n in (1, 2):
            stem = f"classical_{n}_80BPM"
            # Eight control hits and the first music chord. File 2 is missing a hit.
            times = [3 + i * 0.75 for i in range(8 if n == 1 else 7)] + [9]
            z.writestr(
                prefix + "annotation/onsets/" + stem + ".csv",
                "\n".join(f"{t},New Point" for t in times),
            )
            z.writestr(prefix + "annotation/chords/" + stem + ".csv", "9,1.1:G\n1,1\n8,4\n4,4\n")
            z.writestr(prefix + "audio/" + stem + ".wav", b"fixture audio")
    output = tmp_path / "controls"
    prepare_controls(archive, output)
    rows = json.loads((output / "control-manifest.txt").read_text())
    assert [r["status"] for r in rows] == ["ready", "clock_mismatch"]
    assert len(rows[0]["reference"]) == 8
    assert rows[0]["limit"] == 8.625
