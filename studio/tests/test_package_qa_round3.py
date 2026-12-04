"""Reproduce the recorded package handoff defects on small local fixtures."""

import json
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from pypdf import PdfReader, PdfWriter

from acoustic.clock_features import RATE
from acoustic.rhythm import recording_grid
from arrangement.domain import Record
from arrangement.engine import render_arrangement
from arrangement.score.export import cue_sheet
from research.package_qa_replay import replay_variant
from research.package_qa_round3 import (
    DANCE,
    KICK,
    LION_CHANGES,
    SLEEPWALK_ZIP,
    canonical_index,
    latest_packages,
    ordered_kick_sections,
    sleepwalk_zip,
    verify_meter_delivery,
)
from research.song_agent_legacy_bundle import digest, write

PROFILE = Path(__file__).resolve().parents[1] / "profiles/band-live.json"


def save_variant(source: Record, profile: Record, folder: Path) -> Record:
    result = render_arrangement(source, profile, folder)
    write(folder / "source.json", source)
    write(folder / "profile.json", profile)
    return result


def test_lion_publisher_rejects_uniform_or_mixed_delivery(tmp_path: Path) -> None:
    # The actual repeat-unfolded schedule is 114, 121, 122. Shorten the uniform
    # prefix for a model-free full score, parts, MIDI and guide fixture.
    assert LION_CHANGES == [(1, 4), (114, 7), (121, 8), (122, 4)]
    expected = [(1, 4), (2, 7), (3, 8), (4, 4)]
    profile = json.loads(PROFILE.read_text())
    for name, mapping in (
        ("straight", {}),
        (
            "declared",
            {"changes": [{"measure": b, "beats": m} for b, m in expected[1:]], "swing": 2 / 3},
        ),
    ):
        _, _, _, _, bars = recording_grid(np.zeros(round(11.5 * RATE)), 120, 4, 0, 2, mapping)
        source: Record = {
            "title": "Lion matched-clock fixture",
            "tempo": 120,
            "beats_per_bar": 4,
            "steps_per_beat": 2,
            "timeline": bars,
            "phrases": [
                {
                    "id": f"guitar-{b['bar']}",
                    "bar": b["bar"],
                    "instrument": "guitar",
                    "role": "pulse",
                    "cells": [[64]] + [[] for _ in range(b.get("beats_per_bar", 4) * 2 - 1)],
                    "required": True,
                    "level": 1,
                }
                for b in bars
            ],
        }
        save_variant(source, profile, tmp_path / name)
    with pytest.raises(ValueError, match="declared meter and swing"):
        verify_meter_delivery(tmp_path / "straight", expected)
    delivery = tmp_path / "delivery"
    replay_variant(tmp_path / "declared", delivery)
    result = verify_meter_delivery(delivery, expected)
    assert result["xml_files"] == 8
    assert result["meter_changes"] == expected
    assert result["swing"] == 2 / 3
    # A guitarist opening the correct TAB can still be misled by the old guide.
    shutil.copyfile(tmp_path / "straight/guide.mid", delivery / "guide.mid")
    with pytest.raises(ValueError, match="MIDI and declared meter"):
        verify_meter_delivery(delivery, expected)


def test_canonical_catalog_uses_latest_whole_delivery(tmp_path: Path) -> None:
    roots = [tmp_path / name for name in ("old", "new", "fixed")]
    for root, songs in zip(roots, ((DANCE, KICK, "lion"), (DANCE, KICK), (KICK,)), strict=True):
        for song in songs:
            folder = root / song
            (folder / "arrangement").mkdir(parents=True)
            write(folder / "arrangement/review.json", {})
            (folder / "README.md").write_text(song)
    (roots[1] / DANCE / "machine-allocation").mkdir()
    (roots[1] / DANCE / "machine-allocation/cues.md").touch()
    selected = latest_packages(*roots)
    index = tmp_path / "PACKAGES.md"
    canonical_index(index, selected)
    text = index.read_text()
    assert text.count(f"| {DANCE} |") == 1
    assert f"new/{DANCE}/README.md" in text
    assert f"old/{DANCE}/README.md" not in text
    assert f"fixed/{KICK}/README.md" in text
    assert "old/lion/README.md" in text
    assert f"new/{DANCE}/machine-allocation/cues.md" in text


def test_sleepwalk_archive_contains_only_the_selected_delivery(tmp_path: Path) -> None:
    prior = tmp_path / "old/sleepwalk"
    selected = tmp_path / "new/sleepwalk"
    for folder, text in ((prior, "old"), (selected, "new")):
        folder.mkdir(parents=True)
        (folder / "README.md").write_text(text)
    result = sleepwalk_zip(tmp_path, selected)
    assert result == {"files": 1, "sha256": digest(tmp_path / f"{SLEEPWALK_ZIP}.zip")}
    canonical_index(tmp_path / "PACKAGES.md", {"sleepwalk": selected})
    assert (
        f"[Sleepwalk corrected ZIP]({SLEEPWALK_ZIP}.zip)" in (tmp_path / "PACKAGES.md").read_text()
    )


def test_kick_prior_chorus_candidates_become_neutral_without_changing_clock() -> None:
    sections = [
        {
            "start_bar": bar,
            "end_bar": end,
            "start": start,
            "end": stop,
            "name": label,
            "evidence": {"functional_label": "chorus"},
        }
        for bar, end, start, stop, label in (
            (18, 33, 19.121240911441994, 37.94513941925589, "Chorus candidate"),
            (34, 45, 37.94513941925589, 52.06306330011619, "Chorus candidate"),
            (46, 65, 52.06306330011619, 75.59293643488364, "First chorus candidate"),
        )
    ]
    source = {
        "title": "KICK BACK",
        "tempo": 204,
        "sections": sections,
        "phrases": [{"id": "end", "bar": 65}],
    }
    corrected = ordered_kick_sections(source)
    assert [r["name"] for r in corrected["sections"]] == [
        "Section candidate",
        "Section candidate",
        "First chorus candidate",
    ]
    for old, new in zip(sections, corrected["sections"], strict=True):
        assert all(old[k] == new[k] for k in ("start", "end", "start_bar", "end_bar", "evidence"))
    assert sections[0]["name"] == "Chorus candidate"
    cues = cue_sheet(corrected, [])
    assert "- Bar 18: R1 Section?" in cues
    assert "- Bar 34: R2 Section?" in cues
    assert "- Bar 46: R3 First chorus?" in cues


def test_sleepwalk_legacy_empty_tab_is_republished_even_if_allocation_is_unchanged(
    tmp_path: Path,
) -> None:
    profile = json.loads(PROFILE.read_text())
    source = {
        "title": "Sleepwalk synth supplement",
        "tempo": 160,
        "steps_per_beat": 4,
        "phrases": [
            {
                "id": f"synth-{bar}",
                "bar": bar,
                "instrument": "synth",
                "role": "harmony",
                "cells": [[60]] + [[] for _ in range(15)],
                "required": True,
                "level": 1,
            }
            for bar in range(1, 12)
        ],
    }
    old = tmp_path / "synth-candidate-unverified"
    report = save_variant(source, profile, old)
    tab = old / "parts/P2.tab.musicxml"
    xml = ET.parse(tab)
    assert not xml.findall(".//note/pitch")
    warning = "WARNING: No guitar notes in this TAB."
    # Simulate a pre-warning saved export; keep ledger and musical content unchanged.
    for measure in xml.findall("./part/measure"):
        for direction in measure.findall("direction"):
            if direction.findtext("direction-type/words") == warning:
                measure.remove(direction)
    xml.write(tab, encoding="utf-8", xml_declaration=True)
    cues = old / "cues.md"
    cues.write_text(
        "\n".join(line for line in cues.read_text().splitlines() if warning not in line)
    )
    report.pop("warnings")
    (old / "review.json").write_text(json.dumps(report))
    pdf = old / "parts/P2.tab.pdf"
    pages = len(PdfReader(pdf).pages)
    assert pages > 1
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=595, height=842)
    writer.write(pdf)
    hashes = {path: digest(path) for path in (tab, pdf, cues, old / "review.json")}
    new = tmp_path / "corrected"
    result = replay_variant(old, new)
    assert result["rendered"] and result["missing_empty_tab_warning_before"]
    assert not result["changed_player_bars"]
    assert digest(new / "guide.mid") == digest(old / "guide.mid")
    assert not ET.parse(new / "parts/P2.tab.musicxml").findall(".//note/pitch")
    assert all(warning in p.extract_text() for p in PdfReader(new / "parts/P2.tab.pdf").pages)
    assert warning in (new / "cues.md").read_text()
    assert hashes == {path: digest(path) for path in hashes}
