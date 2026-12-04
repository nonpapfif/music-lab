"""Reproduce the recorded package handoff defects on small local fixtures."""

import json
import shutil
import zipfile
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
from research import package_qa_round3
from research.package_qa_replay import replay_variant
from research.package_qa_round3 import (
    CHAMBER,
    DANCE,
    KICK,
    LION,
    LION_CHANGES,
    SLEEPWALK,
    SLEEPWALK_ZIP,
    canonical_index,
    latest_packages,
    ordered_kick_sections,
    publish_package,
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


def test_lion_publisher_rejects_uniform_or_mixed_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The actual repeat-unfolded schedule is 114, 121, 122. Shorten the uniform
    # prefix for a model-free full score, parts, MIDI and guide fixture.
    assert LION_CHANGES == [(1, 4), (114, 7), (121, 8), (122, 4)]
    expected = [(1, 4), (2, 7), (3, 8), (4, 4)]
    profile = json.loads(PROFILE.read_text())
    production_title = "THORNAPPLE - Lion on the Shore"
    for name, mapping in (
        ("straight", {}),
        (
            "declared",
            {"changes": [{"measure": b, "beats": m} for b, m in expected[1:]], "swing": 2 / 3},
        ),
    ):
        _, _, _, _, bars = recording_grid(np.zeros(round(11.5 * RATE)), 120, 4, 0, 2, mapping)
        source: Record = {
            "title": production_title if name == "straight" else "audio",
            "mix_sha256": "same-mix",
            "recording_id": "same-recording",
            "tempo": 120,
            "beats_per_bar": 4,
            "steps_per_beat": 2,
            "timeline": bars,
            "sections": [],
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
        folder = tmp_path / "straight/arrangement" if name == "straight" else tmp_path / name
        save_variant(source, profile, folder)
    with pytest.raises(ValueError, match="declared meter and swing"):
        verify_meter_delivery(tmp_path / "straight/arrangement", expected)
    monkeypatch.setattr(package_qa_round3, "LION_CHANGES", expected)
    approved = tmp_path / "declared"
    package = tmp_path / "delivery"
    publish_package(tmp_path, LION, tmp_path / "straight", package, approved)
    delivery = package / "arrangement"
    result = verify_meter_delivery(delivery, expected)
    assert result["xml_files"] == 8
    assert result["meter_changes"] == expected
    assert result["swing"] == 2 / 3
    assert json.loads((delivery / "source.json").read_text())["title"] == production_title
    scores = [delivery / "score.musicxml", *sorted((delivery / "parts").glob("*.musicxml"))]
    assert len(scores) == 8
    for score in scores:
        assert ET.parse(score).findtext("work/work-title") == production_title
        assert production_title in PdfReader(score.with_suffix(".pdf")).pages[0].extract_text()
    for file in [
        approved / "guide.mid",
        approved / "guide.wav",
        *(approved / "practice").glob("*.flac"),
    ]:
        assert digest(file) == digest(delivery / file.relative_to(approved))
    # A guitarist opening the correct TAB can still be misled by the old guide.
    shutil.copyfile(tmp_path / "straight/arrangement/guide.mid", delivery / "guide.mid")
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


def saved_package(folder: Path) -> None:
    source: Record = {
        "title": "Rehearsal handoff fixture",
        "tempo": 120,
        "steps_per_beat": 4,
        "sections": [
            {"start_bar": 1, "end_bar": 1, "start": 0, "end": 2, "name": "Intro candidate"}
        ],
        "phrases": [
            {
                "id": "guitar-1",
                "bar": 1,
                "instrument": "guitar",
                "role": "pulse",
                "cells": [[64]] + [[] for _ in range(15)],
                "required": True,
                "level": 1,
            }
        ],
    }
    save_variant(source, json.loads(PROFILE.read_text()), folder / "arrangement")


def test_chamber_publisher_links_current_group_b_handoff(tmp_path: Path) -> None:
    old = tmp_path / "old"
    saved_package(old)
    original = tmp_path / "rehearsal-packages"
    original.mkdir()
    # Exercise the actual subprocess contract without depending on a local agent receipt.
    publisher = original / "package_group_b.py"
    publisher.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        f"assert sys.argv[1] == {CHAMBER!r}\n"
        "assert sys.argv[2] == '--output' and sys.argv[4] == '--variant'\n"
        "out, variant = Path(sys.argv[3]), Path(sys.argv[5])\n"
        "assert variant == out.parent / 'arrangement'\n"
        "out.mkdir()\n"
        "sections = json.loads((variant / 'source.json').read_text())['sections']\n"
        "(out / 'section-map.json').write_text(json.dumps({'sections': sections}))\n"
        "(out / 'LISTEN-KO.md').write_text('Listening checklist')\n"
        "(out / 'tone.json').write_text('{}')\n"
        "(out / 'README.md').write_text('[review](../arrangement/review.json)\\n'"
        " '[Korean listening checklist](LISTEN-KO.md)\\n[Tone report](tone.json)')\n"
    )
    package = tmp_path / CHAMBER
    publish_package(tmp_path, CHAMBER, old, package, tmp_path / "unused")
    assert (
        "[Musician-facing projection](rehearsal/README.md)" in (package / "README.md").read_text()
    )
    handoff = package / "rehearsal"
    for target in ("../arrangement/review.json", "LISTEN-KO.md", "tone.json"):
        assert f"]({target})" in (handoff / "README.md").read_text()
        assert (handoff / target).is_file()


def test_sleepwalk_zip_preserves_comparison_and_score_facing_map(tmp_path: Path) -> None:
    old = tmp_path / "old"
    saved_package(old)
    comparison = (
        "# Section map — comparison, not ground truth\n\n"
        "| Gemini start | Label | Initial nearest start (delta) | Refined nearest start (delta) |\n"
        "| 3:19.000 | Final chorus/outro | 3:09.267 (-9.73s) | 3:09.267 (-9.73s) |\n"
    )
    (old / "section-map.md").write_text(comparison)
    (old / "rehearsal-cues.md").write_text("Separate proposed cues")
    selected = tmp_path / "packages" / SLEEPWALK
    publish_package(tmp_path, SLEEPWALK, old, selected, tmp_path / "unused")
    sleepwalk_zip(tmp_path, selected)
    with zipfile.ZipFile(tmp_path / f"{SLEEPWALK_ZIP}.zip") as archive:
        prefix = SLEEPWALK + "/"
        assert archive.read(prefix + "section-map.md") == comparison.encode()
        assert b"Intro candidate" in archive.read(prefix + "score-section-map.md")
        assert b"](section-map.md)" in archive.read(prefix + "README.md")
        assert b"](score-section-map.md)" in archive.read(prefix + "README.md")
        assert archive.read(prefix + "rehearsal-cues.md") == b"Separate proposed cues"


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
