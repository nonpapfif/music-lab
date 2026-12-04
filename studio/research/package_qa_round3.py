"""Publish a new canonical rehearsal catalog from the recorded QA round-two deliveries."""

import argparse
import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import mido
from pypdf import PdfReader

from arrangement.domain import Record
from arrangement.score.export import MACHINE_GUIDE_NOTICE
from research.package_qa_replay import missing_empty_tab_warning, replay_variant, span_stats
from research.rehearsal_edits import corrected_sections
from research.rehearsal_geometry import score_geometry
from research.rehearsal_package import section_table, synth_cover_sheet
from research.song_agent_legacy_bundle import digest, read, write

LION = "thornapple-lion-on-the-shore"
KICK = "kenshi-yonezu-kick-back"
CHAMBER = "mac-demarco-chamber-of-reflection"
SLEEPWALK = "romantic-punch-sleepwalk"
DANCE = "yerin-baek-dance-on-you"
GROUP_A = {"lee-young-ji-yerin-baek-a-long-walk", DANCE}
GROUP_B = {KICK, CHAMBER}
LION_CHANGES = [(1, 4), (114, 7), (121, 8), (122, 4)]
SWING_WORDS = "Swing eighths (2:1)"
GROUP_A_CHECKLIST = "\ud569\uc8fc-\ud655\uc778\ud45c.md"
VARIANTS = ("arrangement", "synth-candidate-unverified", "machine-allocation")
SLEEPWALK_ZIP = "sleepwalk-rehearsal-package-qa-corrected"


def latest_packages(*roots: Path) -> dict[str, Path]:
    """Later complete song deliveries replace earlier ones, not individual files."""
    return {
        folder.name: folder
        for root in roots
        for folder in sorted(root.iterdir())
        if (folder / "arrangement" / "review.json").is_file()
    }


def package_entry(folder: Path) -> Path:
    for name in ("README.md", "rehearsal/README.md", f"rehearsal/{GROUP_A_CHECKLIST}"):
        if (folder / name).is_file():
            return folder / name
    raise ValueError(f"No rehearsal entry point: {folder}")


def canonical_index(output: Path, packages: dict[str, Path]) -> None:
    lines = [
        "# Canonical rehearsal deliveries",
        "",
        "This catalog supersedes both earlier QA catalogs and the original producer handoffs.",
        "Those files are immutable historical receipts, not current practice links.",
        "Use scores, cues and guides from the same selected variant. Listening and hardware",
        "review remain pending.",
        "",
        "| Song | Selected delivery | Alternative (do not mix parts) |",
        "| --- | --- | --- |",
    ]
    for slug, folder in sorted(packages.items()):
        entry = os.path.relpath(package_entry(folder), output.parent)
        alternatives = [
            f"[{label}]({os.path.relpath(folder / variant / 'cues.md', output.parent)})"
            for variant, label in (
                ("machine-allocation", "Original machine allocation"),
                ("synth-candidate-unverified", "Unverified synth candidate"),
            )
            if (folder / variant).is_dir()
        ]
        lines.append(f"| {slug} | [Open]({entry}) | {' · '.join(alternatives) or '—'} |")
    if (output.parent / f"{SLEEPWALK_ZIP}.zip").is_file():
        lines += ["", f"[Sleepwalk corrected ZIP]({SLEEPWALK_ZIP}.zip)"]
    output.write_text("\n".join(lines) + "\n")


def sleepwalk_zip(output: Path, package: Path) -> Record:
    archive = Path(
        shutil.make_archive(
            str(output / SLEEPWALK_ZIP), "zip", root_dir=package.parent, base_dir=package.name
        )
    )
    expected = {
        str(p.relative_to(package.parent)): digest(p) for p in package.rglob("*") if p.is_file()
    }
    actual = {}
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            if not item.is_dir():
                with bundle.open(item) as stream:
                    checksum = hashlib.sha256()
                    while block := stream.read(1024 * 1024):
                        checksum.update(block)
                    actual[item.filename] = checksum.hexdigest()
    if actual != expected:
        raise ValueError("Sleepwalk ZIP differs from the published package")
    hash_value = digest(archive)
    archive.with_suffix(".zip.sha256").write_text(f"{hash_value}  {archive.name}\n")
    return {"files": len(expected), "sha256": hash_value}


def ordered_kick_sections(source: Record) -> Record:
    """Use neutral labels where the preceding chorus candidates are unverified."""
    evidence = "Package QA round 2 N3: documented first chorus entry at 51.8–66.3 s"
    return {
        **source,
        "sections": corrected_sections(
            source["sections"],
            [
                {
                    "start_bar": start_bar,
                    "end_bar": end_bar,
                    "start": start,
                    "end": end,
                    "original_name": "Chorus candidate",
                    "name": "Section candidate",
                    "evidence": evidence,
                }
                for start_bar, end_bar, start, end in (
                    (18, 33, 19.121240911441994, 37.94513941925589),
                    (34, 45, 37.94513941925589, 52.06306330011619),
                )
            ],
        ),
    }


def verify_meter_delivery(folder: Path, expected: list[tuple[int, int]]) -> Record:
    """Reject a uniform or split-clock delivery even if its individual TAB looks correct."""
    source = read(folder / "source.json")
    timeline = source["timeline"]
    changes: list[tuple[int, int]] = []
    for bar in timeline:
        meter = bar.get("beats_per_bar", source["beats_per_bar"])
        if not changes or meter != changes[-1][1]:
            changes.append((bar["bar"], meter))
    if changes != expected or any(abs(bar.get("swing", 0.5) - 2 / 3) > 1e-9 for bar in timeline):
        raise ValueError("The saved source does not have the declared meter and swing map")
    files = [folder / "score.musicxml", *sorted((folder / "parts").glob("*.musicxml"))]
    for file in files:
        score = ET.parse(file)
        if score.findtext("work/work-title") != source["title"]:
            raise ValueError(f"Wrong recording title in {file}")
        for part in score.findall("part"):
            written: list[tuple[int, int]] = []
            for measure in part.findall("measure"):
                value = measure.findtext("attributes/time/beats")
                if value is not None:
                    if measure.findtext("attributes/time/beat-type") != "4":
                        raise ValueError(f"Unexpected time denominator: {file}")
                    if not written or int(value) != written[-1][1]:
                        written.append((int(measure.attrib["number"]), int(value)))
            words = [word.text for word in part.findall("./measure/direction/direction-type/words")]
            if written != expected or SWING_WORDS not in words:
                raise ValueError(f"Missing declared meter or swing in {file}, {part.attrib['id']}")
            if len(part.findall("measure")) != len(timeline):
                raise ValueError(f"Wrong measure count: {file}")
        pdf = file.with_suffix(".pdf")
        pages = PdfReader(pdf).pages
        if not pages:
            raise ValueError(f"Empty PDF: {pdf}")
        if source["title"] not in pages[0].extract_text():
            raise ValueError(f"Missing recording title in {pdf}")
        if file.name.endswith(".tab.musicxml"):
            content = "\n".join(page.extract_text() for page in pages)
            if SWING_WORDS not in content or any(
                not re.search(rf"(?m)^Bar {bar}\n[^\n]*\b{meter}/4\b", content)
                for bar, meter in expected
            ):
                raise ValueError(f"Missing printed meter or swing in {pdf}")
    elapsed = 0.0
    signatures = []
    for msg in mido.MidiFile(folder / "guide.mid"):
        elapsed += msg.time
        if msg.type == "time_signature":
            signatures.append((msg.numerator, msg.denominator, elapsed))
    target = [(meter, 4, timeline[bar - 1]["start"]) for bar, meter in expected]
    if len(signatures) != len(target) or any(
        actual[:2] != wanted[:2] or abs(actual[2] - wanted[2]) > 0.001
        for actual, wanted in zip(signatures, target, strict=True)
    ):
        raise ValueError("MIDI and declared meter change clocks disagree")
    return {
        "measure_count": len(timeline),
        "meter_changes": changes,
        "midi_changes": signatures,
        "xml_files": len(files),
        "swing": 2 / 3,
    }


def needs_replay(folder: Path) -> bool:
    review = read(folder / "review.json")
    stats = span_stats(folder, review)
    return bool(
        stats["xml_outside_keybed"]
        or stats["grid_outside_keybed"]
        or missing_empty_tab_warning(folder, review)
    )


def operational_projection(base: Path, slug: str, package: Path) -> None:
    """Re-run the historical musician-facing publishers with the new variant selected."""
    original = base / "rehearsal-packages"
    env = dict(os.environ, MCOPY_PACKAGE_REPO=str(Path(__file__).resolve().parents[2]))
    arrangement = package / "arrangement"
    rehearsal = package / "rehearsal"
    if slug in GROUP_A:
        spec = importlib.util.spec_from_file_location(
            "group_a_qa", original / "group-a/run-group-a.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        song = next(song for song in module.SONGS if song[0] == slug)
        old = original / slug
        has_arr, _ = module.deliver(
            song,
            old / "song-agent",
            read(old / "delivery.json")["exit"],
            package=rehearsal,
            variant_override=arrangement,
            update_note=False,
        )
        if not has_arr:
            raise ValueError(f"Missing Group A arrangement: {slug}")
        checks = module.verify_package(rehearsal)
        if checks["missing_part_files"] or checks["missing_package_files"]:
            raise ValueError(f"Missing Group A files: {slug}")
        parts = rehearsal / "parts"
        stats = score_geometry(
            parts / "guitar-keys.tab.musicxml", parts / "bass.tab.musicxml", parts / "keys.musicxml"
        )
        write(rehearsal / "score-geometry.json", stats)
        # Keep the projection's geometry and section table on its selected variant.
        checklist = rehearsal / GROUP_A_CHECKLIST
        lines = checklist.read_text().splitlines()
        lines[2:2] = [
            (
                f"- [Sounding-key screen](score-geometry.json): "
                f"{stats['keys']['groups_over_6_pitched_notes']} slices over six keys."
            ),
        ]
        if slug == DANCE:
            lines[2:2] = [
                (
                    "- Dedicated guitar variant; the [separate machine allocation]"
                    "(../machine-allocation/cues.md) has an empty guitar TAB. Do not mix guides."
                ),
            ]
            lines = [
                "- parts: dedicated guitar, keys, bass, vocals and drums; see cues.md for roles."
                if line.startswith("- parts:")
                else line
                for line in lines
            ]
        checklist.write_text("\n".join(lines) + "\n")
        (rehearsal / "section-map.md").write_text((package / "section-map.md").read_text())
        for name in ("score.musicxml", "guide.mid", "guide.wav", "cues.md", "chord-chart.md"):
            if digest(rehearsal / name) != digest(arrangement / name):
                raise ValueError(f"Group A projection diverged: {name}")
    elif slug in GROUP_B:
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(original / "package_group_b.py"),
                slug,
                "--output",
                str(rehearsal),
                "--variant",
                str(arrangement),
            ],
            env=env,
            check=True,
        )
        if (
            read(rehearsal / "section-map.json")["sections"]
            != read(arrangement / "source.json")["sections"]
        ):
            raise ValueError("Group B projection changed the section map")


def publish_package(base: Path, slug: str, old: Path, output: Path, lion: Path) -> Record:
    result: Record = {}
    output.mkdir(parents=True)
    for variant in VARIANTS:
        current = old / variant
        if not current.is_dir():
            continue
        override = None
        if slug == LION and variant == "arrangement":
            if (
                read(current / "source.json")["mix_sha256"]
                != read(lion / "source.json")["mix_sha256"]
            ):
                raise ValueError("The declared Lion variant is a different recording")
            if read(current / "profile.json") != read(lion / "profile.json"):
                raise ValueError("The declared Lion variant uses a different roster")
            current = lion
            source = read(lion / "source.json")
            previous_source = read(old / variant / "source.json")
            override = {**source, "title": previous_source["title"]}
            if "recording_id" in previous_source:
                override["recording_id"] = previous_source["recording_id"]
            result["declared_meter"] = verify_meter_delivery(current, LION_CHANGES)
        elif slug == KICK and variant == "arrangement":
            override = ordered_kick_sections(read(current / "source.json"))
        result[variant] = replay_variant(current, output / variant, source_override=override)
        if slug == LION and variant == "arrangement":
            result["declared_meter"] = verify_meter_delivery(output / variant, LION_CHANGES)
    arrangement = output / "arrangement"
    source = read(arrangement / "source.json")
    review = read(arrangement / "review.json")
    shutil.copyfile(arrangement / "chord-chart.md", output / "chord-chart.md")
    (output / "minifreak-cover.md").write_text(synth_cover_sheet(review["decisions"]))
    section_map = "score-section-map.md" if slug == SLEEPWALK else "section-map.md"
    (output / section_map).write_text(
        "\n".join(
            [
                "# Section candidates on the selected clock",
                "",
                "Entry and extent still require listening.",
                "",
                *section_table(source["sections"]),
            ]
        )
        + "\n"
    )
    write(
        output / "section-map.json",
        {"basis": source.get("section_basis"), "sections": source["sections"]},
    )
    lines = [
        f"# {slug} — selected QA rehearsal package",
        "",
        MACHINE_GUIDE_NOTICE,
        "",
        (
            "- [Score PDF](arrangement/score.pdf) · [Score XML](arrangement/score.musicxml) · "
            "[Parts](arrangement/parts)"
        ),
        (
            "- [Guide WAV](arrangement/guide.wav) · [Guide MIDI](arrangement/guide.mid) · "
            "[Practice tracks](arrangement/practice)"
        ),
        (
            "- [Cues](arrangement/cues.md) · [Chord chart](chord-chart.md) · "
            "[Section map](section-map.md) · [Synth cover](minifreak-cover.md)"
        ),
        "- [Source](arrangement/source.json) · [Allocation](arrangement/review.json)",
        "",
        "Human listening, precise boundaries, fingering and tone review remain pending.",
        f"Earlier evidence only (not current score/guide): [{old.name}]({old}).",
    ]
    if slug == LION:
        lines += [
            "",
            (
                "Declared 2:1 swing, generated bars 114–120 in 7/4, bar 121 in 8/4, "
                "then 4/4 from bar 122. Printed m.81 corresponds to generated m.114 after "
                "unfolding the repeat. This is the matched PR 80 clock, not automatic meter recognition."
            ),
        ]
    if slug == KICK:
        lines += [
            "",
            (
                "Bars 18 and 34 use neutral section candidates. The first documented "
                "chorus entry remains bar 46 (52.063 s); its extent is not listening-verified."
            ),
        ]
    if slug == SLEEPWALK:
        shutil.copyfile(old / "section-map.md", output / "section-map.md")
        shutil.copyfile(old / "rehearsal-cues.md", output / "rehearsal-cues.md")
        lines += [
            "",
            (
                "[Earlier listening-anchor comparison](section-map.md) is preserved on the "
                "unchanged recording clock; use the [score-facing map](score-section-map.md) "
                "for the selected machine sections."
            ),
            (
                "[Separate proposed live cues](rehearsal-cues.md) rest at the intro; the main "
                "machine Keys guide enters at 0 s."
            ),
            (
                "The [unverified synth supplement](synth-candidate-unverified/parts/P3.pdf) "
                "has its [own guide](synth-candidate-unverified/practice/P3-guide.flac) and "
                "[cues](synth-candidate-unverified/cues.md). Its guitar TAB is all-rest, not "
                "a guitar practice part."
            ),
        ]
    if slug == DANCE:
        lines += [
            "",
            (
                "The selected arrangement reserves guitar. The separate "
                "[machine allocation](machine-allocation/cues.md) has no guitar assignments; "
                "do not combine it with the selected arrangement."
            ),
        ]
    operational_projection(base, slug, output)
    if (output / "rehearsal").is_dir():
        projection = "rehearsal/README.md" if slug in GROUP_B else f"rehearsal/{GROUP_A_CHECKLIST}"
        lines += ["", f"- [Musician-facing projection]({projection})"]
    (output / "README.md").write_text("\n".join(lines) + "\n")
    write(output / "qa-receipt.json", result)
    write(
        output / "package-sha256.json",
        {
            str(path.relative_to(output)): digest(path)
            for path in sorted(output.rglob("*"))
            if path.is_file()
        },
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base, output = args.base.resolve(), args.output.resolve()
    delivered = latest_packages(
        base / "package-qa-fixes/round2/packages",
        base / "package-qa-fixes-2/round2/packages",
    )
    if len(delivered) != 14:
        raise ValueError("Expected the 14 recorded song deliveries")
    lion = Path(read(base / "meter-swing/revision2/lion-verification.json")["arrangement"])
    packages = output / "packages"
    packages.mkdir(parents=True)
    result: Record = {}
    for slug, old in delivered.items():
        if slug in {LION, KICK} or any(
            needs_replay(old / variant) for variant in VARIANTS if (old / variant).is_dir()
        ):
            destination = packages / slug
            result[slug] = publish_package(base, slug, old, destination, lion)
            delivered[slug] = destination
            print(f"Republished {slug}", flush=True)
    write(output / "sleepwalk-zip-check.json", sleepwalk_zip(output, delivered[SLEEPWALK]))
    canonical_index(output / "PACKAGES.md", delivered)
    write(output / "summary.json", result)
    write(output / "canonical.json", {slug: str(folder) for slug, folder in delivered.items()})


if __name__ == "__main__":
    main()
