"""Replay completed musician QA packages from saved source and profile evidence."""

import argparse
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import mido
import soundfile as sf
from pypdf import PdfReader

from arrangement.allocation import arrange
from arrangement.domain import (
    InstrumentSetup,
    Performer,
    Record,
    keyboard_setup_candidates,
    performing_parts,
)
from arrangement.engine import render_arrangement
from arrangement.percussion_parts import performed_bars
from arrangement.playability import keybed_fits
from arrangement.score.export import MACHINE_GUIDE_NOTICE
from arrangement.score.markings import publish_score_chart
from arrangement.score.tablature import empty_tab_warning
from research.rehearsal_package import (
    copy_arrangement,
    proposed_cues_with_guide_notice,
    score_receipt,
    source_for_delivery,
    synth_cover_sheet,
)
from research.song_agent_legacy_bundle import digest, read, write


def physical(rows: list[Record]) -> dict[tuple[str, int], tuple]:
    return {
        key: (row["instrument"], row["cells"], row["continuations"])
        for key, row in performed_bars(rows).items()
    }


def named_keyboard_setups(
    profile: Record, rows: list[Record]
) -> dict[tuple[str, int], InstrumentSetup]:
    """Recover the performed physical setup from the saved profile and decision ledger."""
    roster = {
        player["id"]: Performer.from_record(player).setups for player in performing_parts(profile)
    }
    bars = {}
    for (player, bar), row in performed_bars(rows).items():
        if row["instrument"] not in {"keys", "synth"}:
            continue
        candidates = keyboard_setup_candidates(roster[player], row)
        if not candidates:
            raise ValueError(f"Missing performed setup in saved profile: {player}, bar {bar}")
        if not any(setup.max_key_span is not None for setup in candidates):
            continue
        limits = {(s.low, s.high, s.polyphony, s.max_key_span) for s in candidates}
        if len(limits) != 1:
            raise ValueError(f"Ambiguous performed keyboard setup: {player}, bar {bar}")
        bars[player, bar] = candidates[0]
    return bars


def span_stats(variant: Path, review: Record) -> Record:
    """Count written sounding slices and realized grid cells, including holds."""
    assigned = named_keyboard_setups(review["profile"], review["decisions"])
    spans: list[int] = []
    violations = []
    outside = 0
    keybed_violations = []
    for index, player in enumerate(performing_parts(review["profile"]), 1):
        if not any(name == player["id"] for name, _ in assigned):
            continue
        xml = ET.parse(variant / f"parts/P{index}.musicxml")
        for measure in xml.findall("./part/measure"):
            bar = int(measure.attrib["number"])
            setup = assigned.get((player["id"], bar))
            if setup is None:
                continue
            assert setup.max_key_span is not None
            position = previous = 0
            attacks: dict[int, list[tuple[int, int]]] = {}
            for item in measure:
                duration = int(item.findtext("duration", "0"))
                if item.tag == "backup":
                    position -= duration
                elif item.tag == "forward":
                    position += duration
                elif item.tag == "note":
                    if item.find("chord") is None:
                        previous, position = position, position + duration
                    if item.find("pitch") is None:
                        continue
                    step = item.findtext("pitch/step") or ""
                    pitch = (
                        12 * (1 + int(item.findtext("pitch/octave", "0")))
                        + dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))[step]
                        + int(item.findtext("pitch/alter", "0"))
                    )
                    attacks.setdefault(previous, []).append((previous + duration, pitch))
            active: list[tuple[int, int]] = []
            for tick, notes in sorted(attacks.items()):
                active = [note for note in active if note[0] > tick] + notes
                pitches = sorted({pitch for _, pitch in active})
                span = pitches[-1] - pitches[0]
                spans.append(span)
                if span > setup.max_key_span:
                    violations.append([player["id"], bar, tick, pitches])
                outside += int(any(not setup.low <= pitch <= setup.high for pitch in pitches))
                if not keybed_fits(pitches, setup):
                    keybed_violations.append([player["id"], bar, tick, pitches])
    grid = [
        (cell, assigned[player, bar])
        for (player, bar), row in performed_bars(review["decisions"]).items()
        if (player, bar) in assigned
        for cell in row["cells"]
        if cell
    ]
    grid_spans = [max(cell) - min(cell) for cell, _ in grid]
    return {
        "xml_slices": len(spans),
        "xml_over_span": len(violations),
        "xml_max_span": max(spans, default=0),
        "xml_outside_declared_range": outside,
        "xml_violations": violations,
        "xml_outside_keybed": len(keybed_violations),
        "xml_keybed_violations": keybed_violations,
        "grid_outside_keybed": sum(not keybed_fits(cell, setup) for cell, setup in grid),
        "grid_over_span": sum(
            setup.max_key_span is not None and span > setup.max_key_span
            for span, (_, setup) in zip(grid_spans, grid, strict=True)
        ),
        "grid_outside_declared_range": sum(
            any(not setup.low <= pitch <= setup.high for pitch in cell) for cell, setup in grid
        ),
        "grid_max_span": max(grid_spans, default=0),
    }


def verify_chart(folder: Path) -> int:
    text = (folder / "chord-chart.md").read_text()
    chart = [
        (int(bar), int(step), symbol)
        for bar, step, symbol, _ in re.findall(
            r"(?m)^\| (\d+) \| (\d+) \| (.+?) \| (.+?) \|$", text
        )
    ]
    cues = []
    for bar, line in re.findall(r"(?m)^- Bar (\d+): (.+)$", (folder / "cues.md").read_text()):
        for event in line.split(" / "):
            match = re.fullmatch(r"step (\d+): (.+?)(?: \(estimate\))?", event)
            if match and match[2] != "fermata":
                cues.append((int(bar), int(match[1]) - 1, match[2]))
    if Counter(chart) != Counter(cues):
        raise ValueError(f"Chart and score cues disagree: {folder}")
    return len(chart)


def missing_empty_tab_warning(variant: Path, review: Record) -> bool:
    """An unchanged legacy allocation may still have outdated notation exports."""
    for index, player in enumerate(performing_parts(review["profile"]), 1):
        if player["instrument"] not in {"guitar", "bass"}:
            continue
        xml = variant / "parts" / f"P{index}.tab.musicxml"
        root = ET.parse(xml).getroot()
        warning = empty_tab_warning(root, player["instrument"])
        if warning and (
            warning not in [word.text for word in root.findall(".//direction-type/words")]
            or warning not in (variant / "cues.md").read_text()
            or not any(warning in text for text in review.get("warnings", []))
            or any(
                warning not in page.extract_text()
                for page in PdfReader(xml.with_suffix(".pdf")).pages
            )
        ):
            return True
    return False


def replay_variant(variant: Path, output: Path, *, source_override: Record | None = None) -> Record:
    review = read(variant / "review.json")
    source = read(variant / "source.json") if source_override is None else source_override
    profile = review["profile"]
    before = physical(review["decisions"])
    decisions = arrange(source, profile)
    after = physical(decisions)
    changed = [key for key in before.keys() | after.keys() if before.get(key) != after.get(key)]
    original = span_stats(variant, review)
    warning_missing = missing_empty_tab_warning(variant, review)
    rendered = bool(changed) or warning_missing or source_override is not None
    if rendered:
        # Render from the identical saved analysis; do not rerun model inference.
        resolved = source_for_delivery(source, variant)
        report = render_arrangement(resolved, profile, output)
        write(output / "source.json", resolved)
        write(output / "profile.json", profile)
    else:
        # Preserve identical audio, notation and original export if allocation is unchanged.
        copy_arrangement(variant, output)
        report = read(output / "review.json")
        cues = output / "cues.md"
        if MACHINE_GUIDE_NOTICE not in cues.read_text():
            cues.write_text(proposed_cues_with_guide_notice(cues.read_text()))
    spans = span_stats(output, report)
    if any(
        spans[key]
        for key in (
            "xml_over_span",
            "grid_over_span",
            "xml_outside_declared_range",
            "grid_outside_declared_range",
            "xml_outside_keybed",
            "grid_outside_keybed",
        )
    ):
        raise ValueError(f"MiniFreak is still outside the playable limits: {output}")
    if missing_empty_tab_warning(output, report):
        raise ValueError(f"Missing all-rest TAB warning: {output}")
    receipt = score_receipt(output)
    chart_rows = verify_chart(output)
    wav = sf.info(output / "guide.wav")
    practice = list((output / "practice").glob("*.flac"))
    if not practice or any(
        (sf.info(path).frames, sf.info(path).samplerate) != (wav.frames, wav.samplerate)
        for path in practice
    ):
        raise ValueError(f"Practice files do not share the guide clock: {output}")
    if abs(mido.MidiFile(output / "guide.mid").length - wav.duration) > 0.001:
        raise ValueError(f"MIDI and WAV clocks disagree: {output}")
    return {
        "producer": str(variant),
        "source_sha256": digest(variant / "source.json"),
        "review_sha256": digest(variant / "review.json"),
        "profile_sha256": digest(variant / "profile.json"),
        "rendered": rendered,
        "missing_empty_tab_warning_before": warning_missing,
        "changed_player_bars": sorted([list(key) for key in changed]),
        "before": original,
        "after": spans,
        "chord_events": chart_rows,
        "practice_files": len(practice),
        "scores": receipt,
    }


def publish_song(qa_receipt: Path, original_packages: Path, output: Path) -> Record:
    item = read(qa_receipt)
    song = qa_receipt.stem
    old = original_packages / song
    variant = Path(item["inputs"]["review.json"]).parent
    output.mkdir(parents=True)
    arrangement = output / "arrangement"
    result = replay_variant(variant, arrangement)
    publish_score_chart(arrangement, output / "chord-chart.md")
    (output / "minifreak-cover.md").write_text(
        synth_cover_sheet(read(arrangement / "review.json")["decisions"])
    )
    # Retain independently measured section/tone evidence by explicit reference. Do not
    # silently recertify old agent receipts or copy stale score file/checksum catalogs.
    delivery = old / "package" if (old / "package").is_dir() else old
    section = delivery / "section-map.md"
    if not section.is_file():
        section = delivery / "rehearsal/section-map.md"
    if section.is_file():
        shutil.copyfile(section, output / "section-map.md")
    lines = [
        f"# {song} — QA-corrected rehearsal package",
        "",
        MACHINE_GUIDE_NOTICE,
        "",
        (
            "- [Score](arrangement/score.pdf), [MusicXML](arrangement/score.musicxml), "
            "[individual parts](arrangement/parts)"
        ),
        (
            "- [Guide WAV](arrangement/guide.wav), [Guide MIDI](arrangement/guide.mid), "
            "[practice tracks](arrangement/practice)"
        ),
        (
            "- [Machine cues](arrangement/cues.md), [score-facing chord chart](chord-chart.md), "
            "[MiniFreak cover candidates](minifreak-cover.md)"
        ),
        "- [Source manifest](arrangement/source.json), [review ledger](arrangement/review.json)",
        "",
        f"Original delivery and unchanged section/tone/agent evidence: {delivery}",
        (
            "The original delivery is read-only; use the files in this new package for scores and "
            "guide audio. Earlier tone auditions have not been revalidated for the corrected parts."
        ),
        "All estimates still need listening; meter and TAB shift defects are out of scope.",
    ]
    proposal = old / "rehearsal-cues.md"
    if proposal.is_file():
        (output / proposal.name).write_text(proposed_cues_with_guide_notice(proposal.read_text()))
        lines += ["", f"- [Separate proposed live cues]({proposal.name})"]
    if song == "romantic-punch-sleepwalk":
        supplement = read(old / "synth-verification.json")
        synth_variant = Path(supplement["copy_identity"][0]["producer"]["path"]).parents[1]
        result["synth_candidate"] = replay_variant(
            synth_variant, output / "synth-candidate-unverified"
        )
        lines += [
            "",
            (
                "The proposed intro rests first; the main machine Keys guide enters at 0 s. "
                "Do not practice the proposed rest using the machine Keys guide."
            ),
            "",
            (
                "The [separate synth candidate](synth-candidate-unverified/parts/P3.pdf) and "
                "[its guide](synth-candidate-unverified/practice/P3-guide.flac) remain unverified; "
                "they are not evidence of original synth presence."
            ),
        ]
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
    parser.add_argument("qa_receipts", type=Path)
    parser.add_argument("original_packages", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    result = {}
    for item in sorted(args.qa_receipts.glob("*.json")):
        result[item.stem] = publish_song(item, args.original_packages, args.output / item.stem)
        print(item.stem, result[item.stem]["before"], result[item.stem]["after"], flush=True)
    write(args.output / "summary.json", result)


if __name__ == "__main__":
    main()
