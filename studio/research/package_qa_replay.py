"""Replay completed musician QA packages from saved source and profile evidence."""

import argparse
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import mido
import soundfile as sf

from arrangement.allocation import arrange
from arrangement.domain import Record, performing_parts
from arrangement.engine import render_arrangement
from arrangement.percussion_parts import performed_bars
from arrangement.score.export import MACHINE_GUIDE_NOTICE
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


def minifreak_bars(rows: list[Record]) -> dict[str, set[int]]:
    bars: dict[str, set[int]] = {}
    for (player, bar), row in performed_bars(rows).items():
        if row.get("equipment") == "MiniFreak" and row["instrument"] == "synth":
            bars.setdefault(player, set()).add(bar)
    return bars


def span_stats(variant: Path, review: Record) -> Record:
    """Count written sounding slices and realized grid cells, including holds."""
    assigned = minifreak_bars(review["decisions"])
    spans: list[int] = []
    violations = []
    outside = 0
    for index, player in enumerate(performing_parts(review["profile"]), 1):
        if player["id"] not in assigned:
            continue
        xml = ET.parse(variant / f"parts/P{index}.musicxml")
        for measure in xml.findall("./part/measure"):
            bar = int(measure.attrib["number"])
            if bar not in assigned[player["id"]]:
                continue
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
                if span > 36:
                    violations.append([player["id"], bar, tick, pitches])
                outside += int(any(not 36 <= pitch <= 84 for pitch in pitches))
    grid_spans = [
        max(cell) - min(cell)
        for (player, bar), row in performed_bars(review["decisions"]).items()
        if bar in assigned.get(player, set())
        for cell in row["cells"]
        if cell
    ]
    return {
        "xml_slices": len(spans),
        "xml_over_span": len(violations),
        "xml_max_span": max(spans, default=0),
        "xml_outside_band_live_range": outside,
        "xml_violations": violations,
        "grid_over_span": sum(span > 36 for span in grid_spans),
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


def replay_variant(variant: Path, output: Path) -> Record:
    review = read(variant / "review.json")
    source = read(variant / "source.json")
    profile = review["profile"]
    before = physical(review["decisions"])
    decisions = arrange(source, profile)
    after = physical(decisions)
    changed = [key for key in before.keys() | after.keys() if before.get(key) != after.get(key)]
    original = span_stats(variant, review)
    if changed:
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
    if spans["xml_over_span"] or spans["grid_over_span"] or spans["xml_outside_band_live_range"]:
        raise ValueError(f"MiniFreak is still outside the playable limits: {output}")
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
        "rendered": bool(changed),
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
    shutil.copyfile(arrangement / "chord-chart.md", output / "chord-chart.md")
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
