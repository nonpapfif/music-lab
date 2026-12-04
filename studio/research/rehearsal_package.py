"""Index a sealed song-agent run and compare it with its archived delivery."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import wave
import xml.etree.ElementTree as ET
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from arrangement.domain import performing_parts
from arrangement.score.export import MACHINE_GUIDE_NOTICE
from arrangement.score.markings import publish_score_chart
from rearrange_studio.store import save

from .song_agent_legacy_bundle import digest, read, write

Record = dict[str, Any]


def inspect_run(run: Path) -> tuple[Record, dict[str, Record], Path]:
    config = read(run / "run.json")
    draft = max(run.glob("drafts/*/evidence-index.json")).parent
    records = {}
    for step, name in read(draft / "evidence-index.json").items():
        path = Path(name)
        if not path.is_relative_to(run / step):
            raise ValueError(f"Evidence outside expected step: {path}")
        if digest(path) != path.with_suffix(".sha256").read_text().strip():
            raise ValueError(f"Evidence receipt changed: {path}")
        record = read(path)
        if (
            record["step"] != step
            or record["id"] != f"{step}/{path.parent.name}"
            or record["source_path"] != config["audio"]["path"]
            or record["source_sha256"] != config["audio"]["sha256"]
        ):
            raise ValueError(f"Evidence identity changed: {path}")
        for artifact in record["artifacts"]:
            if digest(Path(artifact["path"])) != artifact["sha256"]:
                raise ValueError(f"Artifact changed: {artifact['path']}")
        records[step] = record
    ids = {record["id"] for record in records.values()}
    if any(set(record["dependencies"]) - ids for record in records.values()):
        raise ValueError("Evidence index contains inconsistent dependencies")
    return config, records, draft


def prior_delivery(archive: Path, source_hash: str) -> Record:
    source = read(archive / "source.json")
    analysis = read(archive / "analysis.json")
    if source["sha256"] != source_hash or analysis["source_sha256"] != source_hash:
        raise ValueError("Archive and new run do not identify the same source")
    if digest(archive / "source/input.flac") != source_hash:
        raise ValueError("Archived source changed")
    stems = {}
    for receipt in sorted(archive.glob("local/*/flac-validation.json")):
        for item in read(receipt)["outputs"]:
            path = receipt.parent / Path(item["flac"]).name
            if item["status"] != "passed" or digest(path) != item["flac_sha256"]:
                raise ValueError(f"Archived FLAC failed validation: {path}")
            stems[path.stem] = item["flac_sha256"]
    return {
        "stems": stems,
        "workflow_status": read(archive / "workflow.json")["status"],
        "sections": len(analysis["sections"]),
        "listening_review": analysis["human_listening_review"],
        "unresolved": analysis["unresolved"],
        "score_files": len(list(archive.rglob("*.musicxml"))),
        "source_sha256": source_hash,
    }


def section_table(rows: list[Record]) -> list[str]:
    return [
        "| Bars | Prepared seconds | Candidate label |",
        "| --- | --- | --- |",
        *[
            f"| {row['start_bar']}–{row['end_bar']} | {row['start']:.2f}–{row['end']:.2f} "
            f"| {row['name']} |"
            for row in rows
        ],
    ]


def chord_table(rows: list[Record]) -> list[str]:
    return [
        "| Start bar | Grid step (zero-based) | Through bar | Candidate chord |",
        "| --- | --- | --- | --- |",
        *[
            f"| {row['bar']} | {row['step']} | {row['through_bar']} | {row['symbol']} |"
            for row in rows
        ],
    ]


def source_for_delivery(source: Record, original: Path) -> Record:
    """Resolve media references against the producer, not the copied manifest."""
    resolved = deepcopy(source)
    if resolved.get("mix_path"):
        resolved["mix_path"] = str((original / resolved["mix_path"]).resolve(strict=True))
    for track in resolved.get("tracks", []):
        for field in ("path", "midi_path"):
            if track.get(field):
                track[field] = str((original / track[field]).resolve(strict=True))
    return resolved


def copy_arrangement(variant: Path, output: Path) -> Record:
    """Copy a rendered variant without changing the resumable producer artifacts."""
    source = source_for_delivery(read(variant / "source.json"), variant)
    review = read(variant / "review.json")
    review["source"] = source_for_delivery(review["source"], variant)
    shutil.copytree(variant, output)
    save(output / "source.json", source)
    save(output / "review.json", review)
    if not (output / "chord-chart.md").is_file():
        publish_score_chart(variant, output / "chord-chart.md")
    return source


def proposed_cues_with_guide_notice(proposal: str) -> str:
    """Keep independent live suggestions distinct from the generated practice audio."""
    heading, _, rest = proposal.partition("\n")
    if heading.startswith("# "):
        return heading + "\n\n" + MACHINE_GUIDE_NOTICE + "\n" + rest
    return MACHINE_GUIDE_NOTICE + "\n\n" + proposal


def score_receipt(folder: Path) -> Record:
    result: Record = {"pdf_pages": {}, "musicxml": {}, "parts": []}
    required = [
        "score.pdf",
        "score.musicxml",
        "guide.wav",
        "guide.mid",
        "cues.md",
    ]
    for index, player in enumerate(performing_parts(read(folder / "profile.json")), 1):
        required.extend([f"parts/P{index}.pdf", f"parts/P{index}.musicxml"])
        if player["instrument"] in {"guitar", "bass"}:
            required.extend([f"parts/P{index}.tab.pdf", f"parts/P{index}.tab.musicxml"])
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise ValueError(f"Export lacks required rehearsal files: {missing}")
    for path in sorted(folder.rglob("*.pdf")):
        pages = len(PdfReader(path).pages)
        if pages < 1:
            raise ValueError(f"Empty PDF: {path}")
        result["pdf_pages"][str(path.relative_to(folder))] = pages
    for path in sorted(folder.rglob("*.musicxml")):
        score = ET.parse(path).getroot()
        names = {
            part.attrib["id"]: part.findtext("part-name")
            for part in score.findall("part-list/score-part")
        }
        result["musicxml"][str(path.relative_to(folder))] = [
            {
                "part": part.attrib["id"],
                "name": names[part.attrib["id"]],
                "measures": len(part.findall("measure")),
                "pitched_notes": len(part.findall(".//note/pitch")),
                "rests": len(part.findall(".//note/rest")),
            }
            for part in score.findall("part")
        ]
        if path.name == "score.musicxml":
            result["parts"] = [
                {"id": part.attrib["id"], "name": part.findtext("part-name")}
                for part in score.findall("part-list/score-part")
            ]
    with wave.open(str(folder / "guide.wav"), "rb") as stream:
        result["guide_wav"] = {
            "frames": stream.getnframes(),
            "sample_rate": stream.getframerate(),
            "duration_seconds": stream.getnframes() / stream.getframerate(),
            "channels": stream.getnchannels(),
        }
        if not stream.getnframes():
            raise ValueError("Guide WAV is empty")
    return result


def synth_cover_sheet(decisions: list[Record]) -> str:
    lines = [
        "# MiniFreak rehearsal part candidates",
        "",
        (
            "These sound roles come from the band allocation. Original synth presence and patch "
            "identity need separate evidence and listening."
        ),
        "",
        "| Bar | Player | Source candidate | Cover sound |",
        "| --- | --- | --- | --- |",
    ]
    synths = [
        row for row in decisions if row["status"] == "assigned" and row["instrument"] == "synth"
    ]
    for row in synths:
        lines.append(
            f"| {row['bar']} | {row['player']} | {row['source_instrument']} | "
            f"{row.get('cover_sound') or 'source synth candidate'} |"
        )
    if not synths:
        lines.append("| — | — | No synth assignment | — |")
    return "\n".join(lines) + "\n"


def export_mantra(config: Record, windows: list[Record], template: Path, folder: Path) -> Record:
    folder.mkdir()
    results: Record = {
        "template": str(template),
        "template_sha256": digest(template),
        "windows": [],
    }
    for index, window in enumerate(windows):
        if window["status"] != "candidate":
            continue
        source = Path(window["report_path"])
        target = folder / f"window-{index:04d}.xml"
        completed = subprocess.run(
            [
                config["tone_python"],
                "-c",
                (
                    "import json, sys; from pathlib import Path; "
                    "from mantra_presets import build_mantra; "
                    "build_mantra(Path(sys.argv[1]), Path(sys.argv[2]), "
                    "json.loads(Path(sys.argv[3]).read_text())['mantra_fields'])"
                ),
                str(template),
                str(target),
                str(source),
            ],
            cwd=Path(__file__).resolve().parents[2] / "tone",
            capture_output=True,
            text=True,
            check=False,
        )
        results["windows"].append(
            {
                "start": window["start"],
                "duration": window["duration"],
                "report": str(source),
                "preset": target.name if completed.returncode == 0 else None,
                "sha256": digest(target) if completed.returncode == 0 else None,
                "error": completed.stderr if completed.returncode else None,
            }
        )
    write(folder / "export-receipt.json", results)
    return results


def publish_package(
    run: Path,
    archive: Path,
    output: Path,
    mantra_template: Path | None = None,
    proposed_cues: Path | None = None,
) -> None:
    config, records, draft = inspect_run(run)
    prior = prior_delivery(archive, config["audio"]["sha256"])
    data = {name: record["data"] or {} for name, record in records.items()}
    statuses = {name: record["status"] for name, record in records.items()}
    recording = data["recording"]["timeline"]
    stems = {name: row["sha256"] for name, row in data["separation"]["stems"].items()}
    if prior["stems"] != stems:
        raise ValueError("The source stem identities differ from the archived delivery")
    if recording["tempo"] != config["bpm"] or recording.get("tempo_source") != "user":
        raise ValueError("Prepared grid does not use the independently confirmed tempo")
    output.mkdir(parents=True)
    shutil.copyfile(draft / "draft.md", output / "agent-draft.md")
    shutil.copyfile(draft / "evidence-index.json", output / "evidence-index.json")
    summary: Record = {
        "source_sha256": config["audio"]["sha256"],
        "git_commits": sorted({record["git_commit"] for record in records.values()}),
        "tempo": recording["tempo"],
        "tempo_source": recording["tempo_source"],
        "bars": len(recording["bars"]),
        "beats_per_bar": recording["beats_per_bar"],
        "steps_per_beat": recording["steps_per_beat"],
        "first_downbeat": recording["first_downbeat"],
        "prior": prior,
        "reused_stems": stems,
        "status": statuses,
        "reasons": {name: record.get("reason") for name, record in records.items()},
        "key_candidate": data["key"].get("key_candidate"),
        "arrangement_key_candidate": data["arrangement"].get("arrangement_key_candidate"),
        "raw_note_counts": {
            layer["layer_id"]: layer["note_count"] for layer in data["notes"].get("layers", [])
        },
        "model_hashes": {name: record["model_hash"] for name, record in records.items()},
    }
    section_lines = ["# Section map", "", "Machine candidates on the prepared-audio clock.", ""]
    for key in ("sections", "refined_sections"):
        rows = data[key].get("sections", [])
        summary[key] = len(rows)
        section_lines += [f"## {key}", "", *section_table(rows), ""]
    (output / "section-map.md").write_text("\n".join(section_lines))
    arrangement = data["arrangement"]
    ensemble = arrangement.get("arrangement_chord_candidates", [])
    independent = data["harmony"].get("ensemble_chord_candidates", [])
    summary["arrangement_chords"] = len(ensemble)
    summary["harmony_chords"] = len(independent)
    if arrangement.get("review_path"):
        variant = Path(arrangement["review_path"]).parent
        copy_arrangement(variant, output / "arrangement")
        chart = (output / "arrangement/chord-chart.md").read_text()
    else:
        chart = "# Chord chart\n\nNo rendered score is available.\n"
    chart += "\n## Independent DSP evidence (not score events)\n\n"
    chart += "\n".join(chord_table(independent)) + "\n"
    (output / "chord-chart.md").write_text(chart)
    if proposed_cues is not None:
        (output / "rehearsal-cues.md").write_text(
            proposed_cues_with_guide_notice(proposed_cues.read_text())
        )
    if arrangement.get("review_path"):
        summary["scores"] = score_receipt(output / "arrangement")
        summary["decision_counts"] = dict(
            Counter(row["status"] for row in data["arrangement"]["decisions"])
        )
        summary["assigned_roles"] = dict(
            Counter(
                f"{row['player']} / {row['instrument']}"
                for row in data["arrangement"]["decisions"]
                if row["status"] == "assigned"
            )
        )
        summary["note_model_status"] = data["arrangement"]["note_model_status"]
        summary["separated_guitar_decoder_parts"] = data["arrangement"].get(
            "separated_guitar_decoder_parts", []
        )
        summary["synth_models"] = data["arrangement"].get("tsumugi_synth_models", {})
    tone_dir = output / "tone"
    tone_dir.mkdir()
    (tone_dir / "minifreak-cover.md").write_text(
        synth_cover_sheet(data["arrangement"].get("decisions", []))
    )
    for key in ("guitar_fx", "vocal_fx", "guitar_tone", "synth_tone"):
        write(tone_dir / f"{key}-evidence.json", records[key])
    if mantra_template is not None:
        summary["mantra_exports"] = export_mantra(
            config, data["vocal_fx"].get("windows", []), mantra_template, tone_dir / "mantra"
        )
    for part in data["guitar_tone"].get("parts", []):
        if part["status"] == "candidate":
            source = Path(part["report_path"]).parent
            shutil.copytree(source, tone_dir / f"qc-audition-{part['stem']}")
    if data["synth_tone"].get("selected_source"):
        attempt = run / records["synth_tone"]["id"]
        shutil.copytree(attempt / "match", tone_dir / "minifreak-audition")
        shutil.copytree(attempt / "aligned", tone_dir / "minifreak-reference")
    summary["guitar_fx_windows"] = dict(
        Counter(row["status"] for row in data["guitar_fx"].get("windows", []))
    )
    summary["vocal_fx_windows"] = dict(
        Counter(row["status"] for row in data["vocal_fx"].get("windows", []))
    )
    summary["guitar_tone"] = [
        {
            "stem": part["stem"],
            "start": part["start"],
            "duration": part["duration"],
            "status": part["status"],
            "initial_loss": part.get("report", {}).get("initial_loss"),
            "matched_reload_loss": part.get("report", {}).get("matched_reload_loss"),
        }
        for part in data["guitar_tone"].get("parts", [])
    ]
    summary["synth_tone"] = {
        k: data["synth_tone"].get(k) for k in ("excerpt", "comparison", "selected_source")
    }
    tone_lines = [
        "# Tone audition candidates",
        "",
        "Prepared-audio seconds. Model observations and proxy renders require listening review.",
        "",
        "## Guitar FX",
        "",
        "| Window (s) | Gain candidate | QC starting blocks |",
        "| --- | --- | --- |",
    ]
    for window in data["guitar_fx"].get("windows", []):
        report = window.get("report", {})
        blocks = ", ".join(
            block["name"] for block in report.get("quad_cortex", {}).get("blocks", [])
        )
        tone_lines.append(
            f"| {window['start']:.1f}–{window['start'] + window['duration']:.1f} | "
            f"{report.get('estimates', {}).get('gain', window['status'])} | {blocks} |"
        )
    tone_lines += [
        "",
        "See [guitar FX evidence](guitar_fx-evidence.json) for all settings.",
        "",
        "## DI-library inverse guitar tone",
        "",
    ]
    for part in summary["guitar_tone"]:
        tone_lines.append(
            f"- {part['stem']}, {part['start']:.1f} s, {part['duration']:.1f} s: "
            f"{part['status']}; proxy loss {part['initial_loss']} → {part['matched_reload_loss']}."
        )
    tone_lines += [
        "",
        "## Mantra",
        "",
        "| Window (s) | Active-effect candidates |",
        "| --- | --- |",
    ]
    for window in data["vocal_fx"].get("windows", []):
        report = window.get("report", {})
        presence = ", ".join(k for k, v in report.get("presence", {}).items() if v is True)
        tone_lines.append(
            f"| {window['start']:.1f}–{window['start'] + window['duration']:.1f} | "
            f"{presence or window['status']} |"
        )
    tone_lines += [
        "",
        "See [vocal FX evidence](vocal_fx-evidence.json) for measurements and starting fields.",
        "",
        "## MiniFreak",
        "",
        f"- Status: {statuses['synth_tone']}. {records['synth_tone'].get('reason', '')}",
        "- See [synth tone evidence](synth_tone-evidence.json) for the excerpt and ranking.",
        "",
    ]
    (tone_dir / "candidates.md").write_text("\n".join(tone_lines))
    write(output / "comparison.json", summary)
    # A new checksum catalog describes the copies without changing the agent evidence.
    artifacts = {
        str(path.relative_to(output)): digest(path)
        for path in sorted(output.rglob("*"))
        if path.is_file()
    }
    write(output / "package-sha256.json", artifacts)
    print(output / "comparison.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mantra-template", type=Path)
    parser.add_argument("--proposed-cues", type=Path)
    args = parser.parse_args()
    publish_package(
        args.run.resolve(),
        args.archive.resolve(),
        args.output.resolve(),
        args.mantra_template,
        args.proposed_cues,
    )


if __name__ == "__main__":
    main()
