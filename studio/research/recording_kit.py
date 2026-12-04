"""Freeze and score confirmed guitar takes and known-MIDI hardware captures."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import struct
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import mido
import numpy as np
import pretty_midi
import soundfile as sf

from research.real_guitar_gt import TUNING, digest, pairs, score, written_notes
from research.real_guitar_gt_report import paired_stats
from research.score_loss_ground_truth import fidelity, read_midi

Record = dict[str, Any]
STUDIO = Path(__file__).resolve().parents[1]
CONDITIONS = {"guitar": ("di", "qc"), "synth": ("hw", "v")}
SPLITS = ("validation", "holdout")
BOUNCE_TAIL_SECONDS = 2.0
BOUNCE_TOLERANCE_SECONDS = 0.05
SYNTH_VARIANTS = ("default", "ranker", "combined")
TECHNIQUES = ("bend", "slide", "vibrato", "palm_mute", "hammer_on", "pull_off", "slap")


def guitar_reference(path: Path, bpm: float, beats: int) -> list[Record]:
    """One row per pitched attack on the actual string, with excerpt-relative beat positions."""
    result = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if not {"beat", "duration_beats", "string", "fret"} <= set(reader.fieldnames or []):
            raise ValueError(f"Missing required TAB columns: {path}")
        for row in reader:
            try:
                start = float(Fraction(row["beat"]))
                duration = float(Fraction(row["duration_beats"]))
                string, fret = int(row["string"]), int(row["fret"])
            except (ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
                raise ValueError(f"Invalid TAB event at {path}:{reader.line_num}: {row}") from exc
            kinds = (row.get("technique") or "").split()
            if not (
                0 <= start < beats
                and 0 < duration <= beats - start + 1e-8
                and 1 <= string <= 6
                and 0 <= fret <= 21
                and set(kinds) <= set(TECHNIQUES)
                and None not in row
            ):
                raise ValueError(f"Invalid TAB event at {path}:{reader.line_num}: {row}")
            result.append(
                {
                    "start": start * 60 / bpm,
                    "end": (start + duration) * 60 / bpm,
                    "pitch": TUNING[string - 1] + fret,
                    "string": string,
                    "fret": fret,
                    "kinds": kinds,
                }
            )
    if not result or len({(n["start"], n["string"]) for n in result}) != len(result):
        raise ValueError(f"Empty or duplicate TAB attacks: {path}")
    return sorted(result, key=lambda n: (n["start"], n["string"]))


def midi_reference(path: Path, bpm: float, beats: int) -> list[Record]:
    try:
        messages = [msg for track in mido.MidiFile(path).tracks for msg in track]
        song = pretty_midi.PrettyMIDI(str(path))
        notes = [dict(asdict(n), kinds=[]) for n in read_midi(path)]
    except (
        OSError,
        EOFError,
        ValueError,
        IndexError,
        KeyError,
        TypeError,
        OverflowError,
        ZeroDivisionError,
        struct.error,
    ) as exc:
        raise ValueError(f"Invalid MIDI label: {path} ({type(exc).__name__}: {exc})") from exc
    if any(not msg.is_meta and msg.type not in ("note_on", "note_off") for msg in messages):
        raise ValueError(f"Expected note-only MIDI without program changes or controls: {path}")
    _, tempos = song.get_tempo_changes()
    if len(tempos) != 1 or not math.isclose(float(tempos[0]), bpm, abs_tol=0.01):
        raise ValueError(f"MIDI tempo differs from the fixed session tempo: {path}")
    if any(i.is_drum or i.pitch_bends or i.control_changes for i in song.instruments):
        raise ValueError(f"Expected note-only MIDI without bends or pedal data: {path}")
    if not notes or max(n["end"] for n in notes) > beats * 60 / bpm + 0.001:
        raise ValueError(f"Empty or out-of-range MIDI: {path}")
    return notes


def validate_splits(spec: Record, meta: dict[tuple[str, str], Record], split: str) -> None:
    """Check every declared allocation before inspecting any selected audio or labels."""
    if split not in SPLITS:
        raise ValueError(f"Unknown requested split: {split!r}")
    for (take_id, condition), note in meta.items():
        if note.get("split") not in SPLITS:
            raise ValueError(
                f"Unknown metadata split for {take_id}--{condition}: {note.get('split')!r}"
            )
    reserved_pickups = set(spec.get("reserved_pickups", []))
    for take in spec["takes"]:
        take_id = take["id"]
        conditions = take["conditions"]
        if set(conditions) != set(CONDITIONS[take["kind"]]):
            raise ValueError(f"Invalid conditions: {take_id}")
        for condition, allocation in conditions.items():
            item_id = f"{take_id}--{condition}"
            if allocation not in SPLITS:
                raise ValueError(f"Unknown kit split for {item_id}: {allocation!r}")
            capture = meta.get((take_id, condition))
            if capture and capture["split"] != allocation:
                raise ValueError(f"Capture metadata split differs from kit: {item_id}")
        # Unversioned historical diagnostic fixtures retain their original split layout.
        if spec.get("schema_version") == 1 and len(set(conditions.values())) != 1:
            raise ValueError(
                f"Versioned kit must keep the complete performance in one split: {take_id}"
            )
        actual_pickup = meta.get((take_id, "di"), {}).get("setup")
        if "validation" in conditions.values() and (
            take.get("pickup") in reserved_pickups or actual_pickup in reserved_pickups
        ):
            raise ValueError(
                f"Reserved pickup requires the complete performance in holdout: {take_id}"
            )


def freeze(root: Path, dest: Path, split: str, variants: list[str]) -> Record:
    """Snapshot selected, confirmed inputs before inference; never read the other split's WAVs."""
    if dest.exists():
        raise FileExistsError(dest)
    spec_path = root / "kit.json"
    meta_path = root / "capture-notes.csv"
    spec = json.loads(spec_path.read_text())
    with meta_path.open(newline="") as handle:
        meta_rows = list(csv.DictReader(handle))
    meta = {(r["id"], r["condition"]): r for r in meta_rows}
    if len(meta) != len(meta_rows):
        raise ValueError("Duplicate capture metadata")
    ids = [t["id"] for t in spec["takes"]]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[a-z0-9-]+", i) for i in ids):
        raise ValueError("Invalid or duplicate take IDs")
    validate_splits(spec, meta, split)
    frozen: Record = {
        "split": split,
        "variants": variants,
        "kit_sha256": digest(spec_path),
        "capture_notes_sha256": digest(meta_path),
        "items": [],
        "pending": [],
    }
    for take in spec["takes"]:
        take_id, kind = take["id"], take["kind"]
        bpm = float(take["bpm"])
        beats = take["bars"] * take["beats_per_bar"]
        if not 4 <= bpm <= 300 or not isinstance(beats, int) or beats <= 0:
            raise ValueError(f"Invalid clock: {take_id}")
        for condition, allocation in take["conditions"].items():
            if allocation != split:
                continue
            item_id = f"{take_id}--{condition}"
            note = meta.get((take_id, condition), {})
            source = root / "captures" / f"{item_id}.wav"
            label = (
                root
                / ("labels" if kind == "guitar" else "midi")
                / (take_id + (".csv" if kind == "guitar" else ".mid"))
            )
            if not source.is_file() or not label.is_file() or note.get("confirmed") != "yes":
                frozen["pending"].append(
                    {"id": item_id, "reason": "Missing WAV, label, or confirmation"}
                )
                continue
            try:
                latency = float(note["latency_ms"]) / 1000
                if not math.isfinite(latency) or abs(latency) > 0.5:
                    raise ValueError("Invalid measured latency")
                label_hash = digest(label)
                reference = (
                    guitar_reference(label, bpm, beats)
                    if kind == "guitar"
                    else midi_reference(label, bpm, beats)
                )
                if digest(label) != label_hash:
                    raise ValueError("Reference changed during freeze")
                info = sf.info(source)
                if info.channels not in (1, 2) or (kind == "guitar" and info.channels != 1):
                    raise ValueError("Unexpected channel count")
                expected_duration = beats * 60 / bpm + BOUNCE_TAIL_SECONDS
                if abs(info.duration - expected_duration) > BOUNCE_TOLERANCE_SECONDS:
                    raise ValueError(
                        f"Capture duration {info.duration:.3f} s; expected "
                        f"{expected_duration:.3f} s ±{BOUNCE_TOLERANCE_SECONDS:.3f} s "
                        "(excerpt plus two-second tail; exclude the count-in)"
                    )
                if min(n["start"] + latency for n in reference) < -0.001:
                    raise ValueError("Reference precedes capture start")
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, csv.Error) as exc:
                frozen["pending"].append({"id": item_id, "reason": str(exc)})
                continue
            # QC must be the same DI, even if the QC condition itself is held out.
            di = root / "captures" / f"{take_id}--di.wav"
            if condition == "qc" and (
                not di.is_file() or meta.get((take_id, "di"), {}).get("confirmed") != "yes"
            ):
                frozen["pending"].append({"id": item_id, "reason": "Missing confirmed DI"})
                continue
            patch_name = (note.get("patch_file") or "").strip()
            patch = root / "patches" / patch_name
            if patch_name and (Path(patch_name).name != patch_name or not patch.is_file()):
                frozen["pending"].append(
                    {"id": item_id, "reason": f"Missing or invalid patch export: {patch_name}"}
                )
                continue
            frozen["items"].append(
                {
                    "id": item_id,
                    "take": take_id,
                    "song": take["song"],
                    "condition": condition,
                    "kind": kind,
                    "bpm": bpm,
                    "beats_per_bar": take["beats_per_bar"],
                    "source": str(source.resolve()),
                    "source_sha256": digest(source),
                    "sample_rate": info.samplerate,
                    "channels": info.channels,
                    "duration_seconds": info.duration,
                    "subtype": info.subtype,
                    "label": str(label.resolve()),
                    "label_sha256": label_hash,
                    "latency_seconds": latency,
                    "nominal_reference": reference,
                    "reference": [
                        dict(n, start=max(0, n["start"] + latency), end=n["end"] + latency)
                        for n in reference
                    ],
                    "metadata": note,
                    "paired_di_sha256": digest(di) if condition == "qc" else None,
                    "patch_sha256": digest(patch) if patch_name else None,
                }
            )
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "FROZEN.json").write_text(json.dumps(frozen, indent=2) + "\n")
    (dest / "FROZEN.md").write_text(
        f"# Recording input freeze\n\nSplit: {split}. Confirmed items: {len(frozen['items'])}. "
        f"Pending: {len(frozen['pending'])}.\n\n"
        "FROZEN.json records input and reference SHA-256 hashes before inference. "
        "Each song/take retains its preassigned split. Use a new output for changed inputs.\n"
    )
    return frozen


def evaluate(item: Record, dest: Path, variant: str) -> Record:
    from acoustic.analyzer import AudioAnalyzer
    from acoustic.note_model import NoteSpan
    from arrangement.allocation import arrange, parts
    from arrangement.score.notation import score_xml
    from arrangement.score.tablature import tab_xml

    audio, label = Path(item["source"]), Path(item["label"])
    if digest(audio) != item["source_sha256"] or digest(label) != item["label_sha256"]:
        raise ValueError(f"Frozen input changed: {item['id']}")
    kind = item["kind"]
    source = AudioAnalyzer().analyze(
        audio,
        dest,
        bpm=item["bpm"],
        beats_per_bar=item["beats_per_bar"],
        first_downbeat=0.0,
        steps_per_beat=4,
        stems={kind: audio},
        synth_pitch_ranker=variant == "ranker",
        synth_pitch_combined=variant == "combined",
    )
    track = next(t for t in source["tracks"] if t["name"] == kind)
    if source["mix_sha256"] != item["source_sha256"] or track["sha256"] != item["source_sha256"]:
        raise ValueError(f"Analysis receipt differs from frozen WAV: {item['id']}")
    raw = track["model_notes"]
    ref = item["reference"]
    backend = track["transcription_backend"]
    if backend != "basic_pitch_onnx_and_spectrum":
        raise ValueError(f"Expected Basic Pitch model analysis, got {backend}")
    row = {
        "id": item["id"],
        "take": item["take"],
        "song": item["song"],
        "condition": item["condition"],
        "decoder": variant,
        "backend": backend,
        "source_sha256": item["source_sha256"],
        "patch_sha256": item["patch_sha256"],
        "paired_di_sha256": item["paired_di_sha256"],
        "raw": score(ref, raw),
        "raw_notes": raw,
    }
    if kind == "synth":

        def spans(notes: list[Record]) -> list[NoteSpan]:
            return [NoteSpan(n["pitch"], n["start"], n["end"], 1.0) for n in notes]

        row["register"] = fidelity(spans(ref), spans(raw))
    else:
        profile = json.loads((STUDIO / "profiles/band-live.json").read_text())
        allocation = arrange(source, profile)
        written = []
        for index, (player, bars) in enumerate(parts(source, profile, allocation)):
            if player["instrument"] == "guitar":
                xml = tab_xml(
                    score_xml(
                        source["title"],
                        source["tempo"],
                        [(player, bars)],
                        allocation,
                        source,
                        part_only=True,
                    ),
                    "guitar",
                )
                path = dest / f"part-{index}.tab.musicxml"
                path.write_bytes(xml)
                written.extend(written_notes(path, source))
        nominal = item["nominal_reference"]
        row["tab"] = score(nominal, written, tab=True)
        row["tab_audio_clock"] = score(ref, written, tab=True)
        row["written_notes"] = written
        row["palm_mute"] = score(
            [n for n in nominal if "palm_mute" in n["kinds"]],
            [n for n in written if "P.M." in n["marks"]],
        )
        row["reachability"] = {
            technique: {
                "n": len(targets),
                "raw_at_50ms": len(pairs(targets, raw)),
                "raw_at_100ms": len(pairs(targets, raw, tolerance=0.1)),
            }
            for technique in TECHNIQUES
            if (targets := [n for n in ref if technique in n["kinds"]])
        }
    (dest / "result.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


def report(dest: Path, frozen: Record, rows: list[Record], failures: list[Record]) -> None:
    lines = [
        "# Recording kit note evaluation",
        "",
        f"Split: **{frozen['split']}**. Confirmed captures: {len(frozen['items'])}.",
        "Reference: confirmed TAB attack/gate or exact MIDI command gate.",
        "Onset ≤50 ms; pitch ≤50 cents; offset ≤max(50 ms, 20% reference duration).",
        (
            "Gate scores measure adherence to the written duration, not acoustic release truth. "
            "TAB uses actual written MusicXML against the intended grid. "
            "Raw notes use the declared transport-latency adjustment. "
            "Technique reachability is not classification."
        ),
        "No automatic pitch-label correction or prediction-dependent alignment is used.",
        "",
        "| Take | Decoder | Reference n | Estimated n | Onset/pitch F1 | Offset F1 | TAB F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_take: dict[tuple[str, str, str], Record] = {}
    for row in rows:
        raw = row["raw"]
        f1 = raw["onset_pitch_f1"]
        groups[row["condition"], row["decoder"]].append(f1)
        by_take[row["take"], row["condition"], row["decoder"]] = row
        tab = f"{row['tab']['tab_f1']:.3f}" if "tab" in row else "—"
        lines.append(
            f"| {row['id']} | {row['decoder']} | {raw['n']} | {raw['m']} | "
            f"{f1:.3f} | {raw['onset_offset_f1']:.3f} | {tab} |"
        )
    lines += [
        "",
        "## Macro onset/pitch F1",
        "",
        "| Condition | Decoder | n | Mean | SD |",
        "|---|---|---:|---:|---:|",
    ]
    for (condition, decoder), values in sorted(groups.items()):
        lines.append(
            f"| {condition} | {decoder} | {len(values)} | "
            f"{np.mean(values):.3f} | {np.std(values):.3f} |"
        )
    lines += [
        "",
        "## Paired onset/pitch F1 differences",
        "",
        "| Comparison (second minus first) | n | Delta | Song-cluster 95% interval |",
        "|---|---:|---:|---|",
    ]
    comparisons = [(("di", "default"), ("qc", "default")), (("v", "default"), ("hw", "default"))]
    comparisons += [
        ((c, "default"), (c, v)) for c in ("hw", "v") for v in frozen["variants"] if v != "default"
    ]
    for a, b in comparisons:
        matches = []
        for (take, condition, decoder), first in by_take.items():
            if (condition, decoder) != a or (second := by_take.get((take, *b))) is None:
                continue
            if (
                a[0] == "di"
                and b[0] == "qc"
                and first["source_sha256"] != second["paired_di_sha256"]
            ):
                continue
            if (
                a[0] == "v"
                and b[0] == "hw"
                and (not first["patch_sha256"] or first["patch_sha256"] != second["patch_sha256"])
            ):
                continue
            matches.append(
                (first["song"], first["raw"]["onset_pitch_f1"], second["raw"]["onset_pitch_f1"])
            )
        if matches:
            stats = paired_stats(matches)
            interval = (
                f"[{stats['low']:+.3f}, {stats['high']:+.3f}]"
                if len({s for s, _, _ in matches}) > 1
                else "One song; not estimable"
            )
            lines.append(
                f"| {'/'.join(a)} → {'/'.join(b)} | {len(matches)} | "
                f"{stats['delta']:+.3f} | {interval} |"
            )
    lines += ["", "## Pending or failed", ""]
    issues = frozen["pending"] + failures
    lines.extend(f"- {r['id']}: {r['reason']}" for r in issues)
    if not issues:
        lines.append("- None in selected split.")
    lines += [
        "",
        "## Scope",
        "",
        (
            "Small within-player direction check. QC conditions share their DI performance. "
            "Hardware/V pairs require the same exported patch hash. Patch exports and routing "
            "notes are provenance; tone parameter recovery, "
            "listening, separation and real-mix accuracy require separate evaluation."
        ),
        (
            "See results.json for pitch register, TAB, palm-mute and technique detail, "
            "and FROZEN.json for labels and input identities."
        ),
    ]
    (dest / "REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    from acoustic.note_model import MODEL
    from stem_separation.runtime import assets_root

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recorded_folder", type=Path)
    parser.add_argument("output", type=Path, help="New external result folder")
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument(
        "--synth-variants",
        action="store_true",
        help="Also compare the installed opt-in ranker and combined decoder",
    )
    args = parser.parse_args()
    variants = list(SYNTH_VARIANTS) if args.synth_variants else ["default"]
    try:
        frozen = freeze(args.recorded_folder, args.output, args.split, variants)
    except ValueError as exc:
        parser.error(str(exc))
    models = [MODEL, assets_root() / "models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx"]
    provenance = {
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=STUDIO, text=True
        ).strip(),
        "command": [sys.executable, "-m", "research.recording_kit", *sys.argv[1:]],
        "git_status": subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=STUDIO, text=True
        ).splitlines(),
        "scorer_sha256": digest(Path(__file__)),
        "real_gt_sha256": digest(STUDIO / "research/real_guitar_gt.py"),
        "models": {str(p): digest(p) if p.is_file() else None for p in models},
    }
    (args.output / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
    rows: list[Record] = []
    failures: list[Record] = []
    for item in frozen["items"]:
        for variant in variants if item["kind"] == "synth" else ["default"]:
            try:
                rows.append(evaluate(item, args.output / item["id"] / variant, variant))
            except (OSError, ValueError, RuntimeError) as exc:
                failures.append({"id": f"{item['id']}/{variant}", "reason": str(exc)})
    (args.output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    report(args.output, frozen, rows, failures)
    return 2 if failures or frozen["pending"] or not rows else 0


if __name__ == "__main__":
    raise SystemExit(main())
