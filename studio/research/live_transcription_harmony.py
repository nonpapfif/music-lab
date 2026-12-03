"""Replay actual Studio chord/key outputs and cached separator outputs."""

from __future__ import annotations

import argparse
import importlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from acoustic.analyzer import AudioAnalyzer
from acoustic.features import RATE
from acoustic.media import decode
from acoustic.note_model import BasicPitch
from research.chord_accuracy import adjusted_reference, digest, markings, metrics, write
from research.chord_datasets import exact_pitch_set_chords, midi_chords
from research.key_accuracy import score as key_score
from research.live_transcription import selected_predictions
from research.live_transcription_data import clip_notes
from research.transcription_gt.metrics import score as note_score

Record = dict[str, Any]


def key_label(label: str | None) -> str | None:
    if not label:
        return None
    root, mode = label.split()
    return f"{root} {mode.lower()}"


def reference_chords(item: Record) -> list[list[Any]]:
    chords = item["chords"]
    if item["dataset"] == "slakh":
        # The previous all-source MIDI can include tracks that were never rendered.
        # Reuse the exact source indices from the frozen separation record.
        dry_record = json.loads((Path(item["dry"]) / "record.json").read_text())
        yaml = importlib.import_module("yaml")
        meta = yaml.safe_load(Path(item["metadata"]).read_text())["stems"]
        rendered = {
            index for index, name in enumerate(meta) if name in dry_record["label_assignments"]
        }
        chords = midi_chords(
            Path(item["annotation"]),
            item["offset"],
            item["duration"],
            instrument_indices=rendered,
        )
    return chords


def harmony_row(item: Record, row: Record, root: Path) -> Record:
    target = root / "harmony" / item["id"] / row["condition"] / "metrics.json"
    if target.exists():
        return json.loads(target.read_text())
    path = Path(row["mix"])
    if digest(path) != row["mix_sha256"]:
        raise ValueError(f"Changed mix audio: {path}")
    # GuitarSet is a known guitar recording; Slakh mix-only uses the DSP route.
    guitar = item["dataset"] == "guitarset"
    source = AudioAnalyzer().analyze(
        path,
        target.parent / "studio",
        backend="auto" if guitar else "dsp",
        stems={"guitar": path} if guitar else None,
        steps_per_beat=4,
    )
    chords = reference_chords(item)
    reference = adjusted_reference(chords, source["duration_seconds"])
    estimate = markings(source)
    key = key_label(item["key"])
    result = {
        "id": item["id"],
        "group": item["group"],
        "dataset": item["dataset"],
        "split": item["split"],
        "condition": row["condition"],
        "chords": metrics(reference, estimate),
        "all_midi_chords": metrics(
            adjusted_reference(item["chords"], source["duration_seconds"]), estimate
        )
        if not guitar
        else None,
        "estimated_chords": estimate,
        "estimated_key": source["key_candidate"],
        "key_score": key_score(key, source["key_candidate"]) if key else None,
    }
    if guitar:
        notes = source["tracks"][0]["model_notes"]
        result["note"] = note_score(
            [n for n in item["notes"]["guitar"] if n["start"] >= 0.10],
            [n for n in notes if n["start"] >= 0.10],
        )
    write(target, result)
    return result


def separated(root: Path, item: Record, selection: Record, model: BasicPitch) -> list[Record]:
    """Use exactly the saved SW output used in round 2, plus the Mega synth diagnostic."""
    records = []
    for role, model_dir, filename, family in (
        ("guitar", "sw", "guitar.wav", "guitar"),
        ("keys", "sw", "piano.wav", "keys"),
        ("synth", "mega", "synth.wav", "synth"),
    ):
        reference = [n for n in item["notes"][role] if n["start"] >= 0.10]
        if not reference:
            continue
        directory = Path(item[model_dir])
        raw = directory / filename
        if not raw.exists():
            raise ValueError(f"Missing frozen separator output: {raw}")
        receipt = json.loads((directory / "raw-manifest.json").read_text())
        if digest(Path(item["wet"]) / "mixture.wav") != receipt["input_sha256"]:
            raise ValueError(f"Separator input mismatch: {raw}")
        hashes = json.loads((directory / "raw-files.json").read_text())
        if digest(raw) != hashes[raw.stem]:
            raise ValueError(f"Changed saved separator output: {raw}")
        # Use the same peak-limiting delivery gain proven against the default CLI by round 2.
        audio, rate = sf.read(raw, always_2d=True, dtype="float64")
        peak = float(np.max(np.abs(audio)))
        audio *= min(1.0, 0.98 / peak) if peak else 1.0
        folder = root / "separated" / item["id"] / role
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "delivered.wav"
        sf.write(path, audio, rate, subtype="FLOAT")
        x = decode(path)
        if abs(len(x) / RATE - item["duration"]) > 0.002:
            raise ValueError(f"Separator output duration mismatch: {raw}")
        chosen = selection[family]["selected"]
        baseline, candidate, features, triggered = selected_predictions(model, x, family, chosen)
        result = {
            "id": item["id"],
            "group": item["group"],
            "dataset": "slakh",
            "target": role,
            "condition": "live-separated",
            "model": receipt["model"],
            "model_sha256": receipt["model_sha256"],
            "audio_sha256": digest(raw),
            "triggered": triggered,
            "features": features,
            "baseline": note_score(reference, [asdict(n) for n in baseline if n.start >= 0.10]),
            "candidate": note_score(reference, [asdict(n) for n in candidate if n.start >= 0.10]),
        }
        records.append(result)
        write(folder / "metrics.json", result)
        if role == "keys" and item["notes"]["piano"]:
            piano_ref = [n for n in item["notes"]["piano"] if n["start"] >= 0.10]
            piano_result = {
                **result,
                "target": "piano",
                "baseline": note_score(piano_ref, [asdict(n) for n in baseline if n.start >= 0.10]),
                "candidate": note_score(
                    piano_ref, [asdict(n) for n in candidate if n.start >= 0.10]
                ),
            }
            records.append(piano_result)
            write(folder / "piano-metrics.json", piano_result)
    return records


def round1_pairs(root: Path, tag: str) -> list[Record]:
    """Replay cached clean/live pairs using independently verified source clocks."""
    base = root.parent
    separation = base / "separation-sdr"
    alignments = json.loads((root / "round1-alignments.json").read_text())
    by_track = {
        name: {row["name"]: row for row in alignments if row["track"] == name}
        for name in sorted({row["track"] for row in alignments})
    }
    midi_root = base / "arrangement-cover/Slakh2100_MIDIs/slakh2100_flac_redux/test"
    pm = importlib.import_module("pretty_midi")
    model = BasicPitch()
    records = []
    for name, alignment in by_track.items():
        source = separation / "datasets/slakh-active-synth-excerpts" / name
        labels = json.loads((source / "download.json").read_text())["stems"]
        midi_path = midi_root / name / "all_src.mid"
        midi = pm.PrettyMIDI(str(midi_path))
        notes: dict[str, list[Record]] = {
            target: [] for target in ("guitar", "keys", "piano", "synth")
        }
        pitched_notes: list[Any] = []
        invalid_targets: set[str] = set()
        chord_valid = True
        duration = 30.0
        for label in labels:
            instrument = midi.instruments[int(label["name"][1:])]
            if label["class"] == "Drums":
                if not instrument.is_drum:
                    raise ValueError(f"MIDI source mismatch: {name}")
                continue
            if pm.program_to_instrument_name(int(instrument.program)) != label["program"]:
                raise ValueError(f"MIDI source program mismatch: {name}")
            cls = label["class"]
            targets = []
            if cls == "Guitar":
                targets.append("guitar")
            if cls in ("Piano", "Organ") or cls.startswith("Synth"):
                targets.append("keys")
            if cls == "Piano":
                targets.append("piano")
            if cls.startswith("Synth"):
                targets.append("synth")
            match = alignment[label["name"]]
            if match["sha256"] != label["sha256"] or digest(Path(match["clip"])) != match["sha256"]:
                raise ValueError(f"Alignment member hash differs: {name}/{label['name']}")
            if match["silent"]:
                continue
            if not match["valid"]:
                invalid_targets.update(targets)
                chord_valid = False
                continue
            clipped = clip_notes(
                [{"start": n.start, "end": n.end, "pitch": n.pitch} for n in instrument.notes],
                duration,
                match["offset"],
            )
            for target in targets:
                notes[target].extend(clipped)
            pitched_notes.extend(
                pm.Note(velocity=80, pitch=n["pitch"], start=n["start"], end=n["end"])
                for n in clipped
            )
        chords = exact_pitch_set_chords(pitched_notes, 0.0, duration) if chord_valid else None
        valid_offsets = [
            row["offset"] for row in alignment.values() if row["valid"] and not row["silent"]
        ]
        key = (
            key_label(pm.key_number_to_key_name(midi.key_signature_changes[0].key_number))
            if chord_valid
            and valid_offsets
            and len(midi.key_signature_changes) == 1
            and midi.key_signature_changes[0].time <= min(valid_offsets)
            else None
        )
        for condition in ("clean", "live"):
            destination = root / "round1" / tag / name / condition
            target = destination / "metrics.json"
            if target.exists():
                records.append(json.loads(target.read_text()))
                continue
            mix = separation / "datasets/live-slakh-active" / condition / name / "mixture.wav"
            run = separation / "runs/slakh-active" / condition / name
            sw = json.loads((run / "guitar-bsroformer/manifest.json").read_text())
            if digest(mix) != sw["input_sha256"]:
                raise ValueError(f"Cached SW input hash mismatch: {name}/{condition}")
            stems = {}
            for stem in sw["stems"]:
                path = Path(stem["flac"])
                if digest(path) != stem["flac_sha256"]:
                    raise ValueError(f"Cached SW stem hash mismatch: {path}")
                stems[stem["name"]] = path
            previous = root / "round1/master" / name / condition / "studio/source.json"
            if tag == "master-corrected" and previous.exists():
                report = json.loads(previous.read_text())
                if report["mix_sha256"] != digest(mix):
                    raise ValueError(f"Cached analyzer source identity differs: {previous}")
            else:
                report = AudioAnalyzer().analyze(
                    mix, destination / "studio", backend="auto", stems=stems, steps_per_beat=4
                )
            actual = {t["name"]: t["model_notes"] for t in report["tracks"]}
            mega = run / "mvsep-mega-53"
            receipt = json.loads((mega / "raw-manifest.json").read_text())
            if digest(mix) != receipt["input_sha256"]:
                raise ValueError(f"Cached Mega input hash mismatch: {name}/{condition}")
            synth = model.predict(decode(mega / "synth.wav"), family="synth")
            actual["synth"] = [asdict(n) for n in synth]
            scores = {}
            for role, ref in notes.items():
                if role in invalid_targets or not ref:
                    continue
                estimate = actual["piano" if role == "keys" else role]
                scores[role] = note_score(
                    [n for n in ref if n["start"] >= 0.10],
                    [n for n in estimate if n["start"] >= 0.10],
                )
            record = {
                "id": name,
                "condition": condition,
                "duration": duration,
                "alignment": alignment,
                "invalid_targets": sorted(invalid_targets),
                "annotation_sha256": digest(midi_path),
                "mix_sha256": digest(mix),
                "sw_sha256": sw["model_sha256"],
                "mega_sha256": receipt["model_sha256"],
                "notes": scores,
                "chords": metrics(
                    adjusted_reference(chords, report["duration_seconds"]), markings(report)
                )
                if chords is not None
                else None,
                "key": key,
                "estimated_key": report["key_candidate"],
                "key_score": key_score(key, report["key_candidate"]) if key else None,
            }
            records.append(record)
            write(target, record)
            print(name, condition, flush=True)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("harmony", "separated", "round1"))
    parser.add_argument("--split", default="test", choices=("tune", "test"))
    parser.add_argument("--dataset", choices=("guitarset", "slakh"))
    parser.add_argument("--tag", default="master-corrected")
    args = parser.parse_args()
    root = args.root
    if args.stage == "round1":
        write(root / f"round1-{args.tag}.json", round1_pairs(root, args.tag))
        return
    items = {
        item["id"]: item
        for item in json.loads((root / "manifest.json").read_text())
        if item["split"] == args.split and (args.dataset is None or item["dataset"] == args.dataset)
    }
    result = []
    if args.stage == "harmony":
        rows = json.loads((root / f"{args.split}-manifest.json").read_text())
        for row in rows:
            if row["target"] == "guitar" and row["song"] in items:
                result.append(harmony_row(items[row["song"]], row, root))
                print(row["id"], flush=True)
    else:
        model = BasicPitch()
        selection = json.loads((root / "selection.json").read_text())
        for item in items.values():
            if item["dataset"] == "slakh":
                result.extend(separated(root, item, selection, model))
                print(item["id"], flush=True)
    suffix = f"-{args.dataset}" if args.dataset else ""
    write(root / f"{args.stage}-{args.split}{suffix}.json", result)


if __name__ == "__main__":
    main()
