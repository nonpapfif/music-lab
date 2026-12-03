"""Freeze live transcription excerpts using prior round datasets and renders."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

import research
from research.chord_accuracy import digest, write
from research.chord_datasets import midi_chords

Record = dict[str, Any]
RATE = 44100
CONDITIONS = ("clean", "room", "crowd", "bleed", "aac", "opus", "live")
TARGETS = ("guitar", "keys", "synth")


def renderer(root: Path) -> Any:
    # Import the pinned separation worker's generator without copying it into Git.
    directory = root / "renderer/research"
    for name, expected in (
        (
            "live_separation_conditions.py",
            "69669d9b220593bf090d7453b6e79e51596c586c91d5fba73511549a54923ef5",
        ),
        (
            "separation_benchmark.py",
            "2555382f8d7fc4d20b094a92540bc6ec2eb6c826eef07986460ebfd65a64e297",
        ),
    ):
        if digest(directory / name) != expected:
            raise ValueError(f"Renderer source hash mismatch: {name}")
    if str(directory) not in research.__path__:
        research.__path__.insert(0, str(directory))
    return importlib.import_module("research.live_separation_conditions")


def clip_notes(notes: list[Record], duration: float, offset: float = 0.0) -> list[Record]:
    return [
        {
            "pitch": int(n["pitch"]),
            "start": max(0.0, n["start"] - offset),
            "end": min(duration, n["end"] - offset),
        }
        for n in notes
        if n["end"] > offset and n["start"] < offset + duration
    ]


def freeze(root: Path) -> list[Record]:
    """Select only from pre-existing data; no prediction or metric read."""
    base = root.parent
    chords = json.loads((base / "chords/guitarset-manifest.json").read_text())
    guitar = []
    for row in chords:
        player, song, role = row["id"].split("_")
        progression = song.split("-")[0][-1]
        if role != "comp":
            continue
        if int(player) < 3 and progression in ("1", "2"):
            split = "tune"
        elif int(player) >= 3 and progression == "3":
            split = "test"
        else:
            continue
        guitar.append({**row, "split": split, "group": song.split("-")[0]})
    # Balance tuning cost without selecting on model scores.
    order = lambda r: hashlib.sha256(("live-v1|" + r["id"]).encode()).hexdigest()
    selected = sorted([r for r in guitar if r["split"] == "tune"], key=order)[:24]
    selected += sorted([r for r in guitar if r["split"] == "test"], key=order)
    records = []
    for row in selected:
        label = Path(row["annotation"])
        audio = Path(row["audio"])
        if digest(audio) != row["audio_sha256"] or digest(label) != row["annotation_sha256"]:
            raise ValueError(f"Changed GuitarSet source: {row['id']}")
        jam = json.loads(label.read_text())
        duration = min(20.0, sf.info(audio).duration)
        notes = [
            {"pitch": round(n["value"]), "start": n["time"], "end": n["time"] + n["duration"]}
            for a in jam["annotations"]
            if a["namespace"] == "note_midi"
            for n in a["data"]
        ]
        key = next(a for a in jam["annotations"] if a["namespace"] == "key_mode")
        records.append(
            {
                "id": row["id"],
                "dataset": "guitarset",
                "split": row["split"],
                "group": row["group"],
                "duration": duration,
                "offset": 0.0,
                "audio": str(audio),
                "audio_sha256": row["audio_sha256"],
                "annotation": str(label),
                "annotation_sha256": row["annotation_sha256"],
                "notes": {"guitar": clip_notes(notes, duration)},
                "chords": row["reference"],
                "key": key["data"][0]["value"].replace(":", " "),
            }
        )
    previous = base / "separation-sdr/round2"
    frozen = json.loads((previous / "frozen-dataset.json").read_text())
    receipts = json.loads((previous / "frozen-rendered.json").read_text())
    if digest(previous / "frozen-dataset.json") != receipts["dataset_sha256"]:
        raise ValueError("Separation source dataset changed")
    midi_root = base / "arrangement-cover/Slakh2100_MIDIs/slakh2100_flac_redux"
    pretty_midi = importlib.import_module("pretty_midi")
    yaml = importlib.import_module("yaml")
    for row in frozen["tracks"]:
        partition, track = row["split"], row["track"]
        rendered = previous / "rendered" / partition / track
        receipt = rendered / "conditions.json"
        if digest(receipt) != receipts["render_receipts"][f"{partition}/{track}"]:
            raise ValueError(f"Changed render receipt: {track}")
        metadata = previous / "source" / partition / track / "metadata.yaml"
        if digest(metadata) != row["metadata_sha256"]:
            raise ValueError(f"Changed metadata: {track}")
        meta = yaml.safe_load(metadata.read_text())["stems"]
        midi_path = midi_root / partition / track / "all_src.mid"
        midi = pretty_midi.PrettyMIDI(str(midi_path))
        expected = [(0 if s["is_drum"] else s["program_num"], s["is_drum"]) for s in meta.values()]
        actual = [(int(i.program), i.is_drum) for i in midi.instruments]
        if expected != actual:
            raise ValueError(f"MIDI source order does not match metadata: {track}")
        offset, duration = row["excerpt_start_frame"] / RATE, row["excerpt_frames"] / RATE
        notes_by_target: dict[str, list[Record]] = {target: [] for target in TARGETS}
        notes_by_target["piano"] = []
        for (name, s), instrument in zip(meta.items(), midi.instruments):
            if name not in row["label_assignments"]:
                continue
            label = s["inst_class"]
            targets = []
            if label == "Guitar":
                targets.append("guitar")
            if label in ("Piano", "Organ") or label.startswith("Synth"):
                targets.append("keys")
            if label.startswith("Synth"):
                targets.append("synth")
            if label == "Piano":
                targets.append("piano")
            notes = clip_notes(
                [{"start": n.start, "end": n.end, "pitch": n.pitch} for n in instrument.notes],
                duration,
                offset,
            )
            for target in targets:
                notes_by_target[target].extend(notes)
        # Simultaneous duplicated pitches from instruments cannot be identified from a family mix.
        for target, notes in notes_by_target.items():
            unique = {(n["pitch"], n["start"], n["end"]): n for n in notes}
            notes_by_target[target] = sorted(unique.values(), key=lambda n: n["start"])
        signatures = midi.key_signature_changes
        key = (
            pretty_midi.key_number_to_key_name(signatures[0].key_number)
            if len(signatures) == 1 and signatures[0].time <= offset
            else None
        )
        records.append(
            {
                "id": track,
                "dataset": "slakh",
                "split": "tune" if partition == "validation" else "test",
                "group": track,
                "duration": duration,
                "offset": offset,
                "codec": row["codec"],
                "annotation": str(midi_path),
                "annotation_sha256": digest(midi_path),
                "metadata": str(metadata),
                "metadata_sha256": digest(metadata),
                "dry": str(previous / "tracks" / partition / track),
                "wet": str(rendered),
                "receipt": str(receipt),
                "receipt_sha256": digest(receipt),
                "sw": str(previous / "runs" / partition / track / "bs-roformer-sw-fixed-installed"),
                "mega": str(previous / "runs" / partition / track / "mvsep-mega-53"),
                "notes": notes_by_target,
                "chords": midi_chords(midi_path, offset, duration),
                "rendered_indices": [
                    index for index, name in enumerate(meta) if name in row["label_assignments"]
                ],
                "key": key,
            }
        )
    return records


def read(path: Path, duration: float) -> Any:
    data, rate = sf.read(path, always_2d=True, dtype="float64")
    if rate != RATE:
        common = np.gcd(rate, RATE)
        data = signal.resample_poly(data, RATE // common, rate // common, axis=0)
    return data[: round(duration * RATE)]


def rms(x: Any) -> float:
    return float(np.sqrt(np.mean(x**2)))


def render_item(root: Path, item: Record, conditions: tuple[str, ...]) -> list[Record]:
    gen = renderer(root)
    destination = root / "rendered" / item["id"]
    duration = item["duration"]
    slakh = item["dataset"] == "slakh"
    additive: tuple[str, ...]
    if slakh:
        receipt = json.loads(Path(item["receipt"]).read_text())
        dry = Path(item["dry"])
        for name, sha in receipt["source_sha256"].items():
            if digest(dry / f"{name}.wav") != sha:
                raise ValueError(f"Changed dry reference: {dry}/{name}")
        sources = {
            name: read(dry / f"{name}.wav", duration)
            for name in ("guitar", "keys", "synth", "piano", "bass", "drums", "other")
        }
        additive = ("guitar", "piano", "bass", "drums", "other")
        mix = sum((sources[n] for n in additive), np.zeros_like(sources["guitar"]))
    else:
        sources = {"guitar": read(Path(item["audio"]), duration)}
        additive = ("guitar",)
        mix = sources["guitar"]
    rows = []
    for condition in conditions:
        folder = destination / condition
        folder.mkdir(parents=True, exist_ok=True)
        mix_path = folder / "mix.wav"
        actual = (
            ("live-opus" if item.get("codec") == "opus" else "live")
            if condition == "live"
            else condition
        )
        if slakh and condition == "live":
            mix_path = Path(item["wet"]) / "mixture.wav"
            if digest(mix_path) != receipt["output_sha256"]["mixture.wav"]:
                raise ValueError(f"Changed live mix: {mix_path}")
        elif not mix_path.exists():
            _, mixture, _ = gen.render(sources, additive, actual)
            sf.write(mix_path, mixture, RATE, subtype="FLOAT")
            if condition in ("aac", "opus", "live"):
                gen.codec_roundtrip(
                    mix_path, "opus" if actual == "live-opus" or condition == "opus" else "aac"
                )
                mix_path = folder / "decoded.wav"
        elif condition in ("aac", "opus", "live"):
            mix_path = folder / "decoded.wav"
        for target in TARGETS if slakh else ("guitar",):
            if not item["notes"][target] or rms(sources[target]) < 1e-5:
                continue
            if not slakh:
                target_path = mix_path
            else:
                # Simulate an imperfect target-stem estimate, not a separator output.
                target_dir = folder / target
                target_dir.mkdir(exist_ok=True)
                target_path = target_dir / "target.wav"
                if not target_path.exists():
                    x = sources[target]
                    if condition in ("bleed", "live"):
                        residual = mix - x
                        if rms(residual) > 0:
                            x = x + residual * (0.125 * rms(x) / rms(residual))
                    _, contaminated, _ = gen.render({"target": x}, ("target",), actual)
                    sf.write(target_path, contaminated, RATE, subtype="FLOAT")
                    if condition in ("aac", "opus", "live"):
                        gen.codec_roundtrip(
                            target_path,
                            "opus" if actual == "live-opus" or condition == "opus" else "aac",
                        )
                if condition in ("aac", "opus", "live"):
                    target_path = target_dir / "decoded.wav"
            rows.append(
                {
                    "id": f"{item['id']}/{condition}/{target}",
                    "song": item["id"],
                    "group": item["group"],
                    "dataset": item["dataset"],
                    "split": item["split"],
                    "condition": condition,
                    "target": target,
                    "audio": str(target_path),
                    "audio_sha256": digest(target_path),
                    "reference": item["notes"][target],
                    "mix": str(mix_path),
                    "mix_sha256": digest(mix_path),
                    "duration": duration,
                }
            )
    return rows


def prepare(root: Path, split: str, conditions: tuple[str, ...]) -> list[Record]:
    frozen = root / "manifest.json"
    if not frozen.exists():
        write(frozen, freeze(root))
    items = json.loads(frozen.read_text())
    result = []
    for item in items:
        if item["split"] == split:
            result.extend(render_item(root, item, conditions))
    return result
