"""Secondary note F1 for separated guitar stems against Slakh guitar MIDI (round 3)."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from acoustic.features import RATE
from acoustic.media import decode
from acoustic.note_model import MODEL, BasicPitch
from research.fetch_slakh_live import REV, fetch, request
from research.score_profile_bundle import delivery_gain
from research.separation_benchmark import dump
from research.transcription_gt.metrics import score
from stem_separation.runtime import file_sha256

SOURCE_RATE = 44100
GUITAR = "Guitar"
SETTINGS = {
    "onset_tolerance": 0.05,
    "pitch_tolerance_cents": 50.0,
    "offset_ratio": 0.2,
    "offset_min_tolerance": 0.05,
    "reference": "Slakh MIDI notes of label_assignments == Guitar with onset in the excerpt",
    "estimate": "BasicPitch.predict(family='guitar', guitar_from_mix=True)",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def guitar_stems(record: dict[str, Any]) -> list[str]:
    return sorted(k for k, v in record["label_assignments"].items() if v == GUITAR)


def track_dir(midi_root: Path, record: dict[str, Any]) -> Path:
    return midi_root / record["split"] / record["track"]


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def stem_instruments(midi: Any, metadata: dict[str, Any]) -> dict[str, int]:
    """Map stem names to all_src.mid instrument indices, checked against metadata programs."""
    stems = sorted(metadata["stems"])
    if len(midi.instruments) != len(stems):
        raise ValueError("all_src.mid instrument count differs from metadata stems")
    for index, stem in enumerate(stems):
        info = metadata["stems"][stem]
        instrument = midi.instruments[index]
        if stem != f"S{index:02d}" or instrument.is_drum != info["is_drum"]:
            raise ValueError(f"all_src.mid order differs at {stem}")
        if not info["is_drum"] and instrument.program != info["program_num"]:
            raise ValueError(f"all_src.mid program differs at {stem}")
    return {stem: index for index, stem in enumerate(stems)}


def fetch_midi(record: dict[str, Any], source: Path, midi_root: Path) -> dict[str, Any]:
    """Download the pinned all_src.mid of one track and record the guitar stem mapping."""
    if record["source_revision"] != REV:
        raise ValueError(f"Unexpected source revision: {record['track']}")
    directory = track_dir(midi_root, record)
    receipt_path = directory / "receipt.json"
    if receipt_path.exists():
        return dict(read_json(receipt_path))
    yaml = importlib.import_module("yaml")
    pretty_midi = importlib.import_module("pretty_midi")
    meta_path = source / "metadata.yaml"
    if file_sha256(meta_path) != record["metadata_sha256"]:
        raise ValueError(f"Metadata changed: {meta_path}")
    metadata = yaml.safe_load(meta_path.read_text())
    directory.mkdir(parents=True, exist_ok=True)
    entry = next(e for e in request(record["source"]) if e["path"].endswith("/all_src.mid"))
    path, digest = fetch(entry, directory)
    # Non-LFS entries carry the git blob id.
    if not entry.get("lfs") and git_blob_sha1(path) != entry["oid"]:
        raise ValueError(f"Git blob checksum mismatch: {path}")
    mapping = stem_instruments(pretty_midi.PrettyMIDI(str(path)), metadata)
    receipt = {
        "repository": "J1mmymm/MIMuT_Data_v2",
        "revision": REV,
        "split": record["split"],
        "track": record["track"],
        "file": {"path": entry["path"], "size": entry["size"], "sha256": digest},
        "metadata_sha256": record["metadata_sha256"],
        "guitar_instruments": {stem: mapping[stem] for stem in guitar_stems(record)},
    }
    dump(receipt_path, receipt)
    return receipt


def reference_notes(record: dict[str, Any], midi_root: Path) -> list[dict[str, Any]]:
    """Guitar MIDI notes whose onset lies in the excerpt, in excerpt time."""
    pretty_midi = importlib.import_module("pretty_midi")
    directory = track_dir(midi_root, record)
    receipt = read_json(directory / "receipt.json")
    path = directory / "all_src.mid"
    if file_sha256(path) != receipt["file"]["sha256"]:
        raise ValueError(f"MIDI file changed: {path}")
    if sorted(receipt["guitar_instruments"]) != guitar_stems(record):
        raise ValueError(f"Guitar stems differ from the receipt: {record['track']}")
    instruments = pretty_midi.PrettyMIDI(str(path)).instruments
    start = record["excerpt_start_frame"] / SOURCE_RATE
    stop = start + record["excerpt_frames"] / SOURCE_RATE
    notes = [
        {
            "pitch": int(n.pitch),
            "start": float(n.start) - start,
            "end": min(float(n.end), stop) - start,
        }
        for index in receipt["guitar_instruments"].values()
        for n in instruments[index].notes
        if start <= n.start < stop
    ]
    return sorted(notes, key=lambda n: (n["start"], n["pitch"]))


def estimate_notes(
    model: BasicPitch, wav: Path, *, gain: bool
) -> tuple[list[dict[str, Any]], float]:
    """Run the product separated-guitar route; optionally apply the delivery gain first."""
    x = decode(wav)
    factor = delivery_gain(sf.read(wav, dtype="float64", always_2d=True)[0]) if gain else 1.0
    duration = len(x) / RATE
    notes = [
        {**asdict(n), "end": min(n.end, duration)}
        for n in model.predict(x * factor, family="guitar", guitar_from_mix=True)
        if 0 <= n.start < min(n.end, duration)
    ]
    return notes, factor


def score_wav(
    model: BasicPitch, reference: list[dict[str, Any]], wav: Path, *, gain: bool
) -> dict[str, Any]:
    estimate, factor = estimate_notes(model, wav, gain=gain)
    return {
        "wav": str(wav),
        "wav_sha256": file_sha256(wav),
        "delivery_gain": factor,
        "eligible": bool(reference),
        **score(reference, estimate),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean onset and onset+offset F1 over eligible tracks, by method and cohort."""
    summary: dict[str, Any] = {}
    for method in sorted({r["method"] for r in rows}):
        subset = [r for r in rows if r["method"] == method]
        groups = {"all": subset}
        for cohort in sorted({r["cohort"] for r in subset}):
            groups[cohort] = [r for r in subset if r["cohort"] == cohort]
        summary[method] = {}
        for group, items in groups.items():
            eligible = [r for r in items if r["eligible"]]
            summary[method][group] = {
                "tracks": len(items),
                "eligible": len(eligible),
                "onset_f1": float(np.mean([r["onset"]["f1"] for r in eligible]))
                if eligible
                else None,
                "offset_f1": float(np.mean([r["offset"]["f1"] for r in eligible]))
                if eligible
                else None,
            }
    return summary


def write_result(path: Path, rows: list[dict[str, Any]]) -> None:
    dump(
        path,
        {
            "settings": SETTINGS,
            "model_sha256": file_sha256(MODEL),
            "rows": rows,
            "summary": summarize(rows),
        },
    )


def manifest_records(root: Path, split: str) -> list[tuple[str, dict[str, Any]]]:
    tracks = read_json(root / "frozen-dataset.json")["tracks"]
    return [
        (root.name, read_json(root / "tracks" / t["split"] / t["track"] / "record.json"))
        for t in tracks
        if t["split"] == split
    ]


def parse_pair(value: str) -> tuple[str, str]:
    name, _, target = value.partition("=")
    if not name or not target:
        raise argparse.ArgumentTypeError("Use NAME=VALUE")
    return name, target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetcher = commands.add_parser("fetch", help="download guitar MIDI for frozen manifests")
    fetcher.add_argument("--manifest-root", action="append", required=True, type=Path)
    fetcher.add_argument("--midi-root", required=True, type=Path)
    single = commands.add_parser("score", help="score stems of one track")
    single.add_argument("--record", required=True, type=Path)
    single.add_argument("--midi-root", required=True, type=Path)
    single.add_argument("--wav", action="append", required=True, type=parse_pair, help="NAME=PATH")
    single.add_argument("--delivery-gain", action="store_true")
    single.add_argument("--output", required=True, type=Path)
    batch = commands.add_parser("batch", help="score methods on every track of a split")
    batch.add_argument("--manifest-root", action="append", required=True, type=Path)
    batch.add_argument("--split", required=True, choices=("validation", "test"))
    batch.add_argument("--midi-root", required=True, type=Path)
    batch.add_argument(
        "--method",
        action="append",
        required=True,
        type=parse_pair,
        help="NAME=TEMPLATE; TEMPLATE is relative to the manifest root and may use "
        "{split} and {track}",
    )
    batch.add_argument("--delivery-gain", action="append", default=[], metavar="NAME")
    batch.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "fetch":
        receipts = []
        for root in args.manifest_root:
            for split in ("validation", "test"):
                for cohort, record in manifest_records(root, split):
                    source = root / "source" / split / record["track"]
                    receipts.append(
                        {"cohort": cohort, **fetch_midi(record, source, args.midi_root)}
                    )
                    print("fetched", cohort, split, record["track"], flush=True)
        dump(args.midi_root / "receipts.json", receipts)
        return
    model = BasicPitch()
    rows = []
    if args.command == "score":
        record = read_json(args.record)
        reference = reference_notes(record, args.midi_root)
        for name, path in args.wav:
            row = score_wav(model, reference, Path(path), gain=args.delivery_gain)
            rows.append(
                {
                    "cohort": args.record.parents[3].name,
                    "split": record["split"],
                    "track": record["track"],
                    "method": name,
                    **row,
                }
            )
        write_result(args.output, rows)
        return
    methods = dict(args.method)
    unknown = set(args.delivery_gain) - set(methods)
    if unknown:
        raise SystemExit(f"Unknown --delivery-gain method: {sorted(unknown)}")
    for root in args.manifest_root:
        for cohort, record in manifest_records(root, args.split):
            reference = reference_notes(record, args.midi_root)
            for name, template in methods.items():
                wav = root / template.format(split=record["split"], track=record["track"])
                row = score_wav(model, reference, wav, gain=name in args.delivery_gain)
                rows.append(
                    {
                        "cohort": cohort,
                        "split": record["split"],
                        "track": record["track"],
                        "method": name,
                        **row,
                    }
                )
                print(cohort, record["track"], name, row["onset"]["f1"], flush=True)
    write_result(args.output, rows)


if __name__ == "__main__":
    main()
