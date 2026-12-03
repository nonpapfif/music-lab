"""Round-three development cohort inventory and verified feature cache."""

import argparse
import csv
import hashlib
import json
import re
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from acoustic.file_identity import file_sha256
from acoustic.guitar_contour import contour
from acoustic.guitar_events import events
from acoustic.note_model import NoteSpan
from acoustic.transcription_media import decode

Record = dict[str, Any]


def oslo_duplicates(manifest: Path) -> set[str]:
    with manifest.open() as f:
        return {
            f"{r['participant']}__{r['take']}"
            for r in csv.DictReader(f)
            if r["duplicate_of"] or "duplicate" in r["flags"].split(";")
        }


def egipt_label(path: Path) -> Record:
    # Filename examples: HB-couple_bend-up-wholetone_07-56_6s_DI.wav.
    # Capture names are not technique labels.
    match = re.fullmatch(
        r"HB-(?:couple|bridge|neck)_(.+?)_([0-9]+)-([0-9]+)_([1-6])s_[^_]+", path.stem
    )
    if match is None:
        raise ValueError(f"Unrecognized EG-IPT filename: {path.name}")
    subtype = match[1]
    classes = {"hammer-on": "hammer_on", "pull-off": "pull_off"}
    kind = classes.get(subtype, subtype.split("-")[0])
    return {"category": kind, "subtype": subtype, "string": int(match[4])}


def verified_oslo_members(data: Path, manifest: Path) -> list[Record]:
    duplicates = oslo_duplicates(manifest)
    records = []
    with zipfile.ZipFile(data / "oslo-r3.zip") as archive:
        members = {
            Path(i.filename).name: i
            for i in archive.infolist()
            if i.filename.startswith("part1/audio_clean_v1/") or i.filename.endswith(".npz")
        }
        for audio in sorted((data / "oslo").glob("*.flac")):
            if audio.stem in duplicates:
                continue
            label = audio.with_suffix(".npz")
            if not label.is_file():
                continue
            for path in (audio, label):
                crc = zlib.crc32(path.read_bytes())
                if crc != members[path.name].CRC:
                    raise ValueError(f"Oslo CRC mismatch: {path}")
            records.append(
                {
                    "id": audio.stem,
                    "audio": str(audio),
                    "label": str(label),
                    "audio_sha256": file_sha256(audio),
                    "label_sha256": file_sha256(label),
                    "player": audio.stem.split("__")[0],
                }
            )
    return records


def development(root: Path, duplicate_manifest: Path, split: str) -> list[Record]:
    prior = root / "guitar-technique-2"
    names = (
        (
            "tune-idmt",
            "test-idmt-fs",
            "test-idmt-lp",
            "tune-p1-di",
            "tune-p1-amp",
            "tune-oslo",
            "test-synthetic",
        )
        if split == "train"
        else ("test-p2-di", "test-p2-amp", "test-oslo", "test-idmt-negative")
    )
    duplicates = oslo_duplicates(duplicate_manifest)
    items = []
    for name in names:
        for path in sorted((prior / name).glob("*.json")):
            row = json.loads(path.read_text())
            if row["id"] in duplicates:
                continue
            row.pop("motion", None)
            row["cohort"] = name
            items.append(row)
    independent = root / "tab-strings/independent"
    player = "P1" if split == "train" else "P2"
    for row in json.loads((independent / "manifest.json").read_text()):
        if not row["id"].startswith(f"techs-{player}_") or not (
            "scales" in row["id"] or "chords" in row["id"]
        ):
            continue
        saved = json.loads((independent / "grid4/sources" / row["id"] / "source.json").read_text())
        items.append(
            {
                "id": row["id"],
                "cohort": f"{player}-exercises",
                "audio": row["source"],
                "audio_sha256": row["source_sha256"],
                "label": row["label"],
                "label_sha256": row["label_sha256"],
                "seconds": saved["duration_seconds"],
                "raw_notes": saved["tracks"][0]["model_notes"],
                "reference": [{**n, "kinds": []} for n in row["reference"]],
            }
        )
    return items


def extract(job: tuple[Record, Path, str]) -> str:
    item, output, implementation = job
    name = output / item["cohort"] / (item["id"] + ".json")
    if name.is_file():
        result = json.loads(name.read_text())
        if (
            result["implementation"] == implementation
            and result["audio_sha256"] == item["audio_sha256"]
        ):
            return str(name)
        raise ValueError(f"Stale cache: {name}")
    audio = Path(item["audio"])
    if file_sha256(audio) != item["audio_sha256"]:
        raise ValueError(f"Audio checksum mismatch: {audio}")
    if item.get("label_sha256") and file_sha256(Path(item["label"])) != item["label_sha256"]:
        raise ValueError(f"Label checksum mismatch: {item['label']}")
    notes = [NoteSpan(**r) for r in item["raw_notes"]]
    x = decode(audio)
    result = {
        **item,
        "implementation": implementation,
        "events": [asdict(e) for e in events(contour(x), notes)],
    }
    name.parent.mkdir(parents=True, exist_ok=True)
    temp = name.with_suffix(".tmp")
    temp.write_text(json.dumps(result, allow_nan=False))
    temp.rename(name)
    return str(name)


def implementation_hash() -> str:
    root = Path(__file__).parents[1] / "acoustic"
    return hashlib.sha256(
        b"".join((root / n).read_bytes() for n in ("guitar_contour.py", "guitar_events.py"))
    ).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("split", choices=("train", "validation"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    items = development(args.root, args.manifest, args.split)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "inventory.json").write_text(
        json.dumps(
            [
                {k: v for k, v in r.items() if k not in ("raw_notes", "reference", "beats")}
                for r in items
            ],
            indent=2,
        )
    )
    digest = implementation_hash()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, path in enumerate(pool.map(extract, [(r, args.output, digest) for r in items]), 1):
            if i % 10 == 0 or i == len(items):
                print(i, len(items), path, flush=True)


if __name__ == "__main__":
    main()
