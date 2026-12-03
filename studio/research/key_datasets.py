"""Prepare the hash-verified GiantSteps+ evaluation subset from public annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from research.key_accuracy import write

Record = dict[str, Any]
URL = "https://huggingface.co/datasets/m-a-p/GS/resolve/d15716cd1a41fe4cc721dea55db72292c1df3659/audio/"
MAJMIN = re.compile(r"[A-G][#b]? (major|minor)")
REGIONAL = re.compile(r"[A-G][#b]? (major(?: ionian)?|minor(?: aeolian)?)")


def select(root: Path) -> tuple[list[Record], list[Record]]:
    md5_root = next(root.glob("GiantSteps-*/md5"))
    single = []
    modulations = []
    for path in sorted((root / "new_annotations").glob("*.json")):
        annotation = json.loads(path.read_text())
        labels = annotation["key"]
        checksum = md5_root / f"{path.stem}.LOFI.md5"
        if not checksum.is_file():
            continue
        record = {
            "id": path.stem,
            "audio": str(root / "mirror-audio" / f"{path.stem}.LOFI.mp3"),
            "expected_md5": checksum.read_text().strip(),
        }
        if (
            len(labels) == 1
            and MAJMIN.fullmatch(labels[0])
            and (annotation["confidence"] or 0) >= 1
        ):
            single.append({**record, "dataset": "giantsteps", "key": labels[0]})
        elif len(labels) > 1 and all(REGIONAL.fullmatch(k) for k in labels):
            starts, ends = annotation["start_times"], annotation["end_times"]
            if len(starts) == len(ends) == len(labels) and all(
                0 <= a < b <= 120 for a, b in zip(starts, ends)
            ):
                modulations.append(
                    {
                        **record,
                        "dataset": "giantsteps-modulation",
                        "regions": [
                            {"start": a, "end": b, "key": " ".join(k.split()[:2])}
                            for a, b, k in zip(starts, ends, labels)
                        ],
                    }
                )
    single.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    return single[:100], modulations


def fetch(item: Record) -> None:
    path = Path(item["audio"])
    if path.is_file() and hashlib.md5(path.read_bytes()).hexdigest() == item["expected_md5"]:
        return
    with urllib.request.urlopen(URL + path.name, timeout=60) as response:
        data = response.read()
    if hashlib.md5(data).hexdigest() != item["expected_md5"]:
        raise ValueError(f"Original GiantSteps checksum mismatch: {path.name}")
    path.write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Extracted GiantSteps+ annotations and original MD5 directory"
    )
    args = parser.parse_args()
    single, modulation = select(args.root)
    (args.root / "mirror-audio").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(fetch, single + modulation))
    write(args.root / "sample.json", single)
    write(args.root / "modulation-sample.json", modulation)


if __name__ == "__main__":
    main()
