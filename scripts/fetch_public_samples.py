from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen


class RangeReader(io.RawIOBase):
    def __init__(self, url: str, size: int) -> None:
        self.url = url
        self.size = size
        self.position = 0
        self.transferred = 0

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.position, 2: self.size}[whence]
        position = base + offset
        if position < 0:
            raise ValueError("Cannot seek before the archive")
        self.position = position
        return position

    def tell(self) -> int:
        return self.position

    def read(self, size: int = -1) -> bytes:
        start = self.position
        end = self.size - 1 if size < 0 else min(start + size, self.size) - 1
        if end < start:
            return b""
        request = Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=60) as response:
            expected = f"bytes {start}-{end}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("Server did not return the requested byte range")
            payload = response.read()
        if len(payload) != end - start + 1:
            raise ValueError("Incomplete byte range")
        self.position += len(payload)
        self.transferred += len(payload)
        return payload


def selections() -> list[tuple[int, str, list[str]]]:
    tracks = [("P1_singlenotes", "allsinglenotes"), ("P1_chords", "Set1_min")]
    result = []
    for archive, track in tracks:
        members = [
            f"{archive}/audio/directinput/directinput_{track}.wav",
            f"{archive}/audio/micamp/micamp_{track}.wav",
            f"{archive}/midi/midi_{track}.mid",
        ]
        result.append((14963133, archive + ".zip", members))
    for archive, folder in (("Clean", "Clean"), ("RAT", "RAT"), ("Digital-Delay", "Digital Delay")):
        members = [f"{folder}/Bridge/{string}-0.wav" for string in range(1, 7)]
        result.append((7044411, archive + ".zip", members))
    return result


def fetch_samples(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"Use a new destination: {output}")
    output.mkdir(parents=True)
    records = {}
    for record in (14963133, 7044411):
        with urlopen(f"https://zenodo.org/api/records/{record}", timeout=30) as response:
            metadata = json.load(response)
        if metadata["metadata"]["license"]["id"] != "cc-by-4.0":
            raise ValueError("Review the dataset license before downloading")
        records[record] = metadata
        (output / f"zenodo-{record}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    files = []
    total_transfer = 0
    for record, archive, members in selections():
        metadata = records[record]
        entry = next(f for f in metadata["files"] if f["key"] == archive)
        reader = RangeReader(entry["links"]["self"], entry["size"])
        with zipfile.ZipFile(reader) as remote:
            for member in members:
                payload = remote.read(member)
                destination = output / str(record) / member
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
                files.append(
                    {
                        "record": record,
                        "archive": archive,
                        "member": member,
                        "path": str(destination.resolve()),
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "zip_member_crc_checked": True,
                        "source_archive_checksum": entry["checksum"],
                        "source_archive_checksum_verified": False,
                    }
                )
        total_transfer += reader.transferred
        print(f"Downloaded {len(members)} members from {archive}", flush=True)
    manifest = {
        "status": "development_fixture_not_a_final_benchmark",
        "license": "CC-BY-4.0",
        "files": files,
        "http_transferred_bytes": total_transfer,
        "extracted_bytes": sum(f["bytes"] for f in files),
        "label_reviewed": False,
        "sources": ["https://zenodo.org/records/14963133", "https://zenodo.org/records/7044411"],
        "split_rule": "All versions of one source performance must stay in one split",
        "limits": "Amp signals are not a full effects suite; EGFxSet excerpts are single notes",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch a small attributed public-data fixture")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = fetch_samples(args.output)
    print(f"Saved {len(manifest['files'])} files and source metadata to {args.output}")
