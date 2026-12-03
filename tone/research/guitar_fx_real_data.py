"""Read predetermined labelled guitar recordings from official EGFxSet ZIP archives."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import struct
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from typing import Any

EGFX_API = "https://zenodo.org/api/records/7044411/files/"
EGFX_ARCHIVES = (
    "BluesDriver", "Chorus", "Clean", "Digital-Delay", "Flanger", "Hall-Reverb",
    "Phaser", "Plate-Reverb", "RAT", "Spring-Reverb", "Sweep-Echo", "TapeEcho",
    "TubeScreamer",
)


def fetch_range(url: str, byte_range: str) -> tuple[bytes, str]:
    request = urllib.request.Request(url, headers={"Range": f"bytes={byte_range}"})
    with urllib.request.urlopen(request, timeout=180) as response:
        if response.status != 206 or not response.headers.get("Content-Range"):
            raise ValueError("Server did not return requested archive range")
        return response.read(), response.headers["Content-Range"]


def directory(data: bytes) -> list[dict[str, Any]]:
    """Parse ordinary ZIP central directory entries (EGFxSet archives are < 4 GB)."""
    rows: list[dict[str, Any]] = []
    p = 0
    while (p := data.find(b"PK\x01\x02", p)) != -1:
        h = struct.unpack_from("<6H3I5H2I", data, p+4)
        n, extra, comment = h[9:12]
        name = data[p+46:p+46+n].decode()
        p += 46+n+extra+comment
        if name.endswith(".wav"):
            rows.append({"name": name, "crc": h[6], "size": h[7],
                         "decoded_size": h[8], "offset": h[-1]})
    return rows


def extract_member(data: bytes, offset: int, member: dict[str, Any]) -> bytes:
    start = member["offset"]-offset
    if data[start:start+4] != b"PK\x03\x04":
        raise ValueError("Invalid local ZIP signature")
    h = struct.unpack_from("<5H3I2H", data, start+4)
    name_start = start+30
    name = data[name_start:name_start+h[-2]].decode()
    if name != member["name"] or h[2] not in (0, 8):
        raise ValueError("Unexpected local ZIP name or compression method")
    start += 30+h[-2]+h[-1]
    compressed = data[start:start+member["size"]]
    decoded = zlib.decompress(compressed, -15) if h[2] == 8 else compressed
    if len(decoded) != member["decoded_size"] or zlib.crc32(decoded) != member["crc"]:
        raise ValueError("Invalid ZIP member CRC or size")
    return decoded


def download_archive(root: Path, archive: str) -> list[dict[str, Any]]:
    folder = root/archive
    folder.mkdir(exist_ok=True, parents=True)
    url = EGFX_API+archive+".zip/content"
    index = folder/"directory.bin"
    if not index.exists():
        data, span = fetch_range(url, "-131072")
        index.write_bytes(data)
        (folder/"directory-range.txt").write_text(span)
    members = directory(index.read_bytes())
    if len(members) != 690:
        raise ValueError(f"Expected 690 members in {archive}, got {len(members)}")
    rng = random.Random(3819)
    rows = []
    pickups = sorted({r["name"].split("/")[1] for r in members})
    if len(pickups) != 5:
        raise ValueError(f"Unexpected pickup list for {archive}")
    for pickup in pickups:
        pool = sorted([r for r in members if r["name"].split("/")[1] == pickup],
                      key=lambda r: r["offset"])
        # Three adjacent archive entries from each pickup, fixed random location;
        # adjacency limits traffic without selecting on audio or predictions.
        i = rng.randrange(len(pool)-2)
        sample = pool[i:i+3]
        start = sample[0]["offset"]
        end = sample[-1]["offset"]+sample[-1]["size"]+1024
        range_path = folder/f"{pickup}-range.bin"
        if not range_path.exists():
            data, span = fetch_range(url, f"{start}-{end}")
            if not span.startswith(f"bytes {start}-{end}/"):
                raise ValueError(f"Unexpected byte span: {span}")
            range_path.write_bytes(data)
        for member in sample:
            data = extract_member(range_path.read_bytes(), start, member)
            path = folder/(pickup+"-"+Path(member["name"]).name)
            path.write_bytes(data)
            rows.append(dict(member, archive=archive, pickup=pickup, path=str(path),
                             sha256=hashlib.sha256(data).hexdigest(), split="test",
                             player="egfx-performer", instrument="egfx-strat"))
    (folder/"manifest.json").write_text(json.dumps(rows, indent=2))
    return rows


def download_egfx(root: Path) -> None:
    rows = []
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {pool.submit(download_archive, root, a): a for a in EGFX_ARCHIVES}
        for future in concurrent.futures.as_completed(jobs):
            try:
                rows.extend(future.result())
                print(jobs[future], "complete", flush=True)
            except (ValueError, OSError) as exc:
                errors.append({"archive": jobs[future], "error": str(exc)})
                print(errors[-1], flush=True)
    (root/"manifest.json").write_text(json.dumps(sorted(rows, key=lambda r: r["name"]), indent=2))
    (root/"errors.json").write_text(json.dumps(errors, indent=2))
    if errors:
        raise SystemExit(f"{len(errors)} failed; see errors.json")


MARSHALL_API = (
    "https://zenodo.org/api/records/10892012/files/Marshall-JVM410H-ChOD1.zip/content"
)


def download_marshall(root: Path) -> None:
    """Hold out the physical Marshall OD1 gain sweep at a fixed EQ setting."""
    root.mkdir(exist_ok=True, parents=True)
    index = root/"directory.bin"
    if not index.exists():
        data, span = fetch_range(MARSHALL_API, "-131072")
        index.write_bytes(data)
        (root/"directory-range.txt").write_text(span)
    members = [m for m in directory(index.read_bytes()) if
               "/SpeakerOut/trainval/B050_M050_T050_G" in m["name"]]
    if len(members) != 8:
        raise ValueError(f"Expected eight Marshall gain settings, got {len(members)}")

    def download(member: dict[str, Any]) -> dict[str, Any]:
        label = Path(member["name"]).parent.name
        value = int(label.split("_G")[1])/100
        path = root/f"{label}.wav"
        start = member["offset"]
        end = start+member["size"]+1024
        parts = []
        for index, a in enumerate(range(start, end+1, 12*1024**2)):
            b = min(end, a+12*1024**2-1)
            chunk = root/f"{label}-{index:02d}.bin"
            if not chunk.exists():
                data, span = fetch_range(MARSHALL_API, f"{a}-{b}")
                if not span.startswith(f"bytes {a}-{b}/") or len(data) != b-a+1:
                    raise ValueError("Incomplete Marshall archive byte range")
                chunk.write_bytes(data)
            parts.append(chunk.read_bytes())
        data = extract_member(b"".join(parts), start, member)
        path.write_bytes(data)
        print(label, "CRC verified", flush=True)
        return dict(member, path=str(path), amp_gain_fraction=value, split="test",
                    sha256=hashlib.sha256(data).hexdigest())

    # Keep any successfully acquired range in place; rerunning resumes missing members.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(download, members))
    (root/"manifest.json").write_text(json.dumps(rows, indent=2))


def idmt_sample(root: Path, archive: Path) -> None:
    """Read a frozen stratified subset of the publisher's monophonic guitar ZIP."""
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = random.Random(78122)
    with zipfile.ZipFile(archive) as zf:
        metadata = {}
        for item in zf.namelist():
            if "/Lists/" not in item or not item.endswith(".xml"):
                continue
            xml = ET.fromstring(zf.read(item))
            fx = xml.find("./listinformation/fxinformation")
            if fx is None:
                continue
            params = {p.findtext("name"): p.findtext("value")
                      for p in fx.findall("./paraminformation/parameter")}
            for node in xml.findall("audiofile"):
                metadata[node.findtext("fileID")] = {
                    "effect_params": params,
                    "instrument_setting": node.findtext("instrumentsetting"),
                    "effect_type": fx.findtext("./fxtype/name"), "annotation": item,
                }
        groups: dict[tuple[str, str], list[str]] = {}
        for item in sorted(zf.namelist()):
            if "/Samples/" in item and item.endswith(".wav"):
                category = Path(item).parent.name
                instrument_setting = Path(item).stem[:2]
                groups.setdefault((category, instrument_setting), []).append(item)
        for (category, setting), names in sorted(groups.items()):
            # Three per effect and guitar/pickup setting; hold all IDMT players and
            # instruments out together, as their player IDs are not separately supplied.
            for name in rng.sample(names, min(3, len(names))):
                data = zf.read(name)
                path = root/Path(name).name
                path.write_bytes(data)
                label = metadata.get(path.stem, {})
                rows.append(dict(name=name, archive=archive.name, path=str(path),
                                 category=category, instrument=setting, player="idmt-performer",
                                 split="test", sha256=hashlib.sha256(data).hexdigest(), **label))
    (root/"manifest.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--idmt-archive", type=Path)
    parser.add_argument("--marshall", action="store_true")
    args = parser.parse_args()
    if args.idmt_archive:
        idmt_sample(args.root, args.idmt_archive)
    elif args.marshall:
        download_marshall(args.root)
    else:
        download_egfx(args.root)
