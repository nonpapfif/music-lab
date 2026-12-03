"""Frozen instrument-grouped real-guitar evaluation manifests."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import struct
import zipfile
import zlib
from pathlib import Path
from typing import Any

from research.guitar_fx_real_data import (
    EGFX_API,
    EGFX_ARCHIVES,
    directory,
    extract_member,
    fetch_range,
)


def dry_key(name: str, dataset: str) -> str:
    if dataset == "idmt":
        return "-".join(Path(name).stem.split("-")[:2])
    if dataset == "egfx":
        return "/".join(name.split("/")[-2:])
    raise ValueError(f"Unknown dataset: {dataset}")


def instrument(name: str, dataset: str) -> str:
    if dataset == "egfx":
        return "egfx-strat"
    setting = Path(name).stem[:2]
    groups = {"G6": "idmt-schecter", "G7": "idmt-schecter",
              "G8": "idmt-chester", "G9": "idmt-chester",
              "B1": "idmt-yamaha-bass", "B2": "idmt-yamaha-bass",
              "B3": "idmt-warwick-bass", "B4": "idmt-warwick-bass"}
    if setting not in groups:
        raise ValueError(f"Unknown instrument setting: {setting}")
    return groups[setting]


def freeze(root: Path, prior: Path, exclude: Path | None = None) -> dict[str, Any]:
    """Freeze note groups and test filenames before audio extraction or fitting."""
    path = root/"split.json"
    if path.exists():
        frozen: dict[str, Any] = json.loads(path.read_text())
        if exclude is not None and frozen.get("excluded_split_sha256") != hashlib.sha256(
                exclude.read_bytes()).hexdigest():
            raise ValueError("Frozen confirmation split has different exclusion receipt")
        return frozen
    earlier = json.loads(exclude.read_text()) if exclude is not None else None
    rng = random.Random(37401 if earlier is None else 37402)
    idmt = prior/"data/idmt/Gitarre monophon.zip"
    old = json.loads((prior/"data/idmt/sample/manifest.json").read_text())
    previously_scored = {dry_key(r["name"], "idmt") for r in old}
    with zipfile.ZipFile(idmt) as zf:
        dry = sorted({dry_key(n, "idmt") for n in zf.namelist()
                      if "/Samples/NoFX/" in n and n.endswith(".wav")})
    if earlier:
        previously_scored.update(earlier["guitar_dry_keys"])
    guitar_keys: list[str] = []
    for setting in ("G6", "G7", "G8", "G9"):
        for style in ("1", "2", "3"):
            if earlier and setting in {"G6", "G7"}:
                guitar_keys.extend(v for v in earlier["guitar_dry_keys"]
                                   if v.startswith(setting+style))
                continue
            candidates = [v for v in dry if v.startswith(setting+style)
                          and (setting in {"G6", "G7"} or v not in previously_scored)]
            guitar_keys.extend(rng.sample(candidates, min(20, len(candidates))))
    old_egfx = json.loads((prior/"data/egfx/official/manifest.json").read_text())
    old_keys = {dry_key(r["name"], "egfx") for r in old_egfx}
    if earlier:
        old_keys.update(dry_key(m["name"], "egfx")
                        for g in earlier["egfx_fresh_groups"] for m in g["members"])
    new = []
    for archive in EGFX_ARCHIVES:
        idx = prior/"data/egfx/official"/archive/"directory.bin"
        members = directory(idx.read_bytes())
        pickups = sorted({m["name"].split("/")[1] for m in members})
        for pickup in pickups:
            pool = sorted([m for m in members if m["name"].split("/")[1] == pickup],
                          key=lambda m: m["offset"])
            windows = [pool[i:i+3] for i in range(len(pool)-2)
                       if all(dry_key(m["name"], "egfx") not in old_keys for m in pool[i:i+3])
                       and pool[i+2]["offset"]-pool[i]["offset"] < 4*1024**2]
            if not windows:
                raise ValueError(f"No new eligible EGFxSet notes: {archive}/{pickup}")
            new.append({"archive": archive, "pickup": pickup, "members": rng.choice(windows)})
    manifest = {
        "seed": 37401 if earlier is None else 37402,
        "guitar_dry_keys": sorted(guitar_keys),
        "egfx_fresh_groups": new,
        "egfx_previous_training_names": sorted(r["name"] for r in old_egfx),
        "instrument_splits": {
            "mixed": {"idmt-schecter": "train", "egfx-strat": "train",
                      "idmt-yamaha-bass": "tune", "idmt-warwick-bass": "tune",
                      "idmt-chester": "test"},
            "cross_hardware": {"idmt-schecter": "train", "idmt-yamaha-bass": "tune",
                               "idmt-warwick-bass": "tune", "egfx-strat": "test"},
        },
        "selection": "One deterministic variant per dry note and effect category.",
        "limits": "Instrument-disjoint, not verified player-disjoint; EGFxSet has one guitar.",
    }
    if exclude is not None:
        manifest["excluded_split_sha256"] = hashlib.sha256(exclude.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest, indent=2))
    return manifest


def row(name: str, data: bytes, root: Path, dataset: str, category: str,
        **extra: Any) -> dict[str, Any]:
    path = root/(name.replace("/", "__"))
    path.write_bytes(data)
    return dict(name=name, path=str(path), category=category, dataset=dataset,
                instrument=instrument(name, dataset), dry_key=dry_key(name, dataset),
                sha256=hashlib.sha256(data).hexdigest(), **extra)


def sample_idmt(root: Path, archives: list[Path], keys: set[str]) -> list[dict[str, Any]]:
    rows = []
    for archive in archives:
        with zipfile.ZipFile(archive) as zf:
            groups: dict[tuple[str, str], list[str]] = {}
            for name in sorted(zf.namelist()):
                if "/Samples/" in name and name.endswith(".wav") and dry_key(name, "idmt") in keys:
                    group_key = (Path(name).parent.name, dry_key(name, "idmt"))
                    groups.setdefault(group_key, []).append(name)
            for (category, key), names in sorted(groups.items()):
                # Hash the predetermined key; selection never uses signal content or estimate.
                choice = int(hashlib.sha256(f"37401:{category}:{key}".encode()).hexdigest(), 16)
                name = names[choice % len(names)]
                rows.append(row(name, zf.read(name), root, "idmt", category))
    return rows


def sample_bass_prefix(root: Path, archive: Path) -> list[dict[str, Any]]:
    """Use complete CRC-verified members of the already downloaded bass ZIP prefix."""
    with archive.open("rb") as f:
        f.seek(129)
        if f.read(4) != b"PK\x03\x04":
            raise ValueError("Unexpected IDMT outer member")
        h = struct.unpack("<5H3I2H", f.read(26))
        if not f.read(h[-2]).decode().endswith("Bass monophon.zip"):
            raise ValueError("Expected Bass monophon.zip")
        f.seek(h[-1], 1)
        payload = zlib.decompressobj(-15).decompress(f.read())
    entries: dict[tuple[str, str], list[tuple[str, int, int, int, int]]] = {}
    offset = 0
    while payload[offset:offset+4] == b"PK\x03\x04":
        h = struct.unpack_from("<5H3I2H", payload, offset+4)
        begin = offset+30+h[-2]+h[-1]
        end = begin+h[6]
        if end > len(payload):
            break
        name = payload[offset+30:offset+30+h[-2]].decode()
        offset = end
        if not name.endswith(".wav") or Path(name).stem[:2] not in {"B1", "B2", "B3", "B4"}:
            continue
        group_key = (Path(name).parent.name, dry_key(name, "idmt"))
        entries.setdefault(group_key, []).append((name, begin, end, h[5], h[7]))
    rng = random.Random(9317)
    dry = sorted({k for c, k in entries if c == "NoFX"})
    selected = set()
    for setting in ("B1", "B2", "B3", "B4"):
        options = [k for k in dry if k.startswith(setting)]
        selected.update(rng.sample(options, min(30, len(options))))
    result = []
    for (category, key), variants in sorted(entries.items()):
        if key not in selected:
            continue
        name, start, end, crc, decoded_size = sorted(variants)[0]
        data = zlib.decompress(payload[start:end], -15)
        if zlib.crc32(data) != crc or len(data) != decoded_size:
            raise ValueError(f"Invalid complete bass archive entry: {name}")
        result.append(row(name, data, root, "idmt", category))
    return result


def fetch_egfx(root: Path, groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def fetch(group: dict[str, Any]) -> list[dict[str, Any]]:
        archive, pickup, members = group["archive"], group["pickup"], group["members"]
        start = members[0]["offset"]
        end = members[-1]["offset"]+members[-1]["size"]+1024
        url = EGFX_API+archive+".zip/content"
        cache = root/f"{archive}-{pickup}-range.bin"
        if not cache.exists():
            data, span = fetch_range(url, f"{start}-{end}")
            if not span.startswith(f"bytes {start}-{end}/") or len(data) != end-start+1:
                raise ValueError("Incorrect EGFx range")
            cache.write_bytes(data)
        decoded = [row(m["name"], extract_member(cache.read_bytes(), start, m), root,
                       "egfx", archive, archive=archive, pickup=pickup) for m in members]
        print(archive, pickup, flush=True)
        return decoded

    result = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for rows in pool.map(fetch, groups):
            result.extend(rows)
    return result


def main(root: Path, prior: Path, stage: str, exclude: Path | None = None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    split = freeze(root, prior, exclude)
    data = root/"data"
    data.mkdir(exist_ok=True)
    if stage == "egfx":
        folder = data/"egfx-fresh"
        folder.mkdir(exist_ok=True)
        rows = fetch_egfx(folder, split["egfx_fresh_groups"])
        (folder/"manifest.json").write_text(json.dumps(rows, indent=2))
    elif stage in {"idmt-first", "idmt-second"}:
        folder = data/stage
        folder.mkdir(exist_ok=True)
        archives = ([prior/"data/idmt/Gitarre monophon.zip"] if stage == "idmt-first" else
                    [data/"idmt2/Gitarre monophon2.zip"])
        rows = sample_idmt(folder, archives, set(split["guitar_dry_keys"]))
        (folder/"manifest.json").write_text(json.dumps(rows, indent=2))
    elif stage == "bass":
        folder = data/"bass"
        folder.mkdir(exist_ok=True)
        rows = sample_bass_prefix(folder, prior/"data/idmt/IDMT-SMT-AUDIO-EFFECTS.zip")
        (folder/"manifest.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("stage", choices=("freeze", "egfx", "idmt-first", "idmt-second", "bass"))
    parser.add_argument("--exclude-split", type=Path)
    args = parser.parse_args()
    main(args.root, args.prior, args.stage, args.exclude_split)
