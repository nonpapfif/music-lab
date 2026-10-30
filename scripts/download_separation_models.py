from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


def download(asset: dict) -> dict:
    path = Path(asset["path"])
    record = dict(asset)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".partial")
            with requests.get(asset["url"], stream=True, timeout=(20, 180)) as response:
                response.raise_for_status()
                expected = int(response.headers.get("content-length", "0"))
                size = 0
                with temporary.open("wb") as handle:
                    for block in response.iter_content(1024 * 1024):
                        handle.write(block)
                        size += len(block)
                if (
                    expected
                    and not response.headers.get("content-encoding")
                    and size != expected
                ):
                    raise RuntimeError("Download length mismatch")
            temporary.replace(path)
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        record.update(
            status="downloaded",
            size_bytes=path.stat().st_size,
            sha256=digest.hexdigest(),
        )
    except (OSError, ValueError, RuntimeError, requests.RequestException) as error:
        record.update(status="failed", error=str(error))
    print(json.dumps({k: v for k, v in record.items() if k != "url"}), flush=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*")
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "config/separation-models.json"
    )
    args = parser.parse_args()
    models = json.loads(args.manifest.read_text())["models"]
    assets = {}
    for model in models:
        if args.models and model["id"] not in args.models:
            continue
        for asset in model["assets"]:
            assets[asset["path"]] = asset
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(download, assets.values()))
    output = ROOT / "runs/mvsep-model-setup/assets.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    previous = json.loads(output.read_text()) if output.exists() else []
    merged = {record["path"]: record for record in previous}
    merged.update({record["path"]: record for record in records})
    output.write_text(json.dumps(list(merged.values()), indent=2) + "\n")
    if any(record["status"] != "downloaded" for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
