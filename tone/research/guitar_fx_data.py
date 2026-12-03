"""Fetch pinned GuitarSet pickup recordings from the public dataset-server mirror."""

import concurrent.futures
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REV = "4aca25487bef5cb0d2c4ec146218f9145402a776"
URL = "https://datasets-server.huggingface.co/rows?dataset=jhartquist%2Fguitarset&config=default&split=train&length=1&offset="
# Every player supplies both solo and accompaniment; never split a player's recordings.
OFFSETS = [60 * p + i for p in range(6) for i in (0, 1, 12, 13, 24, 25, 36, 37, 48, 49)]


def fetch(root: Path, offset: int) -> dict[str, object]:
    with urllib.request.urlopen(URL + str(offset), timeout=60) as response:
        row = json.load(response)["rows"][0]["row"]
    src = row["audio_mono_pickup_mix"][0]["src"]
    if REV not in src:
        raise ValueError("Mirror revision changed")
    path = root / (row["track_id"] + ".wav")
    if not path.exists():
        with urllib.request.urlopen(src, timeout=90) as response:
            data = response.read()
        if not data.startswith(b"RIFF"):
            raise ValueError("Expected WAVE data")
        path.write_bytes(data)
    player = row["player"]
    return {
        "id": row["track_id"],
        "row": offset,
        "path": str(path),
        "player": player,
        "split": "train" if player < 3 else "tune" if player == 3 else "test",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tempo_bpm": row["tempo_bpm"],
    }


def main(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        jobs = {pool.submit(fetch, root, i): i for i in OFFSETS}
        for future in concurrent.futures.as_completed(jobs):
            try:
                rows.append(future.result())
                print(rows[-1]["id"], flush=True)
            except (ValueError, OSError) as exc:
                errors.append({"offset": jobs[future], "error": str(exc)})
    (root / "manifest.json").write_text(
        json.dumps(sorted(rows, key=lambda r: str(r["id"])), indent=2)
    )
    (root / "errors.json").write_text(json.dumps(errors, indent=2))
    print(len(rows), "downloaded;", len(errors), "errors")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
