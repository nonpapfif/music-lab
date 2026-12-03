"""Generate listening candidates on existing stems, without contacting any device."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from pedalboard.io import AudioFile

from guitar_fx import analyze

SONGS = {
    "vaundy-zero": 105, "samurai-heart": 113,
    "sakanaction-wasurerarenaino": 86, "thornapple-lion-on-the-shore": 124,
}


def main(root: Path, source: Path) -> None:
    model_path = root/"guitar_fx_model.json"
    model = json.loads(model_path.read_text())
    folder = root/"songs"
    folder.mkdir(exist_ok=True)
    for song, bpm in SONGS.items():
        stem = source/song/"local/bs-roformer-sw-fixed-installed/guitar.flac"
        with AudioFile(str(stem)) as audio:
            duration = audio.frames/audio.samplerate
        rows: list[dict[str, Any]] = []
        # Fixed non-overlapping windows; section names require musical review.
        for start in range(0, int(duration), 10):
            try:
                row = analyze(stem, start, min(10., duration-start), model, bpm)
            except ValueError as exc:
                rows.append({"start_s": start, "status": "not_analyzed", "reason": str(exc)})
            else:
                rows.append(row)
        (folder/f"{song}.json").write_text(json.dumps({
            "source": str(stem), "source_sha256": hashlib.sha256(stem.read_bytes()).hexdigest(),
            "model": str(model_path),
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "status": "pending_user_listening", "windows": rows,
        }, indent=2))
        print(song, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    main(args.root, args.source)
