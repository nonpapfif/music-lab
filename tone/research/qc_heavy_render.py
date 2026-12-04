"""Render an independent annotated DI corpus for effects-aware note decoding."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard import Delay, Pedalboard, Reverb  # type: ignore[attr-defined]
from pedalboard.io import AudioFile

from guitar_tone_features import RATE
from guitar_tone_match import AU, Renderer, Settings, normalize, prepare_di, write


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


CASES = {
    "clean": Settings(amp="Clean", cab="Clean", gain=30.),
    "crunch": Settings(amp="Crunch", cab="Crunch", gain=50., drive=45.),
    "high": Settings(amp="Rhythm", cab="Rhythm", gain=75., drive=65.),
    "clean-tail": Settings(amp="Clean", cab="Clean", gain=30.),
    "high-tail": Settings(amp="Rhythm", cab="Rhythm", gain=75., drive=65.),
}


def render(manifest: Path, root: Path) -> None:
    rows = [r for r in json.loads(manifest.read_text()) if r["cohort"] == "techs-music"]
    if sorted(r["piece"] for r in rows) != [f"{i:02d}" for i in range(1, 13)]:
        raise ValueError("Expected all 12 official Guitar-TECHS P3 pieces")
    for row in rows:
        for name in ("source", "label"):
            if digest(Path(row[name])) != row[name + "_sha256"]:
                raise ValueError(f"Input identity changed: {row['id']}")
        row["split"] = "tune" if int(row["piece"]) % 2 else "validation"
    root.mkdir(parents=True, exist_ok=True)
    frozen = root / "development.json"
    with frozen.open("x") as f:
        json.dump(rows, f, indent=2)
    renderer = Renderer()
    binary = AU / "Contents/MacOS/Archetype Nolly X"
    binary_hash = digest(binary)
    receipts: list[dict[str, Any]] = []
    for row in rows:
        with AudioFile(row["source"]).resampled_to(RATE) as f:
            original = f.read(f.frames)
        # Keep the DI at its original recorded gain for the baseline guard.
        receipts.append(dict(row, performance=row["id"], condition="DI"))
        for index, (name, settings) in enumerate(CASES.items()):
            di = prepare_di(original, tail=2., level=.08)
            audio = renderer.render(di, settings)
            tail = None
            if name.endswith("-tail"):
                # Alternate delay timings across pieces, never from user's captures.
                delay = .19 + .05 * (int(row["piece"]) % 5)
                tail = {"delay_seconds": delay, "feedback": .40, "mix": .35,
                        "room_size": .72, "damping": .55, "wet_level": .28, "dry_level": .72}
                board = Pedalboard([
                    Delay(delay_seconds=delay, feedback=.40, mix=.35),
                    Reverb(room_size=.72, damping=.55, wet_level=.28, dry_level=.72),
                ])
                audio = normalize(np.asarray(board(audio, RATE)), .1)
            path = root / f"{row['id']}-{name}.wav"
            if path.exists():
                raise FileExistsError(path)
            write(path, audio)
            receipts.append(dict(
                row, id=path.stem, performance=row["id"], condition=name,
                source=str(path.resolve()), source_sha256=digest(path),
                original_sha256=row["source_sha256"], au_sha256=binary_hash,
                au_path=str(binary), au_readback=dict(renderer.readback), pedalboard_fx=tail,
                input_rms=float(np.sqrt(np.mean(di**2))),
                output_rms=float(np.sqrt(np.mean(audio**2))),
            ))
            print(row["id"], index, name, flush=True)
    with (root / "renders.json").open("x") as f:
        json.dump(receipts, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    render(args.manifest, args.root)


if __name__ == "__main__":
    main()
