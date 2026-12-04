"""Research-only check of a missing fuzz family, without changing product settings."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from guitar_tone_features import RATE, distance, profile
from guitar_tone_match import WEIGHTS, normalize, prepare_di, read, sha, write
from guitar_tone_match2 import Rig, RigRenderer
from guitar_tone_rigs import CabLibrary
from research.tone_real_targets import (
    DURATION,
    EARLIER_FIT,
    FIT_START,
    check_row,
    load,
    save,
    score,
)

FUZZ = ("7G-F", "7G-G", "7G-H")
CONTROLS = ("7G-E", "7B-G", "7E-G")
OPTIONS = (0, 15, 25, 35)
TEST_START = 18.
TEST_DURATION = 3.5


def render_candidate(renderer: RigRenderer, original: Rig, di: np.ndarray,
                     clip_gain: int) -> np.ndarray:
    if clip_gain:
        # Same hard-clipping family as the existing guitar_fx controlled benchmark.
        clipped = np.asarray(np.clip(di * clip_gain, -.8, .8), np.float32)
        di = normalize(clipped, float(np.sqrt(np.mean(di**2))))
        rig = replace(original, family="nolly:Clean", gain=35., drive=0., comp=0.)
    else:
        rig = original
    return renderer.fixed(di, rig)[1]


def fit(root: Path, config: dict[str, Any], library: CabLibrary,
        rows: list[dict[str, Any]]) -> None:
    selections = []
    for row in rows:
        check_row(row)
        rig = Rig(**load(Path(row["prior_v2"]))["matched"])
        losses: dict[int, list[float]] = {gain: [] for gain in OPTIONS}
        for start in (FIT_START, EARLIER_FIT):
            ref = read(Path(row["source"]), start, DURATION)
            di = prepare_di(read(Path(config["probe"]), start, DURATION))
            target = profile(ref)
            renderer = RigRenderer(library, ref)
            for gain in OPTIONS:
                candidate = render_candidate(renderer, rig, di, gain)
                losses[gain].append(distance(target, profile(candidate), WEIGHTS))
        means = {gain: float(np.mean(values)) for gain, values in losses.items()}
        selected = min(OPTIONS, key=lambda gain: (means[gain], gain))
        selections.append({"id": row["id"], "fit_losses": means, "selected": selected})
    file = root / "fuzz-selection.json"
    if file.exists():
        raise FileExistsError(file)
    save(file, {"frozen_sha256": sha(root / "frozen.json"), "selections": selections})


def test(root: Path, config: dict[str, Any], library: CabLibrary,
         rows: list[dict[str, Any]]) -> None:
    receipt = load(root / "fuzz-selection.json")
    if sha(root / "frozen.json") != receipt["frozen_sha256"]:
        raise ValueError("Frozen inputs changed")
    selected = {r["id"]: r for r in receipt["selections"]}
    results = []
    for row in rows:
        check_row(row)
        ident = row["id"]
        rig = Rig(**load(Path(row["prior_v2"]))["matched"])
        ref = read(Path(row["source"]), TEST_START + row["latency"], TEST_DURATION)
        di = prepare_di(read(Path(config["p1"]), TEST_START - 1., TEST_DURATION + 1.))
        renderer = RigRenderer(library, ref)
        result = {"id": ident, "domain": "fuzz" if ident in FUZZ else "control",
                  "selected": selected[ident]["selected"], "scores": {}}
        dest = root / "fuzz" / ident
        dest.mkdir(parents=True, exist_ok=False)
        write(dest / "reference.wav", normalize(ref, .1))
        for gain in OPTIONS:
            audio = render_candidate(renderer, rig, di, gain)[:, RATE:]
            write(dest / f"option-{gain}.wav", audio)
            result["scores"][str(gain)] = score(ref, audio, aligned=True)
        results.append(result)
    save(root / "fuzz-results.json", results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("fit", "test"))
    args = parser.parse_args()
    config = load(args.root / "frozen.json")
    check_row(config)
    library = CabLibrary.load(Path(config["cabs"]))
    rows = [r for r in config["rows"] if r["kind"] == "qc"
            and r["id"] in (*FUZZ, *CONTROLS)]
    if len(rows) != len(FUZZ) + len(CONTROLS):
        raise ValueError("Missing required fuzz/control scene")
    (fit if args.stage == "fit" else test)(args.root, config, library, rows)


if __name__ == "__main__":
    main()
