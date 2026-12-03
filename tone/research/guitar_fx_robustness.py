"""Produce a fixed held-out mix, then score the default local guitar separator output."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard.io import AudioFile

from guitar_fx import SR, features, read_audio
from research.guitar_fx_evaluate import CASES, evaluate, render

# Fixed before training: one render for each of the selected source/case pairs.
SELECTION = [(0, 0), (1, 7), (2, 12), (3, 15), (10, 2), (11, 9), (12, 17), (13, 18)]


def write(path: Path, audio: np.ndarray) -> None:
    with AudioFile(str(path), "w", SR, audio.shape[0]) as out:
        out.write(audio)


def prepare(root: Path, backing: Path) -> None:
    folder = root/"robustness"
    folder.mkdir(exist_ok=True)
    manifest = json.loads((root/"data/guitarset/manifest.json").read_text())
    test = [(i, r) for i, r in enumerate(manifest) if r["split"] == "test"]
    rows: list[dict[str, Any]] = []
    mixes = []
    position = 0
    stems = [backing/f"{name}.wav" for name in ("bass", "drums", "piano")]
    for j, (item_index, case_index) in enumerate(SELECTION):
        i, item = test[item_index]
        dry = np.pad(read_audio(Path(item["path"]), 1, 8), ((0, 0), (0, 2*SR)))
        guitar, label = render(dry, CASES[case_index],
                               np.random.default_rng(8221 + 100*i + case_index))
        bg = sum((read_audio(stem, j % 10, 10).mean(axis=0) for stem in stems),
                 np.zeros(guitar.shape[-1], np.float32))
        backing_rms = float(np.sqrt(np.mean(bg**2)))
        if backing_rms < 1e-5:
            raise ValueError("Silent accompaniment")
        bg = bg / backing_rms * float(np.sqrt(np.mean(guitar**2)))
        guitar = np.repeat(guitar, 2, axis=0) if guitar.shape[0] == 1 else guitar
        mix = guitar + bg
        factor = min(1., .95/float(np.abs(mix).max()))
        path = folder/f"reference-{j}.wav"
        write(path, guitar*factor)
        vector, measurement = features(guitar)
        rows.append({"id": f"{item['id']}-{case_index:02d}", "source": item["id"],
                     "truth": label, "case": CASES[case_index], "path": str(path),
                     "features": vector, "measurements": measurement,
                     "start_sample": position, "length": guitar.shape[-1]})
        mixes.extend([mix*factor, np.zeros((2, 2*SR), np.float32)])
        position += guitar.shape[-1] + 2*SR
    write(folder/"mix.wav", np.concatenate(mixes, axis=1))
    (folder/"manifest.json").write_text(json.dumps(rows, indent=2))
    (folder/"backing.json").write_text(json.dumps({
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in stems}, indent=2))


def score(root: Path, separated: Path) -> None:
    folder = root/"robustness"
    truth = json.loads((folder/"manifest.json").read_text())
    model = json.loads((root/"guitar_fx_model.json").read_text())
    evaluate(truth, model, folder, "before")
    rows = []
    fidelity = []
    for row in truth:
        data = read_audio(separated, row["start_sample"]/SR, row["length"]/SR)
        vector, measurement = features(data)
        ref = read_audio(Path(row["path"]), 0, row["length"]/SR).mean(axis=0)
        est = data.mean(axis=0)
        n = min(len(ref), len(est))
        ref, est = ref[:n], est[:n]
        target = ref * (np.dot(ref, est) / max(float(np.dot(ref, ref)), 1e-12))
        sdr = 10 * np.log10(max(float(np.dot(target, target)), 1e-12)
                            / max(float(np.sum((est-target)**2)), 1e-12))
        fidelity.append({"id": row["id"], "si_sdr_db": float(sdr),
                         "width_before": row["measurements"]["side_energy_fraction"],
                         "width_after": measurement["side_energy_fraction"]})
        rows.append(dict(row, features=vector, measurements=measurement,
                         path=str(separated), separate_clip_start_s=row["start_sample"]/SR))
    evaluate(rows, model, folder, "after")
    (folder/"fidelity.json").write_text(json.dumps(fidelity, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--backing", type=Path)
    parser.add_argument("--separated", type=Path)
    args = parser.parse_args()
    if args.backing:
        prepare(args.root, args.backing)
    elif args.separated:
        score(args.root, args.separated)
    else:
        parser.error("Supply --backing or --separated")


if __name__ == "__main__":
    main()
