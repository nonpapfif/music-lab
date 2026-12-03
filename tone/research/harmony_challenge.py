"""Balanced, new-singer harmony-only calibration and independent challenge renders."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pedalboard as pb

from research.render_vocal_fx import au_settings, hash_file, make_source, save_example
from research.repair_vocal_fx_eq import pcm
from scripts.measure_fx import RATE
from vocal_fx import HARMONY_CLASSES

TUNE_IDS = (4, 6, 7, 12, 24, 33)
TEST_SINGERS = ("f9", "m9", "m10", "m11")


def render(args: tuple[Path, Path, str, str, int]) -> None:
    source_path, root, engine, split, key = args
    folder = root / "renders" / engine / source_path.stem
    folder.mkdir(parents=True, exist_ok=False)
    source = make_source(source_path)
    group = (f"vocadito:{source_path.stem}" if split == "tune" else
             source_path.stem.split("_")[0])
    metadata = {"source": str(source_path), "source_sha256": hash_file(source_path),
                "engine": engine, "group": group, "split": split}
    if engine == "pb":
        for index, (mode, interval) in enumerate(HARMONY_CLASSES):
            if mode:
                continue
            audio = np.stack([source, source])
            audio[0] += .6 * pb.PitchShift(semitones=interval)(source, RATE)
            _, truth = au_settings(("harmony",), np.random.default_rng(1))
            truth.update(harmony_scale=0., harmony_interval=float(interval),
                         harmony_above=float(interval > 0))
            save_example(folder, f"{index:02d}", audio, {**metadata, "truth": truth})
        return
    source.tofile(folder / "source.f32")
    jobs, records = [], []
    for index, (mode, interval) in enumerate(HARMONY_CLASSES):
        settings, truth = au_settings(("harmony",), np.random.default_rng(1))
        settings.update({
            "Scale": mode, "Key Root Note": key, "Voice 1 L Semitones": (
                (interval + 12) / 24 if not mode else .5),
            "Voice 1 L Interval": (interval + 7) / 14 if mode else .5,
        })
        truth.update(harmony_scale=float(mode), harmony_interval=float(interval),
                     harmony_above=float(interval > 0), harmony_key=float(key))
        identifier = f"{index:02d}"
        jobs.append({"id": f"job-{identifier}", "settings": settings, "midi": False})
        records.append((identifier, truth, settings))
    manifest = folder / "jobs.json"
    manifest.write_text(json.dumps(jobs, indent=2))
    with (folder / "host.log").open("w") as log:
        subprocess.run([str(root / "host"), str(folder / "source.f32"), str(manifest),
                        str(folder)], check=True, timeout=1200,
                       stdout=log, stderr=subprocess.STDOUT)
    for identifier, truth, settings in records:
        actual = json.loads((folder / f"job-{identifier}.json").read_text())
        mismatch = {k: [v, actual[k]] for k,v in settings.items() if abs(actual[k]-v) > .0001}
        if mismatch:
            raise ValueError(f"AU readback mismatch {folder}/{identifier}: {mismatch}")
        save_example(folder, identifier, pcm(folder / f"job-{identifier}.f32"), {
            **metadata, "settings": settings, "truth": truth, "readback": actual,
            "mismatch": mismatch,
        })
    print(engine, split, group, len(jobs), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path, help="Original experiment")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--split", choices=("tune", "test"), required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    host = args.root / "host"
    if not host.exists():
        host.symlink_to((args.source / "host").resolve())
    if args.split == "tune":
        paths = [args.source / "vocadito" / "Audio" / f"vocadito_{i}.wav" for i in TUNE_IDS]
    else:
        paths = [args.root / "new-singers" / f"{i}_long_straight_a.wav" for i in TEST_SINGERS]
    keys = (0, 2, 5, 7, 9, 11)
    payload = [(p,args.root,engine,args.split,keys[i])
               for i,p in enumerate(paths) for engine in ("au","pb")]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(render, payload):
            pass


if __name__ == "__main__":
    main()
