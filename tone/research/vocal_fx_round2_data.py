"""Render the second, singer-disjoint vocal FX benchmark on the installed AU and Pedalboard."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pedalboard as pb

from research.render_vocal_fx import (
    au_settings,
    hash_file,
    make_source,
    pb_render,
    save_example,
    signal,
)
from research.repair_vocal_fx_eq import high_response, pcm
from scripts.measure_fx import RATE

# All are distinct vocadito singer IDs, disjoint from PR 43's twelve vocadito groups.
SPLITS = {"tune": (5, 11, 14, 18, 20, 22, 25, 27, 30),
          "test": (15, 19, 21, 23, 26, 29, 32, 34)}
OLD = (1, 2, 4, 6, 7, 10, 12, 13, 24, 33, 35, 37)
GAINS = (-12, -8, -4, 4, 8, 12)
STRENGTHS = (.18, .44, .74, .98)
HARMONIES = ((0, -7), (0, -4), (0, 3), (0, 7), (1, -4), (1, -2), (1, 2), (1, 4))
EXTRA_EQ = ((2500, -8), (2500, 8), (6500, -8), (6500, 8))


def key_for(source: np.ndarray) -> tuple[int, str | None]:
    # Reuse the exact PR 39 estimator to choose the simulated song's supplied
    # major-scale tonic. This is a controlled setting, not a human key annotation.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "studio"))
    key_module = importlib.import_module("acoustic.key_estimation")
    key = key_module.estimate_key(signal.resample_poly(source[round(4.5 * RATE):], 22050, RATE))
    if key is None:
        return 0, None
    root, mode = key.split()
    return (int(key_module.NAMES.index(root)) + (3 if mode == "minor" else 0)) % 12, key


def render(job: tuple[Path, Path, str, str, str, int]) -> None:
    path, root, engine, split, singer, seed = job
    folder = root / "renders" / engine / path.stem
    folder.mkdir(parents=True, exist_ok=False)
    source = make_source(path)
    tonic, key = key_for(source)
    meta = {"source": str(path), "source_sha256": hash_file(path), "split": split,
            "group": singer, "engine": engine, "key": tonic, "key_ranker": key}
    rng = np.random.default_rng(seed)
    indices: list[tuple[str, tuple[str, ...], float | tuple[int, int] | None]] = [
        ("dry", (), None),
        *[(f"eq-{i}", ("eq",), float(g)) for i, g in enumerate(GAINS)],
        *[(f"harm-{i}", ("harmony",), h) for i, h in enumerate(HARMONIES)
          if engine == "au" or h[0] == 0],
        *[(f"{effect}-{i}", (effect,), None)
          for effect in ("delay", "reverb", "comp", "chorus") for i in range(3)],
        ("stack", ("eq", "comp", "reverb"), None),
    ]
    if engine == "au":
        indices.extend((f"tune-{i}", ("tune",), s) for i, s in enumerate(STRENGTHS))
    if engine == "pb":
        for name, kinds, value in indices:
            if name.startswith("eq-"):
                assert isinstance(value, float)
                _, truth = au_settings(kinds, rng)
                truth["eq_tilt_db"] = value
                audio = pb.HighShelfFilter(cutoff_frequency_hz=4420, gain_db=value, q=.7)(
                    np.stack([source, source]), RATE)
            elif name.startswith("harm-"):
                assert isinstance(value, tuple)
                mode, interval = value
                _, truth = au_settings(kinds, rng)
                truth.update(harmony_scale=float(mode), harmony_interval=float(interval),
                             harmony_above=float(interval > 0))
                audio = np.stack([source, source])
                audio[0] += .6 * pb.PitchShift(semitones=interval)(source, RATE)
            else:
                audio, truth = pb_render(source, kinds, rng)
            save_example(folder, name, audio, {**meta, "truth": truth})
        print(engine, split, singer, len(indices), flush=True)
        return

    source.tofile(folder / "source.f32")
    jobs, records = [], []
    for name, kinds, value in indices:
        settings, truth = au_settings(kinds, rng)
        if name.startswith("eq-"):
            assert isinstance(value, float)
            settings["EQ High Shelf Gain"] = (value + 24) / 48
            truth["eq_tilt_db"] = value
        elif name.startswith("tune-"):
            assert isinstance(value, float)
            settings["Tune Attack"] = value
            truth["tune_strength"] = value
        elif name.startswith("harm-"):
            assert isinstance(value, tuple)
            mode, interval = value
            settings.update({"Scale": mode, "Key Root Note": (tonic + 3) % 12,
                             "Voice 1 L Semitones": (interval + 12) / 24 if not mode else .5,
                             "Voice 1 L Interval": (interval + 7) / 14 if mode else .5})
            truth.update(harmony_scale=float(mode), harmony_interval=float(interval),
                         harmony_above=float(interval > 0))
        jobs.append({"id": f"job-{name}", "settings": settings, "midi": False})
        records.append((name, truth, settings))
    manifest = folder / "jobs.json"
    manifest.write_text(json.dumps(jobs, indent=2))
    with (folder / "host.log").open("w") as log:
        subprocess.run([str(root / "host"), str(folder / "source.f32"), str(manifest), str(folder)],
                       check=True, timeout=1800, stdout=log, stderr=subprocess.STDOUT)
    dry = pcm(folder / "job-dry.f32")
    for name, truth, settings in records:
        actual = json.loads((folder / f"job-{name}.json").read_text())
        if any(abs(actual[k] - v) > .0001 for k, v in settings.items()):
            raise ValueError(f"AU readback mismatch: {folder}/{name}")
        audio = pcm(folder / f"job-{name}.f32")
        response = high_response(audio, dry) if name.startswith("eq-") else None
        if response is not None and abs(response - truth["eq_tilt_db"]) > 2:
            raise ValueError(f"EQ probe mismatch: {folder}/{name}: {response}")
        save_example(folder, name, audio, {**meta, "truth": truth, "settings": settings,
                     "readback": actual, "shelf_probe_db": response})
    print(engine, split, singer, len(jobs), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--extra-only", action="store_true")
    p.add_argument("--verify-probes", action="store_true")
    args = p.parse_args()
    source = args.previous / "vocadito"
    with (source / "vocadito_metadata.csv").open() as f:
        singers = {int(r["track_id"]): r["singer_id"] for r in csv.DictReader(f)}
    groups = [singers[i] for i in (*SPLITS["tune"], *SPLITS["test"], *OLD)]
    if len(groups) != len(set(groups)):
        raise ValueError("Singer split overlap")
    if args.verify_probes:
        verify_probes(args.root, args.split)
        return
    host = args.root / "host"
    if not host.exists():
        host.symlink_to((args.previous / "host").resolve())
    jobs = [(source / "Audio" / f"vocadito_{i}.wav", args.root, engine,
             args.split, singers[i], 2_026_121_000 + i * 13 + int(engine == "pb"))
            for i in SPLITS[args.split] for engine in ("au", "pb")]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(render_extra if args.extra_only else render, jobs))


def render_extra(job: tuple[Path, Path, str, str, str, int]) -> None:
    """Add two other shelf cutoffs and four Natural Minor settings to the same split."""
    path, root, engine, split, singer, seed = job
    folder = root / "renders" / engine / path.stem
    source = make_source(path)
    meta = json.loads((folder / "dry.json").read_text())
    meta = {k: meta[k] for k in ("source", "source_sha256", "split", "group",
                                "engine", "key", "key_ranker")}
    rng = np.random.default_rng(seed + 442)
    jobs, records = [], []
    for index, (cutoff, gain) in enumerate(EXTRA_EQ):
        name = f"extra-eq-{index}"
        settings, truth = au_settings(("eq",), rng)
        truth.update(eq_tilt_db=float(gain), eq_shelf_hz=float(cutoff))
        if engine == "pb":
            audio = pb.HighShelfFilter(cutoff_frequency_hz=cutoff, gain_db=gain, q=.7)(
                np.stack([source, source]), RATE)
            save_example(folder, name, audio, {**meta, "truth": truth})
            continue
        # Confirmed AU frequency control mapping from the installed default's
        # serialized frequencies and parameter readback, 20 + 19980*x**5.
        settings.update({"EQ High Shelf Frequency": ((cutoff-20)/19980)**.2,
                         "EQ High Shelf Gain": (gain+24)/48})
        jobs.append({"id": f"job-{name}", "settings": settings, "midi": False})
        records.append((name, truth, settings, meta))
    if engine == "au":
        for index, interval in enumerate((-4, -2, 2, 4)):
            name = f"minor-{index}"
            settings, truth = au_settings(("harmony",), rng)
            minor = (int(meta["key"]) + 9) % 12
            settings.update({"Scale": 2, "Key Root Note": (minor + 3) % 12,
                             "Voice 1 L Semitones": .5,
                             "Voice 1 L Interval": (interval + 7) / 14})
            truth.update(harmony_scale=1., harmony_interval=float(interval),
                         harmony_above=float(interval > 0), harmony_plugin_scale=2.)
            jobs.append({"id": f"job-{name}", "settings": settings, "midi": False})
            records.append((name, truth, settings, {**meta, "key": minor, "key_mode": "minor"}))
        manifest = folder / "jobs-extra.json"
        manifest.write_text(json.dumps(jobs, indent=2))
        with (folder / "host-extra.log").open("x") as log:
            subprocess.run([str(root / "host"), str(folder / "source.f32"), str(manifest),
                            str(folder)], check=True, timeout=1200,
                           stdout=log, stderr=subprocess.STDOUT)
        dry = pcm(folder / "job-dry.f32")
        for name, truth, settings, metadata in records:
            actual = json.loads((folder / f"job-{name}.json").read_text())
            if any(abs(actual[k] - v) > .0001 for k, v in settings.items()):
                raise ValueError(f"AU readback mismatch: {folder}/{name}")
            audio = pcm(folder / f"job-{name}.f32")
            response = high_response(audio, dry) if name.startswith("extra-eq") else None
            if response is not None and abs(response-truth["eq_tilt_db"]) > 2:
                raise ValueError(f"EQ probe mismatch: {folder}/{name}: {response}")
            midpoint = (center_response(audio, dry, truth["eq_shelf_hz"])
                        if response is not None else None)
            if midpoint is not None and abs(midpoint-truth["eq_tilt_db"]/2) > 2:
                raise ValueError(f"EQ cutoff probe mismatch: {folder}/{name}: {midpoint}")
            save_example(folder, name, audio, {**metadata, "truth": truth, "settings": settings,
                         "readback": actual, "shelf_probe_db": response,
                         "center_probe_db": midpoint})
    print(engine, split, singer, "extra", flush=True)


def center_response(audio: np.ndarray, dry: np.ndarray, cutoff: float) -> float:
    """Probe the independent broadband pulse near the shelf's half-gain frequency."""
    offset = int(np.argmax(np.max(abs(dry[:, :RATE]), axis=0)))
    start = max(0, offset-1024)
    stop = start+4096
    a = np.sum(abs(np.fft.rfft(audio[:, start:stop], axis=1))**2, axis=0)
    b = np.sum(abs(np.fft.rfft(dry[:, start:stop], axis=1))**2, axis=0)
    freq = np.fft.rfftfreq(4096, 1/RATE)
    mask = (freq > .87*cutoff) & (freq < 1.13*cutoff) & (b > b.max()*.001)
    if mask.sum() < 20:
        raise ValueError("Insufficient shelf cutoff probe support")
    return float(np.median(10*np.log10(np.maximum(a[mask], 1e-20)/b[mask])))


def verify_probes(root: Path, split: str) -> None:
    receipt = []
    for track in SPLITS[split]:
        folder = root / "renders" / "au" / f"vocadito_{track}"
        dry = pcm(folder / "job-dry.f32")
        for label in sorted((*folder.glob("eq-*.json"), *folder.glob("extra-eq-*.json"))):
            truth = json.loads(label.read_text())["truth"]
            gain, cutoff = truth["eq_tilt_db"], truth.get("eq_shelf_hz", 4420.)
            wet = pcm(folder / f"job-{label.stem}.f32")
            high = high_response(wet, dry)
            center = center_response(wet, dry, cutoff)
            if abs(high-gain) > 2 or abs(center-gain/2) > 2:
                raise ValueError(f"Shelf probe mismatch: {label}")
            receipt.append({"label": str(label), "label_sha256": hash_file(label),
                            "gain_db": gain, "cutoff_hz": cutoff,
                            "measured_high_db": high, "measured_center_db": center})
    with (root / f"eq-probes-{split}.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)


if __name__ == "__main__":
    main()
