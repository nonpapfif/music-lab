"""Rerender only mislabeled AU EQ examples, keeping the original experiment intact."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from mantra_presets import shelf_band_settings
from research.render_vocal_fx import probe_metrics, save_example
from scripts.measure_fx import BLOCK, RATE


def pcm(path: Path) -> np.ndarray:
    return np.fromfile(path, "<f4").reshape(-1, 2, BLOCK).transpose(1, 0, 2).reshape(2, -1)


def high_response(audio: np.ndarray, dry: np.ndarray) -> float:
    offset = int(np.argmax(np.max(abs(dry[:, :RATE]), axis=0)))
    start = max(0, offset - 1024)
    stop = start + 4096
    a = np.sum(abs(np.fft.rfft(audio[:, start:stop], axis=1))**2, axis=0)
    b = np.sum(abs(np.fft.rfft(dry[:, start:stop], axis=1))**2, axis=0)
    freq = np.fft.rfftfreq(4096, 1 / RATE)
    mask = (freq > 12000) & (freq < 16000) & (b > b.max() * .001)
    if mask.sum() < 20:
        raise ValueError("Insufficient high-frequency probe support")
    return float(np.median(10 * np.log10(np.maximum(a[mask], 1e-20) / b[mask])))


def repair_track(args: tuple[Path, Path]) -> list[dict[str, Any]]:
    old, new = args
    new.mkdir(parents=True, exist_ok=False)
    rows: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    jobs: list[dict[str, Any]] = []
    for label in sorted(old.glob("[0-9][0-9].json")):
        record = json.loads(label.read_text())
        if record["engine"] == "au" and record["truth"]["eq"]:
            settings = {**record["settings"], **shelf_band_settings()}
            job: dict[str, Any] = {
                "id": f"job-{label.stem}", "settings": settings, "midi": False,
            }
            jobs.append(job)
            rows.append((label.stem, record, job))
        else:
            for source in (label, label.with_suffix(".wav")):
                (new / source.name).symlink_to(source.resolve())
    if not jobs:
        return []
    manifest = new / "jobs.json"
    manifest.write_text(json.dumps(jobs, indent=2))
    with (new / "host.log").open("w") as log:
        subprocess.run([str(new.parents[2] / "host"), str(old / "source.f32"),
                        str(manifest), str(new)], check=True, stdout=log,
                       stderr=subprocess.STDOUT, timeout=600)
    dry = pcm(old / "job-00.f32")
    evidence = []
    for identifier, record, job in rows:
        actual = json.loads((new / f"job-{identifier}.json").read_text())
        mismatch = {k: [v, actual[k]] for k, v in job["settings"].items()
                    if abs(actual[k] - v) > .0001}
        if mismatch:
            raise ValueError(f"AU readback mismatch: {new}/{identifier}: {mismatch}")
        audio = pcm(new / f"job-{identifier}.f32")
        truth = dict(record["truth"])
        probe_metrics(audio, dry, truth)
        isolated = not truth["delay"] and not truth["chorus"]
        response = high_response(audio, dry) if isolated else None
        if response is not None and abs(response - truth["eq_tilt_db"]) > 2:
            raise ValueError(f"Shelf response failed: {new}/{identifier}: {response}")
        save_example(new, identifier, audio, {
            **record, "settings": job["settings"], "readback": actual, "mismatch": mismatch,
            "truth": truth, "shelf_probe_db": response,
            "supersedes": str(old / f"{identifier}.json"),
        })
        evidence.append({"label": str(new / f"{identifier}.json"),
                         "requested_db": truth["eq_tilt_db"], "probe_db": response})
    print(new.name, len(jobs), "corrected", flush=True)
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.new.mkdir(parents=True, exist_ok=False)
    for name in ("host", "vocalset", "vocadito"):
        (args.new / name).symlink_to((args.old / name).resolve())
    jobs = [(p, args.new / p.relative_to(args.old))
            for p in sorted((args.old / "renders").glob("*/*")) if p.is_dir()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        evidence = [item for batch in pool.map(repair_track, jobs) for item in batch]
    (args.new / "eq-repair-receipt.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
