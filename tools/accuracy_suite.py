#!/usr/bin/env python3
"""One local frozen-benchmark command across Music Lab's separate runtimes."""

import argparse
import importlib
import importlib.metadata
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from accuracy.core import Context, aggregate, digest, load, regressions, write

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = Path("/Volumes/external/music/experiments/accuracy-20261203")
LOCK = ROOT / "tools/accuracy/20261203.json"
MODEL_FILES = (
    "studio/acoustic/key_model.py",
    "studio/acoustic/chord_model.py",
    "tone/minifreak_lab/separated_ranker_v1.json",
)
AREAS = {
    "transcription-gt": ("studio", "studio_cases", "transcription"),
    "score-loss": ("studio", "studio_cases", "score_loss"),
    "arrangement-cover": ("studio", "studio_cases", "arrangement"),
    "tempo-key": ("studio", "studio_cases", "key"),
    "chords": ("studio", "studio_cases", "chords"),
    "tab-strings": ("studio", "studio_cases", "tab_strings"),
    "synth-duration": ("studio", "studio_cases", "synth_duration"),
    "vocal-fx": ("tone", "tone_cases", "vocal_fx"),
    "guitar-fx": ("tone", "tone_cases", "guitar_fx"),
    "minifreak-match": ("tone", "tone_cases", "minifreak"),
    "synth-tone": ("tone", "tone_cases", "synth_tone"),
    "song-agent": ("studio", "song_cases", "song_agent"),
    "alias-equivalence": ("studio", "alias_cases", "aliases"),
}


def worker(area, data, assets, output, full, inject, inventory):
    lock = None
    if not inventory:
        entry = load(LOCK)["areas"][area]
        path = data / entry["inventory"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Frozen inventory changed: {path}")
        lock = load(path)
        lock["noise"] = entry["noise"]
        if "current_receipt" in entry:
            override = entry["current_receipt"]
            path = data / override["path"]
            if digest(path) != override["sha256"]:
                raise ValueError(f"Current-master baseline receipt changed: {path}")
            recorded = load(path)
            if recorded["area"] != area or recorded["mode"] != "full" or recorded["injected"]:
                raise ValueError("Current-master baseline must be a normal full replay")
            old = {(r["cohort"], r["id"]): r["expected"] for r in lock["full"]}
            current = {}
            for r in recorded["items"]:
                key = (r["cohort"], r["id"])
                if key in current or key not in old or r["expected"] != old[key]:
                    raise ValueError("Current-master receipt uses a different frozen case")
                if r["actual"].keys() != old[key].keys():
                    raise ValueError("Current-master baseline has different metrics")
                current[key] = r["actual"]
            if current.keys() != old.keys():
                raise ValueError("Current-master baseline is missing frozen cases")
            lock["current_items"] = current
    context = Context(data, assets, output, lock, full, inject)
    _, module, function = AREAS[area]
    getattr(importlib.import_module(f"accuracy.{module}"), function)(context)
    if inventory:
        write(output / "inventory.json", context.inventory())
        return 0
    start = time.monotonic()
    rows = context.run()
    metrics = aggregate(rows)
    mode = "full" if full else "fast"
    recorded = entry["baseline"][mode]
    computed = {
        "cases": len(rows),
        "metrics": {
            key: {"value": row["expected"], "n": row["expected_n"]} for key, row in metrics.items()
        },
    }
    if recorded != computed:
        raise ValueError("Recorded baseline summary does not match the frozen item metrics")
    failures = regressions(metrics, lock["noise"])
    versions = {}
    for package in ("numpy", "scipy", "mir_eval", "onnxruntime", "pedalboard", "librosa"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    report = {
        "area": area,
        "mode": mode,
        "injected": inject,
        "seconds": time.monotonic() - start,
        "metrics": metrics,
        "items": rows,
        "failures": failures,
        "inputs": context.hashes,
        "inventory_sha256": entry["sha256"],
        "python": sys.version,
        "packages": versions,
    }
    write(output / "result.json", report)
    for line in failures:
        print(line, flush=True)
    return 2 if inject and not failures else int(bool(failures))


def run(args):
    data = args.data.resolve()
    assets = args.assets.resolve()
    if not data.is_dir() or not assets.is_dir():
        raise ValueError("Frozen dataset or installed assets root is missing")
    if not args.inventory:
        freeze = load(LOCK)
        if freeze["data"] != str(data) or freeze["assets"] != str(assets):
            raise ValueError("Data/assets must match the frozen local inventory")
    tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = data / "accuracy-suite/runs" / tag
    output.mkdir(parents=True)
    mode = "full" if args.full else "fast"
    overall = {
        "mode": mode,
        "injected": args.inject,
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(
            ["git", "status", "--short"], cwd=ROOT, text=True
        ).splitlines(),
        "model_sha256": {
            **{name: digest(ROOT / name) for name in MODEL_FILES},
            **{
                str(path): digest(path)
                for path in (
                    assets / "models/basic-pitch/nmp.onnx",
                    assets / "models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx",
                )
                if path.is_file()
            },
        },
        "areas": {},
    }
    if not args.inventory:
        overall["baseline_commit"] = freeze["baseline_commit"]
        overall["baseline_sha256"] = digest(LOCK)
    start = time.monotonic()
    for area in dict.fromkeys(args.area or AREAS):
        component = AREAS[area][0]
        python = (
            assets / ".venv/bin/python"
            if component == "studio"
            else (assets.parent / "tone/.venv/bin/python")
        )
        dest = output / area
        dest.mkdir()
        cache = dest / "cache"
        cache.mkdir()
        (cache / "tmp").mkdir()
        env = dict(
            os.environ,
            MCOPY_ASSETS_ROOT=str(assets),
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=os.pathsep.join(
                [
                    str(ROOT / component),
                    str(ROOT / "tools"),
                    str(data / "transcription-gt/metric-env/lib/python3.12/site-packages"),
                ]
            ),
            NUMBA_CACHE_DIR=str(cache / "numba"),
            XDG_CACHE_HOME=str(cache),
            MPLCONFIGDIR=str(cache / "mpl"),
            OMP_NUM_THREADS="1",
            TMPDIR=str(cache / "tmp"),
            OPENBLAS_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
            TORCH_NUM_THREADS="1",
            HF_HUB_OFFLINE="1",
        )
        command = [
            str(python),
            str(Path(__file__).resolve()),
            "--worker",
            area,
            "--data",
            str(data),
            "--assets",
            str(assets),
            "--output",
            str(dest),
        ]
        if args.full:
            command.append("--full")
        if args.inject:
            command.append("--inject")
        if args.inventory:
            command.append("--inventory")
        print(f"{area}: {dest}", flush=True)
        t0 = time.monotonic()
        with (dest / "run.log").open("x") as stream:
            result = subprocess.run(
                command,
                cwd=ROOT / component,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        record = {
            "exit_code": result.returncode,
            "seconds": time.monotonic() - t0,
            "log": str(dest / "run.log"),
        }
        report = dest / ("inventory.json" if args.inventory else "result.json")
        if report.is_file():
            record["result"] = str(report)
        else:
            record["error"] = "Worker did not publish a complete receipt"
        overall["areas"][area] = record
        print(f"{area}: exit {result.returncode} ({record['seconds']:.1f}s)", flush=True)
    overall["seconds"] = time.monotonic() - start
    write(output / "summary.json", overall)
    print(f"Accuracy suite receipt: {output / 'summary.json'}", flush=True)
    return int(any(r["exit_code"] or "error" in r for r in overall["areas"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="All listed frozen test cases")
    parser.add_argument("--area", choices=AREAS, action="append", help="Run specific areas")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--assets",
        type=Path,
        default=Path(os.environ.get("MCOPY_ASSETS_ROOT", "~/Music/music-lab/studio")).expanduser(),
    )
    parser.add_argument(
        "--inject", action="store_true", help="Deliberate regression probe; never an acceptance run"
    )
    parser.add_argument("--inventory", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker", choices=AREAS, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(
            args.worker, args.data, args.assets, args.output, args.full, args.inject, args.inventory
        )
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
