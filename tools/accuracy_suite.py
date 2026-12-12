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
from accuracy.refresh import (
    adopt_refresh,
    invariant_failures,
    master_entry,
    new_coverage_failures,
    receipt_items,
    validate_inventory,
)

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
    "structure": ("studio", "structure_cases", "structure"),
    "nonband-audio": ("studio", "nonband_audio_cases", "nonband_audio"),
    "live-release": ("studio", "live_release_cases", "live_release"),
    "guitar-technique": ("studio", "guitar_technique_cases", "guitar_technique"),
    "synth-pitch": ("studio", "synth_pitch_cases", "synth_pitch"),
    "guitar-mix": ("studio", "guitar_mix_cases", "guitar_mix"),
    "live-separation": ("studio", "live_separation_cases", "live_separation"),
    "guitar-tone": ("tone", "guitar_tone_cases", "guitar_tone"),
    "tsumugi": ("studio", "tsumugi_cases", "tsumugi"),
    "synth-panel": ("studio", "synth_panel_cases", "synth_panel"),
}
HEAVY_AREAS = {"tsumugi", "synth-panel"}
# PR 71 outputs the sounding register while these historical Slakh labels are
# octave-shifted. Keep their raw scores in the receipt/change report, but use
# the independently frozen folded precision/recall/F1 as the accuracy gates.
RAW_BASS_DIAGNOSTICS = {
    f"slakh/bass/{stage}_{metric}"
    for stage in ("onset", "offset")
    for metric in ("precision", "recall", "f1")
}


def gated_metrics(area, metrics):
    if area == "transcription-gt":
        return {name: value for name, value in metrics.items() if name not in RAW_BASS_DIAGNOSTICS}
    return metrics


def require_heavy_lock(data):
    owner = data / "sep.lock/owner"
    fields = owner.read_text().split() if owner.is_file() else []
    if ROOT.name not in fields or "PID" not in fields:
        raise ValueError("Heavy area requires the caller's exclusive sep.lock")
    try:
        pid = int(fields[fields.index("PID") + 1])
        if pid <= 0:
            raise ValueError
        os.kill(pid, 0)
    except (IndexError, ValueError, OSError) as error:
        raise ValueError("Heavy lock owner is not live; report stale lock to supervisor") from error


def worker(area, data, assets, output, full, inject, inventory, refresh=False):
    if area in HEAVY_AREAS and not inventory:
        require_heavy_lock(data)
    if refresh and not full:
        raise ValueError("Baseline refresh must run the entire frozen cohort")
    lock = None
    previous = None
    entry = None
    if not inventory:
        entry = load(LOCK)["areas"].get(area)
        if entry is None and not refresh:
            raise ValueError(f"No adopted baseline for {area}; review and refresh first")
    if entry is not None:
        path = data / entry["inventory"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Frozen inventory changed: {path}")
        previous = load(path)
        for old, new in load(LOCK).get("moved_from", {}).items():
            previous["files"] = {
                new + k[len(old) :] if k.startswith(old + "/") else k: v
                for k, v in previous["files"].items()
            }
        if not refresh:
            lock = previous
            lock["noise"] = entry["noise"]
            if "current_receipt" in entry:
                override = entry["current_receipt"]
                path = data / override["path"]
                if digest(path) != override["sha256"]:
                    raise ValueError(f"Current-master baseline receipt changed: {path}")
                lock["current_items"] = receipt_items(lock, load(path), area)
    context = Context(data, assets, output, lock, full, inject)
    _, module, function = AREAS[area]
    getattr(importlib.import_module(f"accuracy.{module}"), function)(context)
    if inventory:
        write(output / "inventory.json", context.inventory())
        return 0
    if refresh:
        fresh = context.inventory()
        if previous is not None:
            validate_inventory(previous, fresh)
        write(output / "inventory.json", fresh)
        context.frozen = fresh
    start = time.monotonic()
    rows = context.run()
    metrics = aggregate(rows)
    mode = "full" if full else "fast"
    if not refresh:
        recorded = entry["baseline"][mode]
        computed = {
            "cases": len(rows),
            "metrics": {
                key: {"value": row["expected"], "n": row["expected_n"]}
                for key, row in metrics.items()
            },
        }
        if recorded != computed:
            raise ValueError("Recorded baseline summary does not match the frozen item metrics")
    gates = gated_metrics(area, metrics)
    failures = regressions(gates, entry["noise"] if entry else {})
    invariants = (
        invariant_failures(area, rows) + new_coverage_failures(previous, rows) if refresh else []
    )
    versions = {}
    for package in (
        "numpy",
        "scipy",
        "mir_eval",
        "onnxruntime",
        "pedalboard",
        "librosa",
    ):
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
        **(
            {"diagnostic_metrics": sorted(metrics.keys() - gates.keys())}
            if metrics.keys() - gates.keys()
            else {}
        ),
        "items": rows,
        "failures": failures,
        "inputs": context.hashes,
        "inventory_sha256": digest(output / "inventory.json") if refresh else entry["sha256"],
        "refresh": refresh,
        "invariant_failures": invariants,
        "python": sys.version,
        "packages": versions,
    }
    write(output / "result.json", report)
    for line in failures + invariants:
        print(line, flush=True)
    if refresh:
        return int(bool(invariants))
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
    mode = "full" if args.full or args.refresh_baseline else "fast"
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
    if args.refresh_baseline:
        if overall["git_status"]:
            raise ValueError("Refresh requires a clean checkout")
        master = subprocess.check_output(
            ["git", "rev-parse", "origin/master"], cwd=ROOT, text=True
        ).strip()
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", master, overall["git"]],
            cwd=ROOT,
            check=True,
        )
        overall["refresh_master"] = master
        if HEAVY_AREAS.intersection(freeze["areas"]) and not args.heavy:
            raise ValueError("Registered heavy coverage requires --heavy for complete refresh")
        write(output / "previous-lock.json", freeze)
    start = time.monotonic()
    selected = list(dict.fromkeys(args.area or [a for a in AREAS if a not in HEAVY_AREAS]))
    if args.heavy and not args.area:
        selected = [*sorted(HEAVY_AREAS), *selected]
    for area in selected:
        if area in HEAVY_AREAS and not args.inventory:
            require_heavy_lock(data)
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
                    *(
                        [str(data / "separation-sdr/eval-venv/lib/python3.12/site-packages")]
                        if area == "live-separation"
                        else []
                    ),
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
        if args.full or args.refresh_baseline:
            command.append("--full")
        if args.refresh_baseline:
            command.append("--refresh-baseline")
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
    bad = any(r["exit_code"] or "error" in r for r in overall["areas"].values())
    if args.refresh_baseline and not bad:
        # Each worker used the historical inventory, but adoption takes all
        # current measured values, including improvements and trade-offs.
        candidate = {
            **freeze,
            "baseline_commit": master,
            "baseline_source_commit": overall["git"],
            "model_sha256": overall["model_sha256"],
            "areas": {
                **{area: entry for area, entry in freeze["areas"].items() if area not in selected},
                **{
                    area: master_entry(area, data, output / area, master, freeze["areas"].get(area))
                    for area in selected
                },
            },
        }
        if (
            digest(LOCK) != overall["baseline_sha256"]
            or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            != overall["git"]
            or subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).strip()
        ):
            raise ValueError("Checkout or prior lock changed during refresh; candidate not adopted")
        overall.update(
            adopt_refresh(
                freeze,
                candidate,
                data,
                output,
                LOCK,
                overall["baseline_sha256"],
                accept=getattr(args, "accept_eligibility_changes", False),
                accept_value_decreases=getattr(args, "accept_value_decreases", False),
            )
        )
        if not overall["refresh_adopted"]:
            print(overall["refresh_rejected"], flush=True)
            bad = True
    write(output / "summary.json", overall)
    print(f"Accuracy suite receipt: {output / 'summary.json'}", flush=True)
    if args.inject:
        # A process error (even exit 1) is not evidence of metric sensitivity.
        for record in overall["areas"].values():
            if record["exit_code"] != 1 or "result" not in record:
                return 2
            try:
                result = load(Path(record["result"]))
            except (OSError, ValueError):
                return 2
            if (
                not isinstance(result, dict)
                or result.get("injected") is not True
                or not result.get("failures")
            ):
                return 2
        return 1
    return int(bad)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="All listed frozen test cases")
    parser.add_argument("--area", choices=AREAS, action="append", help="Run specific areas")
    parser.add_argument(
        "--heavy",
        action="store_true",
        help="Include Tsumugi specialists and synth panel (full only; hold sep.lock)",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--assets",
        type=Path,
        default=Path(
            os.environ.get("MCOPY_ASSETS_ROOT", "~/Projects/music/music-lab/studio")
        ).expanduser(),
    )
    parser.add_argument(
        "--inject",
        action="store_true",
        help="Deliberate regression probe; never an acceptance run",
    )
    parser.add_argument(
        "--refresh-baseline",
        action="store_true",
        help="Measure all full frozen cohorts on the current rebased master and update the lock",
    )
    parser.add_argument(
        "--accept-eligibility-changes",
        action="store_true",
        help="Explicitly accept reviewed changes in which full cases score conditional metrics",
    )
    parser.add_argument(
        "--accept-value-decreases",
        action="store_true",
        help="Explicitly accept reviewed decreases in fast or full aggregate values",
    )
    parser.add_argument("--inventory", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker", choices=AREAS, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.heavy and not (args.full or args.refresh_baseline):
        parser.error("--heavy requires --full or --refresh-baseline")
    if not args.worker and args.area and HEAVY_AREAS.intersection(args.area) and not args.heavy:
        parser.error("Heavy areas require --heavy")
    if args.refresh_baseline and (args.inject or args.inventory or args.area):
        parser.error(
            "--refresh-baseline requires all areas and no injection or inventory-only mode"
        )
    if args.accept_eligibility_changes and (not args.refresh_baseline or args.worker):
        parser.error("--accept-eligibility-changes requires a parent baseline refresh")
    if args.accept_value_decreases and (not args.refresh_baseline or args.worker):
        parser.error("--accept-value-decreases requires a parent baseline refresh")
    if args.worker:
        return worker(
            args.worker,
            args.data,
            args.assets,
            args.output,
            args.full,
            args.inject,
            args.inventory,
            args.refresh_baseline,
        )
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
