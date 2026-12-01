from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .audio_storage import verify_flac
from .runtime import ROOT, assets_root
from .separation_orchestrator import DEFAULT_PLAN, load_plan, save


def main() -> None:
    legacy = __package__ == "musiccopy.separation"
    parser = argparse.ArgumentParser(description="Remove WAV copies with verified FLAC equivalents")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN if legacy else None)
    args = parser.parse_args()
    if args.plan is None:
        parser.error("--plan is required")
    plan = load_plan(args.plan)
    root = ROOT if legacy else assets_root()
    state = json.loads((Path(plan["work_dir"]) / "workflow.json").read_text())
    unfinished = [
        Path(job["output"])
        for job in plan["local_jobs"]
        if state["jobs"].get(job["id"], {}).get("status") != "complete"
    ]
    protected: set[str] = set()
    groups: dict[tuple[int, int], list[Path]] = {}
    for folder in (root / "runs", root / "archive"):
        for directory, _, files in os.walk(folder):
            for name in files:
                path = Path(directory) / name
                if name == "job.json":
                    job = json.loads(path.read_text())
                    inputs = [job.get("input"), *job.get("references", {}).values()]
                    protected.update(str(Path(p).resolve()) for p in inputs if p)
                if path.suffix.lower() != ".wav" or path.is_symlink():
                    continue
                stats = path.stat()
                groups.setdefault((stats.st_dev, stats.st_ino), []).append(path)
    report: dict[str, Any] = {
        "started_at": datetime.now(UTC).isoformat(),
        "status": "running",
        "policy": "Keep FLAC and MP3; delete WAV only after full sample verification.",
        "entries": [],
    }
    destination = root / "runs/audio-storage-cleanup/report.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    reclaimed = 0
    deleted_paths = 0
    counts: Counter[str] = Counter()
    for number, paths in enumerate(groups.values(), 1):
        raw = next((p for p in paths if p.with_suffix(".flac").is_file()), paths[0])
        stats = raw.stat()
        flac = raw.with_suffix(".flac")
        entry: dict[str, Any] = {
            "paths": [str(p) for p in paths],
            "size_bytes": stats.st_size,
            "allocated_bytes": stats.st_blocks * 512,
        }
        if any(str(p.resolve()) in protected or p.stem.lower() == "input" for p in paths):
            entry["status"] = "retained_input"
        elif any(p.is_relative_to(directory) for p in paths for directory in unfinished):
            entry["status"] = "retained_unfinished_job"
        elif not flac.is_file():
            entry["status"] = "retained_no_flac"
        else:
            try:
                flac_stats = flac.lstat()
                validation = verify_flac(raw, flac)
                if validation["maximum_sample_error"] != 0.0:
                    raise ValueError(f"WAV cleanup requires an exact sample match: {flac}")
                for path, original in [(p, stats) for p in paths] + [(flac, flac_stats)]:
                    current = path.lstat()
                    if (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns) != (
                        original.st_dev,
                        original.st_ino,
                        original.st_size,
                        original.st_mtime_ns,
                    ):
                        raise ValueError(f"Audio changed before cleanup: {path}")
                entry["validation"] = validation
                for path in paths:
                    path.unlink()
                entry["status"] = "deleted"
                deleted_paths += len(paths)
                if stats.st_nlink == len(paths):
                    reclaimed += stats.st_blocks * 512
            except (OSError, RuntimeError, ValueError) as error:
                entry.update(status="retained_validation_failed", error=str(error))
                print(json.dumps({"retained": str(raw), "error": str(error)}), flush=True)
        counts[entry["status"]] += 1
        report["entries"].append(entry)
        report.update(counts=dict(counts), deleted_paths=deleted_paths, reclaimed_bytes=reclaimed)
        save(destination, report)
        if number % 25 == 0:
            print(
                json.dumps({"checked": number, "total": len(groups), **report["counts"]}),
                flush=True,
            )
    report.update(status="complete", completed_at=datetime.now(UTC).isoformat())
    save(destination, report)
    print(
        json.dumps(
            {
                "report": str(destination),
                "counts": dict(counts),
                "deleted_paths": deleted_paths,
                "reclaimed_bytes": reclaimed,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
