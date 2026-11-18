from __future__ import annotations

import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from musiccopy.separation.audio_storage import verify_flac
from musiccopy.separation.separation_orchestrator import DEFAULT_PLAN, ROOT, save


def main() -> None:
    plan = json.loads(DEFAULT_PLAN.read_text())
    state = json.loads((Path(plan["work_dir"]) / "workflow.json").read_text())
    unfinished = [
        Path(job["output"])
        for job in plan["local_jobs"]
        if state["jobs"].get(job["id"], {}).get("status") != "complete"
    ]
    gains = {
        item["raw"]: item.get("listening_gain", 1.0)
        for job in state["jobs"].values()
        if job["status"] == "complete"
        for item in job.get("outputs", [])
    }
    protected: set[str] = set()
    groups: dict[tuple[int, int], list[Path]] = {}
    for folder in (ROOT / "runs", ROOT / "archive"):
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
    destination = ROOT / "runs/audio-storage-cleanup/report.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    reclaimed = 0
    deleted_paths = 0
    counts: Counter[str] = Counter()
    for number, paths in enumerate(groups.values(), 1):
        raw = next((p for p in paths if p.with_suffix(".flac").is_file()), paths[0])
        stats = raw.stat()
        entry: dict[str, Any] = {
            "paths": [str(p) for p in paths],
            "size_bytes": stats.st_size,
            "allocated_bytes": stats.st_blocks * 512,
        }
        if any(str(p.resolve()) in protected or p.stem.lower() == "input" for p in paths):
            entry["status"] = "retained_input"
        elif any(p.is_relative_to(directory) for p in paths for directory in unfinished):
            entry["status"] = "retained_unfinished_job"
        elif not raw.with_suffix(".flac").is_file():
            entry["status"] = "retained_no_flac"
        else:
            try:
                validation = verify_flac(raw, raw.with_suffix(".flac"), gains.get(str(raw), 1.0))
                for path in paths:
                    current = path.stat()
                    if (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns) != (
                        stats.st_dev,
                        stats.st_ino,
                        stats.st_size,
                        stats.st_mtime_ns,
                    ):
                        raise ValueError(f"WAV changed before cleanup: {path}")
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
