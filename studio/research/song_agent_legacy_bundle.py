"""Stage archived local stems with verified delivery receipts for song-agent testing."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from audio_transcription import inspect_stems
from stem_analysis import inspect_timeline
from stem_separation.layers import measure_layers

Record = dict[str, Any]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> Record:
    data: Record = json.loads(path.read_text())
    return data


def write(path: Path, data: Any) -> None:
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def receipt(path: Path) -> Record:
    return {"path": str(path), "sha256": digest(path)}


def stage(
    archive: Path,
    audio: Path,
    output: Path,
    title: str,
    version: str,
    url: str,
    bpm: float | None = None,
) -> None:
    source_path = archive / "source.json"
    source = read(source_path)
    source_hash = digest(audio)
    if source["sha256"] != source_hash:
        raise ValueError("Archive source receipt does not identify the input FLAC")
    if float(source["source_start_seconds"]) != 0:
        raise ValueError("This benchmark importer requires the zero-offset retained input")
    output.mkdir(parents=True)
    adoption = output / "adoption.json"
    write(
        adoption,
        {
            "sha256": source_hash,
            "gain_db": source["gain_db"],
            "source_start_seconds": source["source_start_seconds"],
            "source_end_seconds": source["source_end_seconds"],
            "source_id": source["source_id"],
            "url": url,
            "version": version,
            "boundary_verified": False,
        },
    )
    recording_dir = output / "recording"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "recording_timeline",
            str(recording_dir),
            "--title",
            title,
            "--version",
            version,
            "--input",
            str(audio),
            "--prepared-source",
            str(adoption),
            "--steps-per-beat",
            "4",
            *(["--bpm", str(bpm)] if bpm is not None else []),
        ],
        check=True,
    )
    manifest = recording_dir / "manifest.json"
    recording = inspect_timeline(manifest)
    if recording["recording_id"] != source_hash or recording["audio"]["sha256"] != source_hash:
        raise RuntimeError("Prepared source changed")
    clock = {name: recording["audio"][name] for name in ("sample_rate", "channels", "frames")}
    stem_dir = output / "stems"
    stem_dir.mkdir()
    components = {}
    stems: Record = {}
    paths: dict[str, Path] = {}
    provenance = [receipt(source_path), receipt(adoption)]
    for component in sorted((archive / "local").iterdir()):
        if not component.is_dir():
            continue
        raw_path = component / "raw-manifest.json"
        job_path = component / "job.json"
        flac_path = component / "flac-validation.json"
        raw, job, validation = map(read, (raw_path, job_path, flac_path))
        if (
            raw["status"] != "complete"
            or raw["input_sha256"] != source_hash
            or job["input_sha256"] != source_hash
            or job["model_sha256"] != raw["model_sha256"]
            or job["model_id"] != raw["model"]
        ):
            raise ValueError(f"Invalid archived worker receipt: {component}")
        components[raw["model"]] = {
            "sha256": raw["model_sha256"],
            "raw_receipt": receipt(raw_path),
            "job_receipt": receipt(job_path),
            "flac_validation": receipt(flac_path),
        }
        for item in validation["outputs"]:
            path = component / Path(item["flac"]).name
            name = path.stem
            if (
                item["status"] != "passed"
                or name in stems
                or name not in job["selected_outputs"]
                or {key: item[key] for key in clock} != clock
                or digest(path) != item["flac_sha256"]
            ):
                raise ValueError(f"Invalid archived delivery receipt: {path}")
            dest = stem_dir / path.name
            shutil.copyfile(path, dest)
            if digest(dest) != item["flac_sha256"]:
                raise RuntimeError(f"Copy changed: {dest}")
            stems[name] = {
                "path": dest.name,
                "sha256": item["flac_sha256"],
                "model_output": name,
                "listening_gain": item["gain"],
                "model_component": raw["model"],
                "archived_delivery": receipt(path),
            }
            paths[name] = dest
    identity = {
        "recording_id": recording["recording_id"],
        "timeline_revision": recording["timeline_revision"],
        "source_audio_sha256": source_hash,
    }
    layer_path = stem_dir / "instrument-map.json"
    layers = measure_layers(Path(recording["audio_path"]), paths, recording["timeline"])
    write(
        layer_path,
        {
            **identity,
            **layers,
            "review": "not_reviewed",
            "coordinate_system": "prepared-audio-seconds",
            "measurement_basis": "archived delivered FLAC; recorded gain retained",
        },
    )
    composite = {
        "components": components,
        "sources": {
            name: {"sha256": value["sha256"], "model_component": value["model_component"]}
            for name, value in stems.items()
        },
    }
    model_hash = hashlib.sha256(json.dumps(composite, sort_keys=True).encode()).hexdigest()
    stem_manifest = stem_dir / "manifest.json"
    write(
        stem_manifest,
        {
            "schema_version": 1,
            **identity,
            **clock,
            "model": {
                "id": "archived-local-stem-delivery-reuse",
                "runner": "none",
                "sha256": model_hash,
                "hash_basis": "composite original model and delivery receipts",
                "components": components,
                "source_provenance": provenance,
            },
            "stems": stems,
            "layer_map": {"path": layer_path.name, "sha256": digest(layer_path)},
        },
    )
    inspect_stems(stem_manifest, manifest)
    print(stem_manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--bpm", type=float, help="Independently confirmed tempo")
    args = parser.parse_args()
    stage(args.archive, args.audio, args.output, args.title, args.version, args.url, args.bpm)


if __name__ == "__main__":
    main()
