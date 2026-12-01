"""Run local separation for a verified recording-timeline bundle."""

import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import soundfile as sf

from .demucs import DemucsSeparator, torch_home
from .layers import measure_layers
from .registry import PACKAGED_REGISTRY, read_models
from .runtime import RESOURCES, assets_root, module_command
from .separation_model_worker import file_sha256, model_sha256
from .separation_orchestrator import (
    STEM_ALIASES,
    export_stem,
    model_missing,
    process_environment,
    save,
)

GUITAR_MODEL = "lead-rhythm-listra92"
GUITAR_TARGETS = ("lead-guitar", "rhythm-guitar")

DEMUCS_MODELS = {
    "htdemucs": "955717e8-8726e21a.th",
    "htdemucs_6s": "5c90dfd2-34c22ccb.th",
}


def _extract(
    source: Path, work: Path, model_id: str, targets: list[str], source_sha256: str
) -> tuple[dict[str, Path], dict[str, Any]]:
    if model_id in DEMUCS_MODELS:
        supported = {"vocals", "bass", "drums", "other"}
        if model_id == "htdemucs_6s":
            supported.update(("guitar", "piano"))
        if not set(targets) <= supported:
            raise ValueError("Unsupported targets for the selected Demucs model")
        checkpoint = torch_home() / "hub/checkpoints" / DEMUCS_MODELS[model_id]
        if not checkpoint.is_file():
            raise ValueError(f"Missing Demucs checkpoint: {checkpoint}")
        digest = file_sha256(checkpoint)
        files = {
            track.name: track.path for track in DemucsSeparator(model_id).extract(source, work)
        }
        if file_sha256(checkpoint) != digest:
            raise RuntimeError("Demucs checkpoint changed during separation")
        return {name: files[name] for name in targets if name in files}, {
            "id": model_id,
            "runner": "demucs",
            "sha256": digest,
        }
    registry = PACKAGED_REGISTRY
    worker_targets = targets
    if model_id == GUITAR_MODEL:
        if not set(targets) <= set(GUITAR_TARGETS):
            raise ValueError("Select lead-guitar or rhythm-guitar for the guitar stem model")
        registry = RESOURCES / "guitar-models.json"
        worker_targets = ["Lead"]
    model = next((item for item in read_models(registry) if item["id"] == model_id), None)
    if model is None:
        raise ValueError(f"Unknown local model: {model_id}")
    if not set(worker_targets) <= set(model["targets"]) - set(
        model.get("excluded_output_stems", [])
    ):
        raise ValueError("Unsupported targets for the selected local model")
    python = assets_root() / "environments" / model["environment"] / "bin/python"
    missing = model_missing(model)
    if not python.is_file():
        missing.append(str(python))
    if missing:
        raise ValueError(f"Missing model or runtime files: {', '.join(missing)}")
    for asset in model["assets"]:
        if asset.get("sha256") and file_sha256(Path(asset["path"])) != asset["sha256"]:
            raise ValueError(f"Model asset does not match the recorded hash: {asset['path']}")
    digest = model_sha256(model)
    job = {
        "input": str(source),
        "input_sha256": source_sha256,
        "model_sha256": digest,
        "output": str(work),
        "model": model,
        "targets": worker_targets,
        "selected_outputs": worker_targets,
        "strict_targets": True,
    }
    job_path = work / "job.json"
    save(job_path, job)
    with (work / "worker.log").open("a") as log:
        completed = subprocess.run(
            [
                *module_command(python, "separation_model_worker", isolated=True, unbuffered=True),
                "--job",
                str(job_path),
            ],
            env=process_environment(),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode:
        with (work / "worker.log").open("rb") as log:
            log.seek(max(0, (work / "worker.log").stat().st_size - 4096))
            details = log.read().decode(errors="replace").strip().splitlines()
        reason = details[-1] if details else "no worker output"
        raise RuntimeError(f"Local worker exited {completed.returncode}: {reason}")
    evidence = {"id": model_id, "runner": model["runner"], "sha256": digest}
    if model_id == GUITAR_MODEL:
        evidence["input_role"] = model["input_role"]
        return _guitar_outputs(source, work, targets), evidence
    return {p.stem: p for p in work.glob("*.wav") if p.stem in targets}, evidence


def _guitar_outputs(source: Path, work: Path, targets: list[str]) -> dict[str, Path]:
    lead = work / "Lead.wav"
    files = {"lead-guitar": lead}
    if "rhythm-guitar" in targets:
        guitar, rate = sf.read(source, dtype="float32", always_2d=True)
        prediction, predicted_rate = sf.read(lead, dtype="float32", always_2d=True)
        if predicted_rate != rate or guitar.shape != prediction.shape:
            raise RuntimeError("Guitar lead output does not match the input sample clock")
        if not np.isfinite(prediction).all():
            raise RuntimeError("Guitar lead output contains non-finite samples")
        rhythm = work / "rhythm-guitar.wav"
        sf.write(rhythm, guitar - prediction, rate, subtype="FLOAT")
        files["rhythm-guitar"] = rhythm
    return {name: files[name] for name in targets}


def separate_bundle(
    record: dict[str, Any], output: Path, model_id: str, targets: list[str]
) -> dict[str, Any]:
    if (
        not targets
        or len(set(targets)) != len(targets)
        or any(not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) for name in targets)
    ):
        raise ValueError("Supply unique, lowercase model output names")
    labels = {name: STEM_ALIASES.get(name, name).replace("_", "-") for name in targets}
    if len(set(labels.values())) != len(labels):
        raise ValueError("Selected targets map to duplicate layer names")
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        manifest = _build_bundle(record, staging, model_id, targets, labels)
        staging.rename(output)
    return manifest


def _build_bundle(
    record: dict[str, Any], output: Path, model_id: str, targets: list[str], labels: dict[str, str]
) -> dict[str, Any]:
    work = output / "local-worker"
    work.mkdir()
    source = Path(record["audio_path"])
    source_info = sf.info(source)
    source_sha256 = record["audio"]["sha256"]
    files, model = _extract(source, work, model_id, targets, source_sha256)
    if set(files) != set(targets):
        raise RuntimeError(
            f"Missing requested stems: {', '.join(sorted(set(targets) - files.keys()))}"
        )

    stems: dict[str, Any] = {}
    paths: dict[str, Path] = {}
    stem_dir = output / "stems"
    stem_dir.mkdir()
    for name in targets:
        raw = files[name]
        info = sf.info(raw)
        if (info.frames, info.samplerate, info.channels) != (
            source_info.frames,
            source_info.samplerate,
            source_info.channels,
        ):
            raise RuntimeError(f"Model output does not match the reference sample clock: {name}")
        verified = export_stem({"selected_outputs": targets}, raw, source_info)
        label = labels[name]
        path = stem_dir / (label + ".flac")
        shutil.copyfile(verified["flac"], path)
        paths[label] = raw
        model_output = name
        if model_id == GUITAR_MODEL:
            model_output = "Lead" if name == "lead-guitar" else "input-minus-lead"
        stems[label] = {
            "path": path.relative_to(output).as_posix(),
            "sha256": verified["flac_sha256"],
            "model_output": model_output,
            "listening_gain": verified["listening_gain"],
        }
    identity = {
        "recording_id": record["recording_id"],
        "timeline_revision": record["timeline_revision"],
        "source_audio_sha256": source_sha256,
    }
    layer_map = output / "instrument-map.json"
    save(
        layer_map,
        {
            **identity,
            "review": "not_reviewed",
            "coordinate_system": "prepared-audio-seconds",
            **measure_layers(source, paths, record["timeline"]),
        },
    )
    if file_sha256(source) != source_sha256:
        raise RuntimeError("Reference audio changed during separation")
    manifest = {
        "schema_version": 1,
        **identity,
        "sample_rate": source_info.samplerate,
        "channels": source_info.channels,
        "frames": source_info.frames,
        "model": model,
        "stems": stems,
        "layer_map": {"path": layer_map.name, "sha256": file_sha256(layer_map)},
    }
    (work / "job.json").unlink(missing_ok=True)
    save(output / "manifest.json", manifest)
    return manifest
