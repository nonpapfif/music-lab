"""Run local separation for a verified recording-timeline bundle."""

import hashlib
import json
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
LIVE_MODEL = "live-video-ensemble"
LIVE_AVERAGE_TARGETS = frozenset(("keys",))
LIVE_MEGA_TARGETS = frozenset(("piano", "synth"))
LIVE_SW_TARGETS = frozenset(("guitar", "vocals", "bass", "drums"))

DEMUCS_MODELS = {
    "htdemucs": "955717e8-8726e21a.th",
    "htdemucs_6s": "5c90dfd2-34c22ccb.th",
}


def _extract(
    source: Path, work: Path, model_id: str, targets: list[str], source_sha256: str
) -> tuple[dict[str, Path], dict[str, Any]]:
    if model_id == LIVE_MODEL:
        return _extract_live_profile(source, work, targets, source_sha256)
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
                *module_command(python, "separation_model_worker", unbuffered=True),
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


def _extract_live_profile(
    source: Path, work: Path, targets: list[str], source_sha256: str
) -> tuple[dict[str, Path], dict[str, Any]]:
    selected = set(targets)
    if not selected <= LIVE_AVERAGE_TARGETS | LIVE_MEGA_TARGETS | LIVE_SW_TARGETS:
        raise ValueError("Unsupported target for the live-video ensemble")
    if "keys" in selected and selected & {"piano", "synth"}:
        raise ValueError("Keys overlaps piano and synth; choose either grouped or individual keys")
    sw_targets = [
        "piano" if name == "keys" else name
        for name in targets
        if name in LIVE_AVERAGE_TARGETS | LIVE_SW_TARGETS
    ]
    mega_targets = [name for name in targets if name in LIVE_AVERAGE_TARGETS | LIVE_MEGA_TARGETS]
    paths: dict[str, dict[str, Path]] = {}
    components = {}
    for model_id, model_targets in (
        ("bs-roformer-sw-fixed-installed", sw_targets),
        ("mvsep-mega-53", mega_targets),
    ):
        if model_targets:
            staging = work / model_id
            staging.mkdir()
            files, evidence = _extract(source, staging, model_id, model_targets, source_sha256)
            if set(files) != set(model_targets):
                raise RuntimeError(f"Missing live-profile component outputs: {model_id}")
            paths[model_id] = files
            components[model_id] = evidence
    sw = paths.get("bs-roformer-sw-fixed-installed", {})
    mega = paths.get("mvsep-mega-53", {})
    source_info = sf.info(source)
    outputs = {}
    routes = {}
    for target in targets:
        if target in LIVE_AVERAGE_TARGETS:
            left, left_rate = sf.read(sw["piano"], dtype="float64", always_2d=True)
            right, right_rate = sf.read(mega[target], dtype="float64", always_2d=True)
            expected = (source_info.frames, source_info.channels)
            if (
                left_rate != source_info.samplerate
                or right_rate != source_info.samplerate
                or left.shape != expected
                or right.shape != expected
            ):
                raise RuntimeError(f"Live component sample clocks differ: {target}")
            if not np.isfinite(left).all() or not np.isfinite(right).all():
                raise RuntimeError(f"Live component contains non-finite samples: {target}")
            # The benchmark compares the existing delivered SW stem with raw Mega.
            # Apply the same peak headroom as SW's normal FLAC export before averaging.
            peak = float(np.max(np.abs(left)))
            sw_gain = min(1.0, 0.98 / peak) if peak else 1.0
            output = work / f"{target}.wav"
            sf.write(output, (left * sw_gain + right) / 2, left_rate, subtype="FLOAT")
            outputs[target] = output
            routes[target] = "sw-piano-delivery-gain-and-mega-keys-equal-average"
        elif target in LIVE_MEGA_TARGETS:
            outputs[target] = mega[target]
            routes[target] = "mega"
        else:
            outputs[target] = sw[target]
            routes[target] = "sw"
    identity = {"profile": LIVE_MODEL, "version": 1, "components": components, "routes": routes}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return outputs, {
        "id": LIVE_MODEL,
        "runner": "local-ensemble",
        "sha256": digest,
        **identity,
    }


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
