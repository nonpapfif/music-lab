"""Rank measured QC capture rows without claiming that unrendered settings were synthesized."""

from __future__ import annotations

import importlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from guitar_fx import Audio
from guitar_tone_features import RATE, distance, profile
from guitar_tone_match import normalize, output_channels, read, sha
from quad_cortex.qc_catalog import load_catalog


def _capture_rows(manifest: Path, reference: Audio,
                  input_id: str | None) -> Iterator[tuple[dict[str, Any], Audio]]:
    data = json.loads(manifest.read_text())
    if data.get("schema_version") == 1:
        # The separately developed loader validates hash-checked readback, waveform identity,
        # exact block parameters and calibration. Never turn historical test scenes into lookup.
        if not any(r["kind"] == "verified_reamp" for r in data["renders"]):
            raise ValueError("No verified QC reamps; historical test scenes are excluded")
        try:
            module = importlib.import_module("quad_cortex.reamp_dataset")
        except ModuleNotFoundError as exc:
            if exc.name != "quad_cortex.reamp_dataset":
                raise
            raise RuntimeError(
                "Verified QC reamp loader is not installed in this checkout") from exc
        dataset = module.ReampDataset(manifest)
        candidates = [r for r in dataset.renders.values()
                      if r.kind == "verified_reamp" and r.blocks]
        inputs = {r.input_id for r in candidates}
        if input_id is None and len(inputs) != 1:
            raise ValueError("Select --qc-lookup-input for a specific verified DI")
        input_id = input_id or next(iter(inputs))
        if input_id not in inputs:
            raise ValueError(f"No verified reamps for DI {input_id}")
        for row in candidates:
            if row.input_id != input_id:
                continue
            audio = dataset.read(row.id)
            latency = row.capture["latency_frames"]
            start = max(0, latency) + RATE//4
            n = min(reference.shape[1], audio.shape[1]-start)
            if n < RATE:
                raise ValueError(f"Too short after latency adjustment: {row.id}")
            chain = [{"name": block.name, "parameters": dict(block.parameters)}
                     for block in row.blocks]
            context = dict(row.capture)
            if dataset.timing_calibration is not None:
                context["timing_calibration"] = dataset.timing_calibration
            yield {"device": chain[0]["name"], "settings": chain[0]["parameters"],
                   "ordered_blocks": chain, "path": str(row.audio.path),
                   "sha256": row.audio.sha256, "start_s": start/RATE, "duration_s": n/RATE,
                   "basis": "Verified QC reamp and readback; no knob interpolation",
                   "di": row.input_id, "render_id": row.id,
                   "input_sha256": dataset.inputs[row.input_id].sha256,
                   "capture_context": context}, audio[:, start:start+n]
        return
    if data.get("schema") != 1:
        raise ValueError("Expected QC capture manifest schema 1 or verified reamp schema_version 1")
    captures = data["captures"]
    if any(row.get("test_only") for row in captures):
        raise ValueError("Test-only capture cannot enter the lookup")
    if input_id is not None:
        captures = [row for row in captures if row.get("di") == input_id]
        if not captures:
            raise ValueError(f"No manual QC captures for DI {input_id}")
    for row in captures:
        path = Path(row["path"]).expanduser()
        if not path.is_absolute():
            path = manifest.parent/path
        start = float(row["start_s"])
        duration = float(row["duration_s"])
        if start < 0 or not 1 <= duration <= 20:
            raise ValueError(f"Invalid capture window: {path}")
        samples = read(path, start, duration)
        yield {"device": row["device"], "settings": row["settings"],
               "path": str(path), "sha256": sha(path), "start_s": start,
               "duration_s": samples.shape[1]/RATE,
               "basis": "User-supplied capture, readback provenance unverified",
               "di": row.get("di"), "capture_context": row.get("context")}, samples


def rank_captures(reference: Audio, manifest: Path, weights: tuple[float, ...],
                  limit: int = 5,
                  input_id: str | None = None) -> tuple[list[dict[str, Any]], Audio]:
    """Score actual captured audio at recorded settings, not sheet-based tone tags."""
    if limit < 1:
        raise ValueError("Limit must be positive")
    catalog = [r for r in load_catalog() if r["kind"] in ("device", "plugin")]
    known = {r["name"]: r for r in catalog}
    ambiguous = {r["name"] for r in catalog if r["required_plugin"] is None} & {
        r["name"] for r in catalog if r["required_plugin"] is not None}
    target = profile(reference)
    rankings: list[tuple[float, dict[str, Any]]] = []
    best_score = float("inf")
    best_audio: Audio | None = None
    for row, samples in _capture_rows(manifest, reference, input_id):
        block = row["device"]
        names = [x["name"] for x in row.get("ordered_blocks", [])] or [block]
        if any(name not in known for name in names):
            raise ValueError(f"Unknown QC catalog block in {names}")
        context = row.get("capture_context")
        plugin = context.get("catalog_plugin") if "render_id" in row and isinstance(
            context, dict
        ) else None
        device = known[block]
        if plugin is not None:
            matches = [r for r in catalog if r["name"] == block and r["required_plugin"] == plugin]
            if len(matches) != 1:
                raise ValueError(f"Unverified QC plugin identity: {block}, {plugin}")
            device = matches[0]
        required_plugin = None if plugin is None and block in ambiguous else device[
            "required_plugin"]
        audio = normalize(output_channels(samples, reference), .1)
        score = distance(target, profile(audio), weights)
        rankings.append((score, row | {"loss": score,
                                       "required_plugin": required_plugin}))
        if score < best_score:
            best_score, best_audio = score, audio
    if best_audio is None:
        raise ValueError("No QC capture rows")
    rankings.sort(key=lambda x: x[0])
    return [r[1] for r in rankings[:limit]], best_audio
