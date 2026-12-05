"""Persist a measured Logic take with full stereo and verified QC readbacks."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard.io import AudioFile

from quad_cortex.reamp_dataset import DIGITAL_ROUTE, AudioAsset, ReampDataset, sha256
from research.qc_reamp_metrics import compare, harmonics

LATENCY = 296


def same_parameters(a: dict[str, str], b: dict[str, str]) -> bool:
    if a.keys() != b.keys():
        return False
    for key, left in a.items():
        right = b[key]
        try:
            if not math.isclose(float(left), float(right), abs_tol=.00005, rel_tol=0):
                return False
        except ValueError:
            if left != right:
                return False
    return True


def register(
    root: Path, setting: str, take: dict[str, Any],
    before: list[dict[str, Any]], after: list[dict[str, Any]],
    *, catalog_names: list[str] | None = None, catalog_plugin: str | None = None,
) -> list[str]:
    manifest = root / "manifest.json"
    data = json.loads(manifest.read_text())
    if data.get("measurement_route") != DIGITAL_ROUTE:
        raise ValueError("Use a separate digital dataset")
    if len(before) != len(after) or not before:
        raise ValueError("Incomplete ordered block readback")
    for a, b in zip(before, after, strict=True):
        if (a["name"] != b["name"] or a["cell"] != b["cell"]
            or not same_parameters(a["parameters"], b["parameters"])
            or any(a[k] != b[k] for k in ("slot", "route", "master", "cortex_control_version"))):
            raise ValueError("QC reamp block readback changed")
        if a["slot"] != "9A" or a["route"] != DIGITAL_ROUTE or a["master"] != 50:
            raise ValueError("Unexpected digital capture slot, route, or master")
    recorded = Path(take["path"])
    if sha256(recorded) != take["sha256"]:
        raise ValueError("Logic take changed")
    with AudioFile(str(recorded)) as stream:
        if stream.num_channels != 2 or stream.samplerate != 48000:
            raise ValueError("Expected captured stereo 48 kHz")
        stereo = np.asarray(stream.read(stream.frames), dtype=np.float32)
    if not np.isfinite(stereo).all() or float(np.max(np.abs(stereo))) >= .999:
        raise ValueError("Clipped or invalid raw capture")
    raw = root / "raw" / f"{setting}.wav"
    if raw.exists():
        raise FileExistsError(raw)
    shutil.copy2(recorded, raw)
    if sha256(raw) != take["sha256"]:
        raise ValueError("Raw stereo copy changed")
    names = [b["name"] for b in before] if catalog_names is None else catalog_names
    if len(names) != len(before) or not all(names):
        raise ValueError("Incomplete catalog identity")
    blocks = [dict(name=name, parameters=b["parameters"]) for name, b in zip(
        names, before, strict=True
    )]
    rows = []
    for key, source in data["inputs"].items():
        if source["logic_source_sha256"] != take["source_sha256"]:
            raise ValueError("Input source identity mismatch")
        start, count = source["logic_start_frame"], source["frames"]
        if stereo.shape[1] < start + count:
            raise ValueError("Incomplete capture")
        pair = stereo[:, start:start + count]
        reduction = "identical_left" if np.array_equal(pair[0], pair[1]) else "mean"
        wave = pair[:1] if reduction == "identical_left" else np.mean(
            pair, axis=0, keepdims=True, dtype=np.float32
        )
        if float(np.max(np.abs(wave))) < 1e-6:
            raise ValueError(f"Silent captured stimulus: {key}")
        row_id = f"{setting}-{key}"
        output = root / "renders" / f"{row_id}.wav"
        path = root / "receipts" / f"{row_id}.json"
        if output.exists() or path.exists():
            raise FileExistsError(row_id)
        with AudioFile(str(output), "w", 48000, 1, bit_depth=32) as stream:
            stream.write(wave)
        receipt = dict(
            slot="9A", blocks=blocks, firmware="4.1.1", cortex_control_version="4.1.0",
            master=50, route=DIGITAL_ROUTE, raw_stereo=str(raw.relative_to(root)),
            raw_stereo_sha256=take["sha256"], crop_start_frame=start,
            channel_reduction=reduction, latency_frames=LATENCY, before=before, after=after,
            source_sha256=take["source_sha256"], duration_frames=count,
            source_input_sha256=source["sha256"],
        )
        if catalog_plugin is not None:
            receipt["catalog_plugin"] = catalog_plugin
        path.write_text(json.dumps(receipt, indent=2) + "\n")
        capture = {k: v for k, v in receipt.items() if k not in ("blocks", "slot")}
        capture.update(readback_verified=True, readback_receipt=str(path.relative_to(root)),
                       readback_receipt_sha256=sha256(path))
        rows.append(dict(id=row_id, kind="verified_reamp", slot="9A", blocks=blocks,
                         input_id=key, audio=dict(path=str(output.relative_to(root)),
                                                 sha256=sha256(output), frames=count,
                                                 sample_rate=48000, channels=1), capture=capture))
    data["renders"].extend(rows)
    pending = root / ".manifest.pending.json"
    if pending.exists():
        raise FileExistsError(pending)
    pending.write_text(json.dumps(data, indent=2) + "\n")
    dataset = ReampDataset(pending)
    for row in rows:
        dataset.read(row["id"])
    pending.replace(manifest)
    return [str(row["id"]) for row in rows]


def score(root: Path, setting: str, au_dir: Path, au_latency: int, *,
          destination: Path | None = None) -> dict[str, Any]:
    dataset = ReampDataset(root / "manifest.json")
    result: dict[str, Any] = {}
    qc_latencies = {}
    latency_sources = {}
    for key, asset in dataset.inputs.items():
        row_id = f"{setting}-{key}"
        row = dataset.renders[row_id]
        if row.input_id != key:
            raise ValueError("QC input identity mismatch")
        qc = dataset.read(row_id).flatten().astype(np.float64)
        qc_latency = row.capture["latency_frames"]
        qc_latencies[key] = qc_latency
        latency_sources[key] = row.capture["latency_source"]
        path = au_dir / f"{key}-au.wav"
        receipt = json.loads(path.with_suffix(".json").read_text())
        if (receipt["request"]["input_id"] != key
            or receipt["request"]["input_sha256"] != asset.sha256
            or type(receipt["audio_frames"]) is not int
            or receipt["audio_frames"] != asset.frames):
            raise ValueError("AU render receipt input or frame count mismatch")
        au = AudioAsset(path, receipt["audio_sha256"], asset.frames).read().flatten().astype(
            np.float64
        )
        if not np.isfinite(au).all() or np.max(np.abs(au)) >= .999 or np.max(np.abs(au)) < 1e-6:
            raise ValueError("Invalid, clipped, or silent AU capture")
        if key.startswith("harmonic"):
            probe = []
            for index, level in enumerate((-50, -40, -30, -20)):
                start = round((.25 + 1.25 * index + .1) * 48000)
                end = start + 38400
                q = harmonics(qc[start + qc_latency:end + qc_latency])
                a = harmonics(au[start + au_latency:end + au_latency])
                probe.append(dict(input_peak_dbfs=level, qc=q, au=a,
                                  difference={k: q[k]-a[k] for k in q}))
            result[key] = probe
        else:
            result[key] = compare(qc, au, qc_latency - au_latency)
    result["timing_calibration"] = dataset.timing_calibration
    result["latency"] = dict(qc_frames_by_input=qc_latencies,
                             qc_source_by_input=latency_sources,
                             au_frames=au_latency, au_source="supplied_au_bypass_calibration")
    output = destination if destination is not None else au_dir / "comparison.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result
