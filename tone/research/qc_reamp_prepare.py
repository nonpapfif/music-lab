"""Prepare an immutable QC measurement plan and preserve historical scene evidence."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard.io import AudioFile

from quad_cortex.qc_catalog import load_catalog
from quad_cortex.reamp_dataset import SAMPLE_RATE, ReampDataset, sha256

NEUTRAL = "212 Zila Fatboy V30 '02"
# Cab pairings are proposals except the Bank 7 handoff pairings; verify each exact model on QC.
STOCK = (
    ("US TWN Normal", "212 US TWN C12Q 00s"),
    ("Brit 2203", NEUTRAL),
    ("CA Duo Ch3 Vintage", NEUTRAL),
    ("UK C15 TopBoost", "110 US PRN Gold G10"),
    ("Brit 900 Lead", "412 Brit 60A G75 80s"),
    ("Bogna Vishnu 20th Clean", "412 Brit 60A G75 80s"),
    ("Rols Jazz CH120", "212 Rols Jazz ’87"),
    ("UK C30 TopBoost", "212 UK C30 GB ’69"),
    ("US DLX 65 Reissue", "112 US DLX Black C12K 00s"),
    ("US Prince", "110 US PRN Gold G10"),
    ("US SPR Normal", "212 US TWN C12Q 00s"),
    ("US Tweed Basslad Normal", "410 US Basslad PR10"),
    ("Brit Plexi 100 Bright", "412 Brit 60B GB ’71"),
    ("Brit TM45 Bright", "412 Brit 60B GB ’71"),
    ("Matchmore D30 Ch1", "Match D30 Sig A"),
    ("Dumbbell ODS", "212 Too Rock EV"),
    ("CA Duo Ch3 Modern", "412 CA Trad A V30 ’92"),
    ("Solo 100 Lead", "412 Zila Cust V30 ’12 V2"),
    ("Freeman 100 Rhythm", "412 Brit 60B V30 ’95"),
    ("Bogna Uber Lead", "412 Bogna Uber V30 00s"),
)
PORTS = {
    "Archetype: Nolly X": (
        ("Nolly Clean", "Clean"), ("Nolly Crunch", "Crunch"),
        ("Nolly Rhythm", "Rhythm"), ("Nolly Lead", "Lead"),
    ),
    "Archetype: Cory Wong X": (
        ("Cory Wong D.I. Funk Console", "Funk"), ("Cory Wong The Clean Machine", "Clean"),
        ("Cory Wong The Amp Snob", "Snob"),
    ),
    "Archetype: Tim Henson X": (
        ("Acoustic Amp", "Roses"), ("Crunch Amp Ch1", "Cherubs"),
        ("Crunch Amp Ch2", "Cherubs"), ("Lead Amp", "Pink"),
    ),
    "Archetype: John Mayer X": (
        ("Smooth Operator", None), ("Headroom Hero", None),
        ("Signature 83", None), ("Three-In-One", None),
    ),
}
GRID = (
    {"id": "low", "drive_axis": 2.0, "bass": 5.0, "treble": 5.0},
    {"id": "mid", "drive_axis": 5.0, "bass": 5.0, "treble": 5.0},
    {"id": "high", "drive_axis": 8.0, "bass": 5.0, "treble": 5.0},
    {"id": "dark", "drive_axis": 5.0, "bass": 7.0, "treble": 3.0},
    {"id": "bright", "drive_axis": 5.0, "bass": 3.0, "treble": 7.0},
)


def plan() -> dict[str, Any]:
    catalog = {(row["name"], row["category"], row["required_plugin"])
               for row in load_catalog() if row["kind"] == "device"}
    for amp, usual in STOCK:
        if (amp, "Guitar amps", None) not in catalog:
            raise ValueError(f"Unknown stock amp: {amp}")
        for cabinet in (NEUTRAL, usual):
            if (cabinet, "Guitar cabinets", None) not in catalog:
                raise ValueError(f"Unknown stock cab: {cabinet}")
    stock = [
        dict(amp=amp, cabs=list(dict.fromkeys((NEUTRAL, usual))), bank7=i < 8)
        for i, (amp, usual) in enumerate(STOCK)
    ]
    # Plugin catalog kinds vary; compare explicit names and required licenses.
    all_rows = load_catalog()
    ports = []
    for plugin, pairs in PORTS.items():
        for amp, au_mode in pairs:
            if not any(row["name"] == amp and row["category"] == "Guitar amps"
                       and row["required_plugin"] == plugin for row in all_rows):
                raise ValueError(f"Unknown plugin amp: {plugin} / {amp}")
            ports.append(dict(plugin=plugin, amp=amp, au_mode_candidate=au_mode))
    return {
        "status": "planned_not_measured",
        "stock": stock,
        "ported_amps": ports,
        "grid": GRID,
        "pickups": ["P1", "P3"],
        "window_proposal": {"start_seconds": 8, "duration_seconds": 8},
        "sine_probe": {"hz": 110, "peak_dbfs": [-50, -40, -30, -20],
                       "duration_seconds_per_level": 1.0},
        "method": [
            "Verify empty safe slot and master 50 before any playback.",
            "Identify actual displayed drive, tone and cab controls; no inferred readbacks.",
            "Use one cab when neutral and usual are the same; keep a neutral-cab repeat.",
            "Record a bypass loopback and check latency, gain, clipping and repeated drift.",
            "Equivalence: isolate amp first with both cabs off; only add matched verified cabs.",
            "AU mode names are candidate associations; verify channel and all parameters.",
            "Compare guitar spectral envelope/dynamics after latency and level matching.",
            "Compare harmonic ratios on steady-state sine segments before level matching.",
            "If a dial is absent, record that fact rather than silently substituting another.",
        ],
    }


def asset(root: Path, path: Path) -> dict[str, Any]:
    with AudioFile(str(path)) as audio:
        if audio.samplerate != SAMPLE_RATE or audio.num_channels != 1:
            raise ValueError(f"Unexpected input format: {path}")
        frames = audio.frames
    return dict(path=str(path.relative_to(root)), sha256=sha256(path),
                sample_rate=SAMPLE_RATE, channels=1, frames=frames)


def add_probes(root: Path, inputs: dict[str, Any]) -> None:
    start, duration, pad = 8 * SAMPLE_RATE, 8 * SAMPLE_RATE, SAMPLE_RATE // 4
    for pickup in ("P1", "P3"):
        path = root / inputs[pickup]["path"]
        with AudioFile(str(path)) as stream:
            stream.seek(start)
            samples = stream.read(duration)
        output = root / "inputs" / f"{pickup}-8s.wav"
        with AudioFile(str(output), "w", SAMPLE_RATE, 1, bit_depth=32) as stream:
            stream.write(np.pad(samples, ((0, 0), (pad, pad))))
        inputs[f"{pickup}-8s"] = dict(asset(root, output),
                                     original_sha256=inputs[pickup]["sha256"],
                                     start_frame=start, excerpt_frames=duration,
                                     pad_frames=pad, sample_gain=1.0)
    # Broadband bypass marker and separate, steady-state THD tones stay below the P1 peak.
    marker = np.random.default_rng(61203).uniform(-.018, .018, SAMPLE_RATE).astype(np.float32)
    sine = np.sin(2*np.pi*110*np.arange(SAMPLE_RATE)/SAMPLE_RATE)
    fade = np.ones(SAMPLE_RATE)
    edge = SAMPLE_RATE//20
    fade[:edge] = np.linspace(0, 1, edge)
    fade[-edge:] = np.linspace(1, 0, edge)
    signal = np.concatenate([np.r_[sine*fade*10**(level/20), np.zeros(pad)]
                             for level in (-50, -40, -30, -20)])
    for name, samples in (("loopback-marker", marker), ("harmonic-probe", signal)):
        output = root / "inputs" / f"{name}.wav"
        with AudioFile(str(output), "w", SAMPLE_RATE, 1, bit_depth=32) as stream:
            stream.write(np.pad(samples, (pad, pad)).astype(np.float32)[None, :])
        inputs[name] = dict(asset(root, output), generated=True)


def prepare(root: Path, di: Path, historical: Path) -> None:
    report = plan()
    plan_path = root / "plan.json"
    fresh = root / "dataset-v1"
    legacy = root / "historical-v1"
    for target_path in (fresh, legacy, plan_path):
        if target_path.exists():
            raise FileExistsError(target_path)
    plan_path.write_text(json.dumps(report, indent=2))
    fresh.mkdir()
    legacy.mkdir()
    for target, positions in ((fresh, ("P1", "P2", "P3", "P4", "P5")), (legacy, ("P1",))):
        (target / "inputs").mkdir()
        (target / "audio").mkdir()
        inputs = {}
        for pickup in positions:
            paths = list(di.glob(f"{pickup} - *.wav"))
            if len(paths) != 1:
                raise ValueError(f"Expected exactly one original DI for {pickup}")
            source = paths[0]
            destination = target / "inputs" / source.name
            shutil.copyfile(source, destination)
            inputs[pickup] = dict(asset(target, destination), source_path=str(source))
            if inputs[pickup]["sha256"] != sha256(source):
                raise ValueError("DI copy failed checksum verification")
        if target == fresh:
            add_probes(target, inputs)
        rows: list[dict[str, Any]] = []
        if target == legacy:
            levels = historical / "scene-levels.csv"
            shutil.copyfile(levels, legacy / "scene-levels.csv")
            doc = historical.parent / "bank7-final-master-6songs-out3-mono-2026-11-28.md"
            shutil.copyfile(doc, legacy / doc.name)
            if (sha256(levels) != sha256(legacy / levels.name)
                or sha256(doc) != sha256(legacy / doc.name)):
                raise ValueError("Historical measurement documents failed copy checks")
            with levels.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    name = f"{row['slot']}-{row['scene']}"
                    source = historical / "captures" / f"{name}.wav"
                    destination = legacy / "audio" / source.name
                    shutil.copyfile(source, destination)
                    metadata = asset(legacy, destination)
                    if metadata["sha256"] != sha256(source):
                        raise ValueError("Historical copy failed checksum verification")
                    rows.append(dict(
                        id=name, kind="historical_scene", input_id="P1", audio=metadata,
                        blocks=[], slot=row["slot"],
                        capture=dict(readback_verified=False, split="test_only",
                                     source_path=str(source), scene=row["scene"], name=row["name"],
                                     master=50, route="Reported In 1 -> Out 3 -> M6 input 1",
                                     firmware="CorOS 4.1.x (historical report only)",
                                     latency_frames=None, levels=row,
                                     preset_document=doc.name,
                                     preset_document_sha256=sha256(doc),
                                     levels_sha256=sha256(levels))))
        manifest = target / "manifest.json"
        manifest.write_text(json.dumps(dict(schema_version=1, inputs=inputs, renders=rows),
                                       indent=2))
        dataset = ReampDataset(manifest)
        for entry in dataset.inputs.values():
            entry.read()
        for name in dataset.renders:
            dataset.read(name, allow_historical=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--di", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root, args.di, args.historical)


if __name__ == "__main__":
    main()
