"""Render a labeled MiniFreak retrieval benchmark outside the repository."""

import argparse
import hashlib
import json
import random
import struct
from pathlib import Path
from typing import Any

import numpy as np

from minifreak_lab._file_hash import sha
from minifreak_lab.match_render import (
    MiniFreakRenderer,
    PatchInspection,
    RenderConfig,
    write_raw_wav,
)
from minifreak_lab.matcher import _factory_candidates
from minifreak_lab.presets import catalog, parameter_definitions


def _vlq(value: int) -> bytes:
    result = [value & 127]
    while value > 127:
        value >>= 7
        result.insert(0, (value & 127) | 128)
    return bytes(result)


def performance(path: Path) -> None:
    """Two registers, short and long gates, a chord and measured silent tail."""
    events: list[tuple[int, bytes]] = []
    for start, stop, notes in (
        (48, 240, [48]),
        (336, 768, [60]),
        (864, 2112, [64, 67, 72]),
    ):
        for note in notes:
            events.extend(((start, bytes((144, note, 92))), (stop, bytes((128, note, 0)))))
    track = bytearray()
    previous = 0
    for tick, message in sorted(events):
        track.extend(_vlq(tick - previous) + message)
        previous = tick
    track.extend(b"\x00\xff\x2f\x00")
    path.write_bytes(
        b"MThd"
        + struct.pack(">IHHH", 6, 0, 1, 480)
        + b"MTrk"
        + struct.pack(">I", len(track))
        + track
    )


def labeled_category(row: dict[str, Any]) -> str:
    mapping = {
        "Bass": "bass",
        "Brass & Winds": "brass",
        "Electric Piano": "ep",
        "Lead": "lead",
        "Organ": "organ",
        "Pad": "pad",
        "Strings": "strings",
    }
    if "Plucked" in (row["subtype"] or ""):
        return "pluck"
    return mapping.get(row["category"], "other")


def random_edits(info: PatchInspection, seed: int, complex_edit: bool) -> dict[str, float]:
    rng = random.Random(seed)
    controls: list[str] = [
        name
        for name in (
            "Vcf_Cutoff",
            "Vcf_Resonance",
            "Env_Attack",
            "Env_Decay",
            "Env_Sustain",
            "Env_Release",
            "Vcf_EnvAmount",
            "LFO1_Rate",
            "LFO2_Rate",
        )
        if name in info.parameters
    ]
    controls.extend(
        knob.name
        for slot in info.fx_slots
        if slot.enabled
        for knob in (slot.wet, slot.time)
        if knob is not None
    )
    edits: dict[str, float] = {}
    for name in rng.sample(
        list(dict.fromkeys(controls)), min(len(controls), 3 if complex_edit else 1)
    ):
        current = info.raw_values[name]
        sign = rng.choice((-1, 1)) if 0.2 < current < 0.8 else (1 if current <= 0.2 else -1)
        edits[name] = round(min(1, max(0, current + sign * rng.uniform(0.085, 0.24))), 6)
    if complex_edit and seed % 3 == 0:
        active = [slot for slot in info.oscillators if slot.path_active]
        if active:
            slot = rng.choice(active)
            choices = [e for e in slot.engines if e.role == "source" and e.id != slot.engine.id]
            if choices:
                edits[slot.type_key] = rng.choice(choices).value
    if complex_edit and seed % 3 == 1 and "Vcf_Type" in info.raw_values:
        choices_count = len(parameter_definitions()["Vcf_Type"]["items"])
        legal = [i / (choices_count - 1) for i in range(choices_count)]
        alternatives = [v for v in legal if abs(v - info.raw_values["Vcf_Type"]) > 0.0002]
        if alternatives:
            edits["Vcf_Type"] = rng.choice(alternatives)
    return edits


def build(
    root: Path, *, factory_paths: list[Path] | None = None, fixed_split: str | None = None
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    midi = root / "performance.mid"
    if not midi.exists():
        performance(midi)
    metadata = {Path(row["file_path"]): row for row in catalog()}
    paths = _factory_candidates((), None) if factory_paths is None else factory_paths
    # One fixed stratified split of source patch identities, not individual renders.
    groups: dict[str, list[Path]] = {}
    for path in paths:
        groups.setdefault(labeled_category(metadata[path]), []).append(path)
    split = {
        path: ("tune" if i % 2 == 0 else "test")
        for group in groups.values()
        for i, path in enumerate(
            sorted(group, key=lambda p: hashlib.sha256(str(p).encode()).digest())
        )
    }
    if fixed_split is not None:
        if fixed_split not in {"tune", "test"}:
            raise ValueError("Unknown dataset split")
        split = dict.fromkeys(paths, fixed_split)
    config = RenderConfig(tail_seconds=0.85)
    renderer = MiniFreakRenderer(midi_path=midi, config=config)
    identity = {
        "plugin": renderer.plugin_identity,
        "midi_sha256": sha(midi),
        "tail_seconds": config.tail_seconds,
        "source_paths": [str(path) for path in paths],
        "split": {str(path): value for path, value in split.items()},
    }
    dataset = root / "dataset.json"
    if dataset.exists():
        if json.loads(dataset.read_text()) != identity:
            raise ValueError("Dataset identity changed; use a new output directory")
    else:
        dataset.write_text(json.dumps(identity, indent=2))
    for index, path in enumerate(paths):
        directory = root / f"{index:02}"
        directory.mkdir(exist_ok=True)
        manifest = directory / "item.json"
        if manifest.exists():
            continue
        if any(directory.iterdir()):
            raise ValueError(f"Incomplete take directory: {directory}; use a fresh output root")
        record: dict[str, Any] = {
            "source": str(path),
            "source_sha256": sha(path),
            "name": metadata[path]["name"],
            "label": labeled_category(metadata[path]),
            "category": metadata[path]["category"],
            "factory_comment": metadata[path]["comment"],
            "split": split[path],
            "takes": {},
        }
        try:
            info = renderer.inspect(path)
            if info.external_input:
                raise ValueError(f"Requires external input: {info.external_input}")
            for kind, edits in (
                ("factory", {}),
                ("repeat", {}),
                ("single", random_edits(info, 9173 + index, False)),
                ("complex", random_edits(info, 13271 + index, True)),
            ):
                try:
                    result = renderer.render_candidate(path, edits=edits)
                    if np.max(np.abs(result.audio)) >= 1 - 1 / 32768:
                        raise ValueError("Clipping or full scale")
                    wav, preset = directory / f"{kind}.wav", directory / f"{kind}.vstpreset"
                    write_raw_wav(wav, result.audio, result.sample_rate)
                    preset.write_bytes(result.preset_state)
                    record["takes"][kind] = {
                        "edits": edits,
                        "readback": result.raw_readback,
                        "wav_sha256": sha(wav),
                        "preset_sha256": sha(preset),
                    }
                except (RuntimeError, ValueError, OSError) as exc:
                    record["takes"][kind] = {"error": str(exc), "edits": edits}
        except (RuntimeError, ValueError, OSError) as exc:
            record["error"] = str(exc)
        manifest.write_text(json.dumps(record, indent=2))
        print(
            index,
            record["name"],
            split[path],
            [(k, "error" not in v) for k, v in record["takes"].items()],
            flush=True,
        )


def modulation_probes(root: Path) -> None:
    """Add separate LFO routing takes to an existing complete fresh dataset."""
    dataset = json.loads((root / "dataset.json").read_text())
    paths = sorted(root.glob("*/item.json"))
    if len(paths) != len(dataset["source_paths"]):
        raise ValueError("Complete the fresh render dataset before adding modulation probes")
    config = RenderConfig(tail_seconds=dataset["tail_seconds"])
    renderer = MiniFreakRenderer(midi_path=root / "performance.mid", config=config)
    if renderer.plugin_identity != dataset["plugin"]:
        raise ValueError("Plugin identity changed; do not mix datasets")
    definitions = parameter_definitions()
    # Installed V5 UI matrix rows 3/4 are LFO 1/2; columns 2/3/4 are
    # Osc1 Wave, Osc1 Timbre, and Cutoff. The VST parameter labels confirm
    # each fixed matrix coordinate. The .5 normalized amount is zero.
    destinations = ("Osc1 Wave", "Osc1 Timbre", "Cutoff")
    groups: dict[tuple[str, str], tuple[Path, dict[str, Any]]] = {}
    for path in paths:
        item = json.loads(path.read_text())
        if item["label"] not in {"bass", "lead", "pad", "strings"}:
            continue
        factory = item["takes"].get("factory", {})
        if not factory or "error" in factory:
            continue
        groups.setdefault((item["split"], item["label"]), (path.parent, item))
    for directory, item in groups.values():
        receipt = directory / "modulation.json"
        if receipt.exists():
            continue
        rng = random.Random(20041 + int(directory.name))
        raw = item["takes"]["factory"]["readback"]
        sources = [
            slot
            for slot in (1, 2)
            if raw.get(f"LFO{slot}_SyncEn") == 0.0 and f"LFO{slot}_Rate" in raw
        ]
        record: dict[str, Any] = {"source_sha256": item["takes"]["factory"]["preset_sha256"]}
        if not sources:
            record["error"] = "No free-running LFO in selected factory patch"
            receipt.write_text(json.dumps(record, indent=2))
            continue
        slot = rng.choice(sources)
        column = rng.randrange(1, 4)
        row = slot + 1
        key = f"Mx_Dot_{row * 4 + column}"
        if definitions[key]["label"] != f"Mod {row + 1}:{column + 1}":
            raise ValueError(f"Matrix coordinate definition changed: {key}")
        existing = raw[key]
        amount = 0.75 if existing < 0.6 else 0.25
        rate = round(rng.uniform(0.3, 0.65), 6)
        edits = {key: amount, f"LFO{slot}_Rate": rate}
        record.update(edits=edits, destination=destinations[column - 1], lfo=slot)
        try:
            target = directory / "factory.vstpreset"
            if sha(target) != record["source_sha256"]:
                raise ValueError("Factory preset hash changed")
            result = renderer.render_candidate(target, edits=edits)
            if np.max(np.abs(result.audio)) >= 1 - 1 / 32768:
                raise ValueError("Clipping or full scale")
            wav, preset = directory / "modulation.wav", directory / "modulation.vstpreset"
            write_raw_wav(wav, result.audio, result.sample_rate)
            with preset.open("xb") as handle:
                handle.write(result.preset_state)
            record.update(
                wav_sha256=sha(wav), preset_sha256=sha(preset), readback=result.raw_readback
            )
        except (RuntimeError, ValueError, OSError) as exc:
            record["error"] = str(exc)
        receipt.write_text(json.dumps(record, indent=2))
        print(directory.name, item["name"], record.get("error", "complete"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--modulation", action="store_true")
    args = parser.parse_args()
    if args.modulation:
        modulation_probes(args.output)
    else:
        build(args.output)
