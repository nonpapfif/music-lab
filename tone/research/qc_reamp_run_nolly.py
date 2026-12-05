"""Run the five-point Nolly amp-only measurement grid using verified Logic takes."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from quad_cortex.reamp_dataset import ReampDataset
from research.qc_reamp_au import render
from research.qc_reamp_logic import record
from research.qc_reamp_logic_dataset import register, score

GRID = (
    ("low", 2., 5., 5.),
    ("mid", 5., 5., 5.),
    ("high", 8., 5., 5.),
    ("dark", 5., 7., 3.),
    ("bright", 5., 3., 7.),
    ("mid-repeat", 5., 5., 5.),
)
NOLLY = {
    "Nolly Clean": ("Clean", "clean_amp_", {"mid": "middle"}),
    "Nolly Crunch": ("Crunch", "crunch_amp_", {}),
    "Nolly Rhythm": ("Rhythm", "rhythm_amp_", {}),
    "Nolly Lead": ("Lead", "lead_amp_", {"mid": "middle"}),
}


def grid_call(root: Path, helper: Path, directory: Path, model: str,
              operation: str, fields: tuple[str, ...] = (), *, cell: int = 1,
              expected_blocks: int = 1, receipt: str | None = None) -> dict[str, Any]:
    prefix = directory / (receipt or f"qc-{operation}")
    result = subprocess.run(
        [str(helper), str(root / "qc.lock"), str(prefix), operation, model, str(cell),
         f"--blocks={expected_blocks}", *fields],
        capture_output=True, text=True, timeout=90, check=False,
    )
    prefix.with_suffix(".log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"QC {operation}: {result.stderr}")
    return dict(json.loads(prefix.with_suffix(".json").read_text()))


def au_request(model: str, parameters: dict[str, str], base: dict[str, Any]) -> dict[str, Any]:
    mode, prefix, aliases = NOLLY[model]
    settings = {k: v for k, v in base.items() if not k.startswith("crunch_amp_") or k.endswith(
        "_active"
    )}
    settings.update(input_gain=0., output_gain=0., transpose="0 st", amp_cab_linked=False,
                    active_amp_section=True, amp_type=mode)
    for name, raw in parameters.items():
        if name == "output":
            # AU position 50% is a nominal setting; QC output is in dB.
            settings[prefix + "output"] = 50.
        elif name == "bright":
            settings[prefix + "bright"] = raw == "On"
        else:
            settings[prefix + aliases.get(name, name)] = round(float(raw) * 10, 4)
    return settings


def run(root: Path, model: str, skip: set[str], *, select_first: bool = False) -> None:
    resume = root / "resume-20261205"
    helper = resume / "qc-reamp-grid"
    project = resume / "Logic QC Sweep2.logicx"
    source = json.loads((resume / "logic-sweep-stimulus.json").read_text())
    base = json.loads((root / "au-smoke-request.json").read_text())["settings"]
    au_keys = set(json.loads((root / "au-smoke.json").read_text())["readbacks"])
    dataset_root = root / "digital-v1"
    if select_first:
        selection = resume / "sweep" / (model.lower().replace(" ", "-") + "-selection")
        selection.mkdir(parents=True, exist_ok=False)
        grid_call(root, helper, selection, model, "select")
    for point, gain, bass, treble in GRID:
        if point in skip:
            continue
        setting = model.lower().replace(" ", "-") + "-" + point
        target = resume / "sweep" / setting
        target.mkdir(parents=True, exist_ok=False)
        knobs = (f"gain={gain}", f"bass={bass}", f"treble={treble}")
        before = grid_call(root, helper, target, model, "set", knobs)
        params = before["parameters"]
        settings = au_request(model, params, base)
        if not settings.keys() <= au_keys:
            raise ValueError(f"Unmapped AU parameter(s): {settings.keys() - au_keys}")
        (target / "mapping.json").write_text(json.dumps({
            "model": model, "qc": params, "au": settings,
            "note": "Nominal dial positions mapped by scale; AU amp output 50% vs QC 0 dB."
        }, indent=2) + "\n")
        print(f"Start {setting}", flush=True)
        record(project, target / "take", source["sha256"], source["frames"])
        after = grid_call(root, helper, target, model, "read")
        take = json.loads((target / "take/logic-take.json").read_text())
        rows = register(dataset_root, setting, take, [before], [after])
        dataset = ReampDataset(dataset_root / "manifest.json")
        for key in dataset.inputs:
            asset = dataset.inputs[key]
            request = dict(plugin="Nolly", input_id=key, input_sha256=asset.sha256,
                           settings=settings)
            output = target / f"{key}-au.wav"
            receipt = render(request, asset, output)
            output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
        result = score(dataset_root, setting, target, -2)
        print(f"Captured {len(rows)} rows: {setting}: {result['P1-8s-logic24']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", choices=tuple(NOLLY))
    parser.add_argument("--skip", action="append", default=[])
    parser.add_argument("--select-first", action="store_true")
    args = parser.parse_args()
    run(args.root, args.model, set(args.skip), select_first=args.select_first)


if __name__ == "__main__":
    main()
