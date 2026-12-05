"""Capture an inspected stock amp and mono cab on the calibrated Logic route."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from research.qc_reamp_logic import record
from research.qc_reamp_logic_dataset import register, same_parameters
from research.qc_reamp_run_nolly import GRID, grid_call


def label_id(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")


def points(amp: str, parameters: dict[str, str]) -> list[tuple[str, tuple[str, ...]]]:
    # Gain takes priority where the separate master/volume controls power-stage level.
    axis = "gain" if "gain" in parameters else "volume" if "volume" in parameters else None
    if amp == "Dumbbell ODS" and parameters.get("channel") == "OD" and "odcontent" in parameters:
        axis = "odcontent"
    if axis is None:
        for channel in ("normal", "bright"):
            name = f"volume{channel}"
            if amp.lower().endswith(f" {channel}") and name in parameters:
                axis = name
    if not axis or "output" not in parameters:
        raise ValueError(f"Drive or output control unavailable: {parameters}")
    tone = "bass" in parameters and "treble" in parameters
    return [
        (point, (f"{axis}={gain}", "output=-12") + (
            (f"bass={bass}", f"treble={treble}") if tone else ()
        )) for point, gain, bass, treble in GRID[:5 if tone else 3]
    ]


def run(root: Path, amp: str, cab: str, repeat: bool, catalog_cab: str | None = None) -> None:
    resume = root / "resume-20261205"
    helper = resume / "qc-reamp-grid"
    project = resume / "Logic QC Sweep2.logicx"
    source = json.loads((resume / "logic-sweep-stimulus.json").read_text())
    dataset_root = root / "digital-v1"
    name = f"stock-{label_id(amp)}-{label_id(cab)}"
    selection = resume / "sweep" / f"{name}-selection"
    selection.mkdir(parents=True, exist_ok=False)
    initial = grid_call(root, helper, selection, amp, "inspect", expected_blocks=2,
                        receipt="amp")
    fixed_cab = grid_call(root, helper, selection, cab, "inspect", cell=2,
                          expected_blocks=2, receipt="cab")
    neutral = json.loads((resume / "stock-neutral-cab-proven.json").read_text())
    if not same_parameters(neutral["parameters"], fixed_cab["parameters"]):
        raise ValueError("Cab does not match the fixed neutral microphone/filter settings")
    grid = points(amp, initial["parameters"])
    if repeat:
        grid.append(("mid-repeat", next(fields for point, fields in grid if point == "mid")))
    (selection / "plan.json").write_text(json.dumps({
        "amp": initial, "cab": fixed_cab, "points": grid, "note": (
            "All stock captures use a fixed amp output -12 dB; other controls and cab remain "
            "at their observed settings. An absent bass/treble pair omits the tone contrasts."
        ),
    }, indent=2) + "\n")
    for point, knobs in grid:
        setting = f"{name}-{point}"
        directory = resume / "sweep" / setting
        directory.mkdir(parents=True, exist_ok=False)
        amp_before = grid_call(root, helper, directory, amp, "set", knobs, expected_blocks=2,
                               receipt="amp-before")
        if cab != neutral["name"]:
            neutral_setting = f"stock-{label_id(amp)}-{label_id(neutral['name'])}-{point}"
            reference = json.loads((resume / "sweep" / neutral_setting / "amp-before.json")
                                   .read_text())
            if not same_parameters(reference["parameters"], amp_before["parameters"]):
                raise ValueError("Paired-cab amp settings differ from the neutral capture")
        cab_before = grid_call(root, helper, directory, cab, "inspect", cell=2,
                               expected_blocks=2, receipt="cab-before")
        if not same_parameters(fixed_cab["parameters"], cab_before["parameters"]):
            raise ValueError("Stock cab readback changed")
        print(f"Start {setting}", flush=True)
        record(project, directory / "take", source["sha256"], source["frames"])
        amp_after = grid_call(root, helper, directory, amp, "inspect", expected_blocks=2,
                              receipt="amp-after")
        cab_after = grid_call(root, helper, directory, cab, "inspect", cell=2,
                              expected_blocks=2, receipt="cab-after")
        take = json.loads((directory / "take/logic-take.json").read_text())
        rows = register(dataset_root, setting, take, [amp_before, cab_before],
                        [amp_after, cab_after], catalog_names=[amp, catalog_cab or cab])
        print(f"Captured {len(rows)} rows: {setting}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("amp")
    parser.add_argument("cab")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--catalog-cab")
    args = parser.parse_args()
    run(args.root, args.amp, args.cab, args.repeat, args.catalog_cab)


if __name__ == "__main__":
    main()
