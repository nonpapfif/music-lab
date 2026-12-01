"""Apply a native Quad Cortex recipe and validate the driver's result."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from tone_common import normalized


def read_qc_driver_result(
    process: subprocess.CompletedProcess[str], assets: list[dict[str, Any]]
) -> dict[str, Any]:
    """Accept a verification only when the driver accounts for the requested bank."""
    result = json.loads(process.stdout)
    if not isinstance(result, dict):
        raise ValueError("The Cortex driver did not return a result object.")
    status = result.get("status")
    if status not in ("verified", "failed", "save_unconfirmed", "saved_unverified", "partial"):
        raise ValueError("The Cortex driver returned an unknown status.")
    if process.returncode < 0 or (status == "verified" and process.returncode):
        raise ValueError("The Cortex driver exited abnormally.")
    presets = result.get("presets")
    if not isinstance(presets, list):
        raise ValueError("The Cortex driver did not return a preset list.")
    pending = result.get("pending_preset")
    if pending is not None and status != "save_unconfirmed":
        raise ValueError("The Cortex driver returned an unexpected pending preset.")
    expected = {asset["name"]: asset["blocks"] for asset in assets}
    names, slots = set(), set()
    entries = [*presets, pending] if pending is not None else presets
    for preset in entries:
        if not isinstance(preset, dict):
            raise ValueError("The Cortex driver returned an invalid preset.")
        requested = preset.get("requested_name", preset.get("name"))
        name = preset.get("name")
        slot = preset.get("slot")
        blocks = preset.get("blocks")
        if (
            not isinstance(requested, str)
            or requested not in expected
            or requested in names
            or not isinstance(name, str)
            or not name.strip()
            or not isinstance(slot, str)
            or not re.fullmatch(r"(?:[1-9]|[12][0-9]|3[0-2])[A-H]", slot)
            or slot in slots
            or not isinstance(preset.get("verified"), bool)
            or not isinstance(blocks, list)
            or any(
                not isinstance(block, dict)
                or not isinstance(block.get("name"), str)
                or not isinstance(block.get("settings"), dict)
                for block in blocks
            )
        ):
            raise ValueError("The Cortex driver returned invalid preset details.")
        if preset["verified"]:
            expected_blocks = expected[requested]
            if (
                preset.get("setlist") != "My Presets"
                or preset.get("input") != "In 1"
                or preset.get("output") != "Multi Out"
                or len(blocks) != len(expected_blocks)
            ):
                raise ValueError("The recalled preset does not match the requested signal path.")
            for given, wanted in zip(blocks, expected_blocks, strict=True):
                label = wanted.get("cortex_control_name", wanted["name"])
                settings = wanted["settings"]
                if (
                    normalized(given["name"]) != normalized(label)
                    or given["settings"].keys() != settings.keys()
                    or any(
                        type(given["settings"][name]) not in (int, float)
                        or not abs(given["settings"][name] - value) < 0.049
                        for name, value in settings.items()
                    )
                ):
                    raise ValueError("The recalled preset has a different model or knob value.")
        names.add(requested)
        slots.add(slot)
    if pending is not None and pending["verified"]:
        raise ValueError("The pending preset cannot be marked verified.")
    if (
        status == "failed" and entries
        or status == "save_unconfirmed" and pending is None
        or status == "saved_unverified"
        and not any(not preset["verified"] for preset in presets)
        or status == "partial"
        and (
            not 0 < len(presets) < len(assets)
            or not all(preset["verified"] for preset in presets)
        )
    ):
        raise ValueError("The Cortex driver status contradicts its preset details.")
    if status == "verified" and (
        not presets
        or len(presets) != len(assets)
        or names != expected.keys()
        or not all(preset["verified"] and preset["blocks"] for preset in presets)
    ):
        raise ValueError("The Cortex driver did not verify every requested preset.")
    return result


def apply_native_qc(output: Path, driver: Path) -> None:
    """Apply the published guitar recipe and record the driver's observation."""
    report_path = output.resolve() / "Generation.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["channel"] != "QC":
        raise ValueError("The Cortex driver requires a Quad Cortex generation report.")
    native: dict[str, Any]
    try:
        process = subprocess.run(
            [str(driver), "--report", str(report_path)],
            check=False,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=900,
        )
    except OSError as error:
        native = {"status": "failed", "stage": "launch", "presets": [], "error": str(error)}
    except subprocess.TimeoutExpired:
        native = {"status": "unknown", "presets": [], "error": "The Cortex driver timed out."}
    else:
        try:
            native = read_qc_driver_result(process, report["assets"])
        except ValueError as error:
            native = {"status": "unknown", "presets": [], "error": str(error)}
            native["exit_code"] = process.returncode
            if stdout := process.stdout.strip():
                native["stdout"] = stdout
            if stderr := process.stderr.strip():
                native["stderr"] = stderr
    report["native_qc"] = native
    report["hardware_verified"] = native["status"] == "verified"
    with TemporaryDirectory(prefix=".qc-result-", dir=report_path.parent) as tmp:
        replacement = Path(tmp) / report_path.name
        replacement.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        replacement.replace(report_path)
