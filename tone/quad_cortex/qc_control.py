"""Apply a native Quad Cortex recipe and validate the driver's result."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import stat
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .tone_common import normalized


def read_qc_driver_result(
    process: subprocess.CompletedProcess[str],
    assets: list[dict[str, Any]],
    target_slots: list[str] | None = None,
) -> dict[str, Any]:
    """Validate a preparation or readback receipt against the requested presets."""
    result = json.loads(process.stdout)
    if not isinstance(result, dict):
        raise ValueError("The Cortex driver did not return a result object.")
    status = result.get("status")
    if status not in (
        "verified", "failed", "save_unconfirmed", "saved_unverified", "partial",
        "ready_for_user_save",
    ):
        raise ValueError("The Cortex driver returned an unknown status.")
    if process.returncode < 0 or (
        status in ("verified", "ready_for_user_save") and process.returncode
    ):
        raise ValueError("The Cortex driver exited abnormally.")
    presets = result.get("presets")
    if not isinstance(presets, list):
        raise ValueError("The Cortex driver did not return a preset list.")
    pending = result.get("pending_preset")
    if pending is not None and status not in ("save_unconfirmed", "ready_for_user_save"):
        raise ValueError("The Cortex driver returned an unexpected pending preset.")
    expected = {asset["name"]: asset["blocks"] for asset in assets}
    requested_slots = dict(zip(expected, target_slots, strict=True)) if target_slots else None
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
            or (requested_slots is not None and slot != requested_slots[requested])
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
        if preset["verified"] or status == "ready_for_user_save":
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
        or status == "ready_for_user_save" and (
            pending is None or presets or result.get("error") is not None
            or result.get("stage") != "save"
            or next(iter(names), None) != next(iter(expected), None)
        )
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


def validate_targets(
    slots: list[str], verify_via: str, allow_reference: str | None,
    allow_banks: list[int] | None = None, midi_uid: int | None = None,
) -> None:
    all_slots = [*slots, verify_via]
    banks = allow_banks or []
    if (
        not slots
        or len(set(all_slots)) != len(all_slots)
        or any(not re.fullmatch(r"(?:[1-9]|[12][0-9]|3[0-2])[A-H]", s) for s in all_slots)
        or allow_reference not in (None, "7A")
        or ({"4A", "7A"}.intersection(all_slots) and allow_reference != "7A")
    ):
        raise ValueError(
            "Explicit distinct slots and verification slot are required; "
            "4A and 7A require --allow-reference 7A."
        )
    if (
        any(type(bank) is not int or not 1 <= bank <= 6 for bank in banks)
        or len(set(banks)) != len(banks)
        or any(int(slot[:-1]) <= 6 and int(slot[:-1]) not in banks for slot in all_slots)
    ):
        raise ValueError("Banks 1-6 require an explicit --allow-bank N for each bank.")
    if midi_uid is not None and (
        type(midi_uid) is not int or midi_uid == 0 or not -(2**31) <= midi_uid < 2**31
    ):
        raise ValueError("Invalid MIDI UID.")


def apply_native_qc(
    output: Path,
    driver: Path,
    *,
    slots: list[str],
    verify_via: str,
    allow_reference: str | None = None,
    allow_banks: list[int] | None = None,
    midi_uid: int | None = None,
) -> None:
    """Apply the published guitar recipe and record the driver's observation."""
    validate_targets(slots, verify_via, allow_reference, allow_banks, midi_uid)
    report_path = output.resolve() / "Generation.json"
    # Keep the lock inode stable across atomic replacement of Generation.json.
    lock_path = report_path.with_name(".Generation.json.qc.lock")
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("The generation report lock is not a regular file.")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another apply is in progress for this generation report.") from error
        _apply_locked(
            report_path, driver, slots, verify_via, allow_reference, allow_banks,
            midi_uid, descriptor,
        )
    finally:
        os.close(descriptor)


def _apply_locked(
    report_path: Path,
    driver: Path,
    slots: list[str],
    verify_via: str,
    allow_reference: str | None,
    allow_banks: list[int] | None,
    midi_uid: int | None,
    descriptor: int,
) -> None:
    if report_path.is_symlink():
        raise ValueError("The generation report must not be a symbolic link.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["channel"] != "QC":
        raise ValueError("The Cortex driver requires a Quad Cortex generation report.")
    if "hardware_verified" in report and report["hardware_verified"] is not False:
        raise ValueError("Existing or uncertain saves must be reconciled before another apply.")
    if "native_qc" in report:
        prior = report["native_qc"]
        if (
            not isinstance(prior, dict)
            or prior.get("presets") != []
            or prior.get("pending_preset") is not None
            or prior.get("status") != "failed"
        ):
            raise ValueError("Existing or uncertain saves must be reconciled before another apply.")
    if len(report["assets"]) != len(slots) or len(
        {asset["name"] for asset in report["assets"]}
    ) != len(slots):
        raise ValueError("Specify one target slot per uniquely named recipe in report order.")
    command = [
        str(driver), "--report", str(report_path), "--safety-protocol", "user-save-v1",
        "--report-lock-fd", str(descriptor),
    ]
    for slot in slots:
        command.extend(["--slot", slot])
    command.extend(["--verify-via", verify_via])
    if allow_reference:
        command.extend(["--allow-reference", allow_reference])
    for bank in allow_banks or []:
        command.extend(["--allow-bank", str(bank)])
    if midi_uid is not None:
        command.extend(["--midi-uid", str(midi_uid)])
    native: dict[str, Any]
    try:
        process = subprocess.run(
            command,
            check=False,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=900,
            pass_fds=(descriptor,),
        )
    except OSError as error:
        native = {"status": "failed", "stage": "launch", "presets": [], "error": str(error)}
    except subprocess.TimeoutExpired:
        native = {"status": "unknown", "presets": [], "error": "The Cortex driver timed out."}
    else:
        try:
            native = read_qc_driver_result(process, report["assets"], slots)
            if native["status"] == "verified":
                raise ValueError("User-save apply requires a separate readback for verification.")
        except ValueError as error:
            native = {"status": "unknown", "presets": [], "error": str(error)}
            native["exit_code"] = process.returncode
            if stdout := process.stdout.strip():
                native["stdout"] = stdout
            if stderr := process.stderr.strip():
                native["stderr"] = stderr
    report["native_qc"] = native
    report["hardware_verified"] = False
    with TemporaryDirectory(prefix=".qc-result-", dir=report_path.parent) as tmp:
        replacement = Path(tmp) / report_path.name
        replacement.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        replacement.replace(report_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Write a native chain report without hardware")
    plan.add_argument("output", type=Path)
    plan.add_argument("--name", default="Crunch")
    plan.add_argument("--gain", choices=("clean", "light", "medium", "heavy"), default="medium")
    validate = commands.add_parser("validate-result", help="Check a saved driver result offline")
    validate.add_argument("report", type=Path)
    validate.add_argument("result", type=Path)
    validate.add_argument("--exit-code", type=int, default=0)
    apply = commands.add_parser(
        "apply", help="Prepare a preset in an explicitly selected empty slot", allow_abbrev=False
    )
    apply.add_argument("output", type=Path)
    apply.add_argument("--driver", type=Path, action="append", required=True)
    apply.add_argument("--slot", action="append", required=True)
    apply.add_argument("--verify-via", action="append", required=True)
    apply.add_argument("--allow-reference", action="append", choices=("7A",))
    apply.add_argument("--allow-bank", action="append", choices=tuple("123456"))
    apply.add_argument("--midi-uid", action="append")
    args = parser.parse_args()
    if args.command == "plan":
        from .qc_catalog import describe_chain
        from .qc_recipes import guitar_chains

        assets = guitar_chains(args.name, {"gain": args.gain}, 0.1, 8.0, None)
        args.output.mkdir(parents=True, exist_ok=False)
        describe_chain(args.output / "Quad Cortex Settings.md", assets)
        report = {
            "title": args.name,
            "channel": "QC",
            "assets": assets,
            "human_listening_verified": False,
            "hardware_verified": False,
        }
        (args.output / "Generation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(args.output)
    elif args.command == "validate-result":
        report = json.loads(args.report.read_text())
        result = read_qc_driver_result(
            subprocess.CompletedProcess([], args.exit_code, args.result.read_text()),
            report["assets"],
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if len(args.driver) != 1 or len(args.verify_via) != 1 or (
            args.allow_reference and len(args.allow_reference) != 1
        ) or (args.midi_uid and len(args.midi_uid) != 1):
            apply.error("--driver, --verify-via, --allow-reference and --midi-uid are single-use.")
        if args.allow_bank and len(set(args.allow_bank)) != len(args.allow_bank):
            apply.error("--allow-bank cannot repeat the same bank.")
        uid = None
        if args.midi_uid:
            value = args.midi_uid[0]
            if not re.fullmatch(r"-?[1-9][0-9]{0,9}", value):
                apply.error("Invalid MIDI UID.")
            uid = int(value)
            if not -(2**31) <= uid < 2**31:
                apply.error("Invalid MIDI UID.")
        apply_native_qc(
            args.output, args.driver[0].resolve(), slots=args.slot,
            verify_via=args.verify_via[0],
            allow_reference=args.allow_reference[0] if args.allow_reference else None,
            allow_banks=[int(bank) for bank in args.allow_bank or []], midi_uid=uid,
        )
        generation = json.loads((args.output / "Generation.json").read_text())
        if generation["native_qc"]["status"] == "ready_for_user_save":
            pending = generation["native_qc"]["pending_preset"]
            print(f"Ready for user save: {pending['slot']} — {pending['name']}. "
                  "Check the open Save As dialog and save manually.")
        else:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
