"""Compare real audio note candidates with fixed independent model estimates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

RELEASE_SECONDS = 0.12
MINIMUM_DURATION_AGREEMENT = 0.8
MINIMUM_DURATION_RATIO = 0.5
CANDIDATE_TIMEOUT_SECONDS = 30
CANDIDATE = Path(__file__).with_name("score_pilot_candidate.py")
CANDIDATE_ENTRY = """
import json
import sys

path = sys.argv[1]
namespace = {'__name__': 'score_pilot_candidate', '__file__': path}
with open(path, 'rb') as source:
    exec(compile(source.read(), path, 'exec'), namespace)
print(json.dumps(namespace['select_notes'](*json.load(sys.stdin))))
"""

ONSET_SECONDS = 0.08
MINIMUM_PRECISION = 0.70
MINIMUM_RECALL = 0.60
MINIMUM_NOTES = 10
MINIMUM_DURATION = 0.05
REFERENCES = {"guitar": "tabcnn/notes.json", "keyboard": "keyboard-reference.json"}


def validate(notes: list[dict], duration: float) -> None:
    for note in notes:
        pitch, start, end = note["pitch"], note["start_seconds"], note["end_seconds"]
        if (
            type(pitch) is not int
            or not 0 <= pitch <= 127
            or not math.isfinite(start)
            or not math.isfinite(end)
            or not 0 <= start < end <= duration + 1e-6
        ):
            raise ValueError("Invalid candidate pitch or timing")


def load_notes(path: Path, duration: float) -> list[dict]:
    notes = []
    for raw in json.loads(path.read_text())["notes"]:
        start = max(0, raw["start_seconds"])
        end = min(duration, raw["end_seconds"])
        if end > start:
            notes.append({"pitch": raw["pitch"], "start_seconds": start, "end_seconds": end})
    validate(notes, duration)
    return notes


def matches(candidate: list[dict], reference: list[dict]) -> dict[int, int]:
    by_pitch: dict[int, list[int]] = defaultdict(list)
    for index, note in enumerate(reference):
        by_pitch[note["pitch"]].append(index)
    options: dict[int, list[int]] = {}
    for index, note in enumerate(candidate):
        start, end = note["start_seconds"], note["end_seconds"]
        eligible = []
        for other in by_pitch[note["pitch"]]:
            ref_start = reference[other]["start_seconds"]
            ref_end = reference[other]["end_seconds"]
            overlap = min(end, ref_end) - max(start, ref_start)
            if abs(start - ref_start) <= ONSET_SECONDS and overlap >= 0.5 * min(
                end - start,
                ref_end - ref_start,
            ):
                eligible.append(other)
        options[index] = sorted(
            eligible,
            key=lambda other: abs(
                start - reference[other]["start_seconds"],
            ),
        )

    assigned: dict[int, int] = {}

    def assign(index: int, visited: set[int]) -> bool:
        for other in options[index]:
            if other in visited:
                continue
            visited.add(other)
            if other not in assigned or assign(assigned[other], visited):
                assigned[other] = index
                return True
        return False

    for index in options:
        assign(index, set())
    return {candidate_index: ref_index for ref_index, candidate_index in assigned.items()}


def comparison(
    candidate: list[dict],
    reference: list[dict],
    details: bool,
    essential_roles: dict[str, list[list[int]]] | None = None,
) -> dict:
    matched = matches(candidate, reference)
    precision = len(matched) / len(candidate) if candidate else 0
    recall = len(matched) / len(reference) if reference else 0
    onset_errors = []
    release_errors = []
    duration_ratios = []
    timing_matches = set()
    for i, j in matched.items():
        note, target = candidate[i], reference[j]
        onset_errors.append(abs(note["start_seconds"] - target["start_seconds"]) * 1000)
        release = abs(note["end_seconds"] - target["end_seconds"])
        release_errors.append(release * 1000)
        duration = note["end_seconds"] - note["start_seconds"]
        target_duration = target["end_seconds"] - target["start_seconds"]
        ratio = min(duration, target_duration) / max(duration, target_duration)
        duration_ratios.append(ratio)
        if release <= RELEASE_SECONDS and ratio >= MINIMUM_DURATION_RATIO:
            timing_matches.add(j)
    duration_agreement = len(timing_matches) / len(matched) if matched else 0
    missing_roles = [
        role
        for role, alternatives in (essential_roles or {}).items()
        if not any(timing_matches.issuperset(alternative) for alternative in alternatives)
    ]
    passed = (
        len(reference) >= MINIMUM_NOTES
        and precision >= MINIMUM_PRECISION
        and recall >= MINIMUM_RECALL
        and duration_agreement >= MINIMUM_DURATION_AGREEMENT
        and not missing_roles
    )
    result: dict[str, Any] = {
        "candidate_notes": len(candidate),
        "reference_notes": len(reference),
        "matches": len(matched),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "passed": passed,
        "median_onset_error_ms": median(onset_errors),
        "median_release_error_ms": median(release_errors),
        "median_duration_ratio": median(duration_ratios, 4),
        "duration_agreement": round(duration_agreement, 4),
        "essential_roles_reviewed": bool(essential_roles),
        "missing_essential_roles": missing_roles,
    }
    if details:
        result["unmatched_candidate_sample"] = [
            note for i, note in enumerate(candidate) if i not in matched
        ][:5]
        matched_reference = set(matched.values())
        result["unmatched_reference_sample"] = [
            note for i, note in enumerate(reference) if i not in matched_reference
        ][:5]
    return result


def median(values: list[float], digits: int = 2) -> float | None:
    return round(statistics.median(values), digits) if values else None


def freeze_candidate(
    candidate: bytes,
    part: str,
    primary: list[dict],
    alternate: list[dict],
    workspace: Path,
    run: Path,
) -> list[dict]:
    binary = sys._base_executable  # type: ignore[attr-defined]
    python = Path(binary).resolve(strict=True)
    prefix = Path(sys.base_prefix).resolve(strict=True)
    with tempfile.TemporaryDirectory(dir=workspace) as scratch:
        entry = Path(scratch).resolve() / "candidate.py"
        entry.write_bytes(candidate)
        profile = "\n".join(
            [
                "(version 1)",
                "(deny default)",
                '(import "dyld-support.sb")',
                "(allow sysctl-read)",
                "(allow file-read-metadata)",
                f"(allow process-exec (literal {json.dumps(str(python))}))",
                (
                    '(allow file-read* (subpath "/usr/lib") (subpath "/System/Library") '
                    '(literal "/dev/null"))'
                ),
                f"(allow file-read* (subpath {json.dumps(str(prefix))}))",
                f"(deny file-read-data (subpath {json.dumps(str((run / 'inputs').resolve()))}))",
                f"(deny file-read-data (literal {json.dumps(str(Path(__file__).resolve()))}))",
                f"(allow file-read* (literal {json.dumps(str(entry))}))",
            ]
        )
        result = subprocess.run(
            [
                "/usr/bin/sandbox-exec",
                "-p",
                profile,
                str(python),
                "-I",
                "-S",
                "-B",
                "-c",
                CANDIDATE_ENTRY,
                str(entry),
            ],
            cwd=scratch,
            env={"LC_ALL": "C"},
            text=True,
            capture_output=True,
            check=True,
            input=json.dumps([part, primary, alternate]),
            timeout=CANDIDATE_TIMEOUT_SECONDS,
        )
    notes = json.loads(result.stdout)
    if not isinstance(notes, list):
        raise ValueError("Candidate must return a list of notes")  # noqa: TRY004
    return notes


def role_requirements(
    metadata: dict, window: str, part: str, reference_count: int
) -> dict[str, list[list[int]]]:
    roles = metadata.get("essential_roles", {}).get(window, {}).get(part, {})
    for role, alternatives in roles.items():
        if (
            not role
            or not isinstance(alternatives, list)
            or not alternatives
            or any(
                not isinstance(notes, list)
                or not notes
                or any(
                    type(index) is not int or not 0 <= index < reference_count for index in notes
                )
                for notes in alternatives
            )
        ):
            raise ValueError("Invalid essential-role reference indices")
    return roles


def evaluate(
    run: Path,
    output: Path,
    windows: tuple[str, ...] = ("calibration", "holdout"),
    candidate_path: Path = CANDIDATE,
) -> dict:
    metadata = json.loads((run / "recording.json").read_text())
    if metadata["windows_seconds"].keys() != {"calibration", "holdout"}:
        raise ValueError("Expected the frozen calibration and holdout windows")
    candidate = candidate_path.read_bytes()
    pools = {}
    frozen_notes = {}
    for window in windows:
        start, end = metadata["windows_seconds"][window]
        directory = run / "inputs" / window
        for part in REFERENCES:
            primary = load_notes(directory / f"{part}-primary.json", end - start)
            alternate_path = directory / "guitar-alternate.json"
            alternate = (
                load_notes(alternate_path, end - start)
                if part == "guitar" and alternate_path.exists()
                else []
            )
            selected = freeze_candidate(candidate, part, primary, alternate, output, run)
            validate(selected, end - start)
            frozen = output / f"{window}-{part}-notes.json"
            with frozen.open("x") as stream:
                json.dump(selected, stream, indent=2)
            pools[window, part] = (primary, alternate)
            frozen_notes[window, part] = frozen

    parts: dict[str, dict[str, Any]] = {}
    for window in windows:
        start, end = metadata["windows_seconds"][window]
        directory = run / "inputs" / window
        parts[window] = {}
        for part, reference_name in REFERENCES.items():
            reference = [
                note
                for note in load_notes(directory / reference_name, end - start)
                if note["end_seconds"] - note["start_seconds"] >= MINIMUM_DURATION
            ]
            primary, alternate = pools[window, part]
            selected = json.loads(frozen_notes[window, part].read_text())
            validate(selected, end - start)
            result = comparison(
                selected,
                reference,
                details=window == "calibration",
                essential_roles=role_requirements(metadata, window, part, len(reference)),
            )
            if alternate and window == "calibration":
                result["alternate_model"] = comparison(alternate, reference, details=False)
                result["unchanged_event_pool_recall"] = comparison(
                    primary + alternate,
                    reference,
                    details=False,
                )["recall"]
            parts[window][part] = result
    role_reviews = [
        part["essential_roles_reviewed"] for window in parts.values() for part in window.values()
    ]
    role_coverage = "unreviewed"
    if any(role_reviews):
        role_coverage = "reviewed" if all(role_reviews) else "partial"
    return {
        "basis": "independent model agreement on aligned stems",
        "parts": parts,
        "candidate_sha256": hashlib.sha256(candidate).hexdigest(),
        "note_outputs_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in frozen_notes.values()
        },
        "essential_role_coverage": role_coverage,
        "criteria": {
            "onset_seconds": ONSET_SECONDS,
            "precision": MINIMUM_PRECISION,
            "recall": MINIMUM_RECALL,
            "minimum_reference_notes": MINIMUM_NOTES,
            "release_seconds": RELEASE_SECONDS,
            "minimum_duration_ratio": MINIMUM_DURATION_RATIO,
            "minimum_duration_agreement": MINIMUM_DURATION_AGREEMENT,
        },
        "passed": all(result["passed"] for window in parts.values() for result in window.values()),
        "listening_verified": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--window", choices=("calibration", "holdout"))
    parser.add_argument("--candidate", type=Path, default=CANDIDATE)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    windows = (args.window,) if args.window else ("calibration", "holdout")
    report = evaluate(args.run, args.output, windows, args.candidate)
    print(json.dumps(report, sort_keys=True))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
