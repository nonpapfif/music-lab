"""Acceptance checks for the installed Group A and B rehearsal publisher commands."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from arrangement.domain import Record

REPO = Path(__file__).resolve().parents[2]
KICK = "kenshi-yonezu-kick-back"


def verify_override(publisher: Path, variant: Path, selected: Path, env: dict[str, str]) -> Record:
    """Exercise the actual publisher with either saved arrangement representation."""
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(publisher),
            KICK,
            "--variant",
            str(variant),
            "--output",
            str(selected),
        ],
        env=env,
        check=True,
    )
    source_path = variant / "source.json"
    if source_path.is_file():
        representation = "source.json"
        source = json.loads(source_path.read_text())
    else:
        representation = "review.json[source]"
        source = json.loads((variant / "review.json").read_text())["source"]
    section_map = json.loads((selected / "section-map.json").read_text())
    if section_map != {"basis": source.get("section_basis"), "sections": source["sections"]}:
        raise ValueError("Operational publisher replaced the explicit variant's section list")
    map_text = (selected / "section-map.md").read_text()
    cues = (variant / "cues.md").read_text()
    for bar, label, mark in (
        (9, "Intro chant candidate", "R3 Intro chant?"),
        (46, "First chorus candidate", "R6 First chorus?"),
    ):
        section = next(row for row in source["sections"] if row["start_bar"] == bar)
        end_bar = section.get("end_bar")
        start = section.get("start")
        end_text = str(end_bar) if end_bar is not None else "—"
        start_text = f"{start:.3f}" if start is not None else "—"
        if f"| {bar} | {end_text} | {start_text} | {label} |" not in map_text:
            raise ValueError(f"Missing corrected section label: {bar}")
        if f"- Bar {bar}: {mark}" not in cues:
            raise ValueError(f"Missing corrected cue: {bar}")
    readme = (selected / "README.md").read_text()
    if os.path.relpath(variant / "cues.md", selected) not in readme:
        raise ValueError("Operational publisher README links to a different cue sheet")
    return {
        "variant": str(variant),
        "source_representation": representation,
        "section_count": len(section_map["sections"]),
        "corrected_sections": [9, 46],
    }


def verify(
    original: Path,
    packages: Path,
    previous_group_b: Path,
    output: Path,
    variant_fixtures: tuple[Path, ...] = (),
) -> Record:
    """Run the actual historical publisher entry points with fresh output paths."""
    output.mkdir(parents=True)
    env = dict(os.environ, MCOPY_PACKAGE_REPO=str(REPO), PYTHONDONTWRITEBYTECODE="1")
    result: Record = {}
    for package in sorted(packages.iterdir()):
        rehearsal = package / "rehearsal"
        saved = rehearsal / "score-geometry.json"
        if not saved.is_file():
            continue
        completed = subprocess.run(
            [
                sys.executable,
                "-B",
                str(original / "group-a/check-score-geometry.py"),
                str(rehearsal),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        actual = json.loads(completed.stdout)
        if actual != json.loads(saved.read_text()):
            raise ValueError(f"Operational checker disagrees with delivered geometry: {package}")
        (output / f"{package.name}-geometry.json").write_text(completed.stdout)
        result[package.name] = actual["keys"]
    if result["penthouse-123"]["groups_over_6_pitched_notes"] != 225:
        raise ValueError("Penthouse held-note reproduction did not retain all 225 sounding groups")

    publisher = original / "package_group_b.py"
    variant = packages / KICK / "arrangement"
    selected = output / "group-b-override"
    verify_override(publisher, variant, selected, env)
    map_text = (selected / "section-map.md").read_text()
    if (
        "| 9 | 17 | 8.533 | Intro chant candidate |" not in map_text
        or "| 46 | 65 | 52.063 | First chorus candidate |" not in map_text
    ):
        raise ValueError("Published KICK BACK prepared-clock anchors changed")
    fixtures = [
        verify_override(publisher, fixture, output / f"group-b-fixture-{index}", env)
        for index, fixture in enumerate(variant_fixtures, 1)
    ]
    # The preserved script snapshot is an exact negative control on the same agent receipts.
    for script, name in (
        (previous_group_b, "group-b-before-no-override"),
        (publisher, "group-b-after-no-override"),
    ):
        subprocess.run(
            [sys.executable, "-B", str(script), KICK, "--output", str(output / name)],
            env=env,
            check=True,
        )
    for name in ("section-map.md", "section-map.json"):
        old = output / "group-b-before-no-override" / name
        new = output / "group-b-after-no-override" / name
        if old.read_bytes() != new.read_bytes():
            raise ValueError(f"Default publication changed: {name}")
    result[KICK] = {"corrected_sections": [9, 46], "no_override_unchanged": True}
    if fixtures:
        result[KICK]["compatibility_fixtures"] = fixtures
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "packages", "previous_group_b", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--variant-fixture",
        type=Path,
        action="append",
        default=[],
        help="Additional saved Group B arrangement to publish through the same entry point",
    )
    args = parser.parse_args()
    verify(
        args.original.resolve(),
        args.packages.resolve(),
        args.previous_group_b.resolve(),
        args.output.resolve(),
        tuple(path.resolve() for path in args.variant_fixture),
    )


if __name__ == "__main__":
    main()
