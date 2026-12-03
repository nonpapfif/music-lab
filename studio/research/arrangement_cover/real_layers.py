"""Measure analysis-source attack retention on physical staves for one real song source.

No ground truth: a source attack counts as retained only when the arranged row keeps the
exact source pitch at that cell and the player's realized staff actually attacks it there.

Run from studio with PYTHONPATH=. and the Studio development interpreter, for example:
    python -m research.arrangement_cover.real_layers review.json out.json --rename synth=synth-pad
"""

import argparse
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from arrangement.allocation import arrange
from arrangement.domain import Record
from arrangement.score.clock import ScoreClock
from research.arrangement_cover.evaluate import physical_attacks, playability_violations


def rename_source(source: Record, renames: dict[str, str]) -> tuple[Record, dict[str, str]]:
    """Rename phrase instrument labels and label-prefixed phrase ids; return new-to-old ids."""
    renamed = deepcopy(source)
    back: dict[str, str] = {}
    for phrase in renamed["phrases"]:
        old = phrase.get("instrument")
        if old not in renames:
            continue
        phrase["instrument"] = renames[old]
        if phrase["id"].startswith(f"{old}-"):
            new_id = renames[old] + phrase["id"][len(old) :]
            back[new_id] = phrase["id"]
            phrase["id"] = new_id
    return renamed, back


def restore_labels(value: Any, mapping: dict[str, str]) -> Any:
    """Replace every string equal to a renamed label or phrase id with its original."""
    if isinstance(value, str):
        return mapping.get(value, value)
    if isinstance(value, list):
        return [restore_labels(v, mapping) for v in value]
    if isinstance(value, dict):
        return {k: restore_labels(v, mapping) for k, v in value.items()}
    return value


def differing_rows(canonical: list[Record], renamed: list[Record], mapping: dict[str, str]) -> int:
    restored = restore_labels(renamed, mapping)
    return sum(a != b for a, b in zip(canonical, restored)) + abs(len(canonical) - len(restored))


def retention(source: Record, profile: Record, rows: list[Record]) -> dict[str, Record]:
    """Per source line: phrase, attack and physical-staff retention counts."""
    count = max(max(p["bar"] for p in source["phrases"]), len(source.get("timeline", [])))
    clock = ScoreClock.from_source(source, count)
    starts = [0]
    for lengths in clock.cell_lengths:
        starts.append(starts[-1] + len(lengths))
    performed = physical_attacks(source, profile, rows)
    attacks: dict[str, list[set[int]]] = {}
    lines: dict[str, Counter[str]] = defaultdict(Counter)
    for phrase in source["phrases"]:
        cells = phrase["cells"] or []
        holds = phrase.get("continuations") or [[] for _ in cells]
        attacks[phrase["id"]] = [set(c) - set(h) for c, h in zip(cells, holds)]
        line = lines[phrase["instrument"]]
        line["phrases"] += 1
        line["phrases_with_pitches"] += any(cells)
        line["source_attacks"] += sum(map(len, attacks[phrase["id"]]))
    statuses: dict[str, Counter[str]] = defaultdict(Counter)
    assigned_bars: dict[str, set[int]] = defaultdict(set)
    retained: dict[str, set[tuple[str, int, int]]] = defaultdict(set)
    for row in rows:
        name = row["source_instrument"]
        statuses[name][row["status"]] += 1
        lines[name]["cover_rows"] += bool(row.get("cover_role") or row.get("cover_sound"))
        if row["status"] != "assigned":
            continue
        assigned_bars[name].add(row["bar"])
        source_attacks = attacks[row["phrase"]]
        kept = row["continuations"] or [[] for _ in row["cells"]]
        for i, (cell, held) in enumerate(zip(row["cells"], kept)):
            step = starts[row["bar"] - 1] + i
            for pitch in set(cell) - set(held):
                if (
                    i < len(source_attacks)
                    and pitch in source_attacks[i]
                    and (row["player"], step, pitch) in performed
                ):
                    retained[name].add((row["phrase"], i, pitch))
    return {
        name: {
            "phrases": line["phrases"],
            "phrases_with_pitches": line["phrases_with_pitches"],
            "assigned_bars": len(assigned_bars[name]),
            "source_attacks": line["source_attacks"],
            "retained_attacks": len(retained[name]),
            "has_cover_fields": line["cover_rows"] > 0,
            "cover_rows": line["cover_rows"],
            "statuses": dict(sorted(statuses[name].items())),
        }
        for name, line in sorted(lines.items())
    }


def report(source: Record, profile: Record) -> Record:
    rows = arrange(source, profile)
    return {
        "lines": retention(source, profile, rows),
        "playability_violations": len(playability_violations(source, profile, rows)),
        "decisions": rows,
    }


def load(path: Path) -> tuple[Record, Record | None]:
    data = json.loads(path.read_text())
    if "phrases" in data:
        return data, None
    return data["source"], data.get("profile")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="source.json or review.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", type=Path, help="profile or review.json (default: input)")
    parser.add_argument("--rename", action="append", default=[], metavar="OLD=NEW")
    parser.add_argument(
        "--check-rename",
        action="store_true",
        help="also arrange the input as loaded and count rows differing after label restore",
    )
    args = parser.parse_args()
    source, profile = load(args.source)
    if args.profile:
        loaded = json.loads(args.profile.read_text())
        profile = loaded.get("profile", loaded)
    if profile is None:
        parser.error("--profile is required for a bare source.json")
    renames = dict(item.split("=", 1) for item in args.rename)
    renamed, back = rename_source(source, renames)
    result: Record = {
        "input": str(args.source),
        "profile_name": profile.get("name"),
        "renames": renames,
        **report(renamed, profile),
    }
    if args.check_rename:
        as_loaded = report(source, profile)
        mapping = {**back, **{new: old for old, new in renames.items()}}
        result["as_loaded"] = as_loaded
        result["differing_rows"] = differing_rows(
            as_loaded["decisions"], result["decisions"], mapping
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1))
    summary = {k: result[k] for k in ("playability_violations", "differing_rows") if k in result}
    print(json.dumps(summary))
    for name, line in result["lines"].items():
        print(name, {k: v for k, v in line.items() if k != "statuses"})


if __name__ == "__main__":
    main()
