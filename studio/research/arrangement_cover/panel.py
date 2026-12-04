"""Run and compare paired Slakh2100 Redux arrangement panels.

Run from studio with PYTHONPATH=. and the Studio development interpreter. A panel is
either an explicit track-ID list or the first eligible tracks of a split. The alias
condition renames only Slakh keys and synth lines (source and reference line IDs) to
named keyboard layers, leaving times, pitches, reference families and scoring unchanged.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from arrangement.allocation import arrange
from arrangement.domain import Record
from research.arrangement_cover.evaluate import metrics, midi_source, playability_violations

ALIASES = {"keys": "digital-piano", "synth": "synth-pad"}
GROUPS = ("core", "nonband", "organ", "keys", "synth", "guitar", "pad")
FIELDS = ("50ms_matches", "grid_matches")


def rename_keyboard_lines(source: Record, aliases: dict[str, str]) -> None:
    rename: dict[str, str] = {}
    for note in source["reference"]:
        line = note["line"]
        if note["family"] in aliases:
            rename[line] = aliases[note["family"]] + "_" + line.rsplit("_", 1)[1]
            note["line"] = rename[line]
    for phrase in source["phrases"]:
        phrase["instrument"] = rename.get(phrase["instrument"], phrase["instrument"])


def panel_tracks(root: Path, split: str, ids: list[str] | None, count: int | None) -> list[Path]:
    if ids is not None:
        return [root / split / track / "all_src.mid" for track in ids]
    paths = []
    for path in sorted((root / split).glob("Track*/all_src.mid")):
        if midi_source(path) is not None:
            paths.append(path)
        if len(paths) == count:
            break
    return paths


def run(
    paths: list[Path],
    profile: Record,
    output: Path,
    aliases: bool,
    *,
    difficulty_evidence: bool = False,
) -> list[Record]:
    output.mkdir(parents=True)
    results = []
    for path in paths:
        source = midi_source(path)
        if source is None:
            raise ValueError(f"{path}: not an eligible panel track")
        if aliases:
            rename_keyboard_lines(source, ALIASES)
        if difficulty_evidence:
            # Studio uses this field; preserve the historical panel as a separate condition.
            for phrase in source["phrases"]:
                phrase["difficulty_evidence"] = phrase["difficulty"]
        rows = arrange(source, profile)
        item = {
            "track": path.parent.name,
            "metrics": metrics(source, rows, profile),
            "violations": playability_violations(source, profile, rows),
        }
        results.append(item)
        (output / f"{item['track']}.json").write_text(
            json.dumps({"source": source, "decisions": rows}, indent=1)
        )
    (output / "summary.json").write_text(json.dumps(results, indent=2))
    return results


def group_counts(item: Record, group: str) -> Record:
    if group in ("core", "nonband"):
        return item["metrics"].get(group, {"reference": 0})
    return item["metrics"]["families"].get(group, {"reference": 0})


def compare(
    before: list[Record], after: list[Record], draws: int = 10000, seed: int = 20261204
) -> Record:
    """Paired per-track macro recall with a track-bootstrap 95% interval."""
    if [x["track"] for x in before] != [x["track"] for x in after]:
        raise ValueError("Panels must contain the same tracks in the same order")
    summary: Record = {}
    for group in GROUPS:
        pairs = []
        for a, b in zip(before, after):
            old, new = group_counts(a, group), group_counts(b, group)
            if old["reference"] != new["reference"]:
                raise ValueError(f"{a['track']}: {group} reference counts differ")
            if old["reference"]:
                pairs.append((a["track"], old, new))
        if not pairs:
            continue
        scores = {}
        for field in FIELDS:
            x = np.array([old.get(field, 0) / old["reference"] for _, old, _ in pairs])
            y = np.array([new.get(field, 0) / new["reference"] for _, _, new in pairs])
            delta = y - x
            picks = np.random.default_rng(seed).integers(0, len(pairs), (draws, len(pairs)))
            interval = np.quantile(np.mean(delta[picks], axis=1), [0.025, 0.975])
            scores[field] = {
                "before_mean": float(x.mean()),
                "before_sd": float(x.std()),
                "after_mean": float(y.mean()),
                "after_sd": float(y.std()),
                "paired_delta": float(delta.mean()),
                "paired_95_percent": [float(v) for v in interval],
                "before_matches": sum(old.get(field, 0) for _, old, _ in pairs),
                "after_matches": sum(new.get(field, 0) for _, _, new in pairs),
                "reference": sum(old["reference"] for _, old, _ in pairs),
                "tracks_worse": sum(bool(d < -1e-12) for d in delta),
                "tracks_better": sum(bool(d > 1e-12) for d in delta),
            }
        summary[group] = {
            "n_tracks": len(pairs),
            "scores": scores,
            "pairs": [{"track": t, "before": old, "after": new} for t, old, new in pairs],
        }
    summary["violation_count"] = {
        "before": sum(len(x["violations"]) for x in before),
        "after": sum(len(x["violations"]) for x in after),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="arrange and score one panel condition")
    runner.add_argument("root", type=Path, help="Slakh2100 Redux MIDI root")
    runner.add_argument("output", type=Path)
    runner.add_argument("--profile", type=Path, default=Path("profiles/band-live.json"))
    runner.add_argument("--split", choices=["train", "validation", "test"], required=True)
    selection = runner.add_mutually_exclusive_group(required=True)
    selection.add_argument("--ids", type=Path, help="JSON list of track IDs")
    selection.add_argument("--count", type=int, help="first eligible tracks of the split")
    runner.add_argument("--keyboard-aliases", action="store_true")
    runner.add_argument("--difficulty-evidence", action="store_true")
    paired = commands.add_parser("compare", help="paired comparison of two panel outputs")
    paired.add_argument("before", type=Path)
    paired.add_argument("after", type=Path)
    paired.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        ids = json.loads(args.ids.read_text()) if args.ids else None
        paths = panel_tracks(args.root, args.split, ids, args.count)
        profile = json.loads(args.profile.read_text())
        for item in run(
            paths,
            profile,
            args.output,
            args.keyboard_aliases,
            difficulty_evidence=args.difficulty_evidence,
        ):
            m = item["metrics"]
            print(item["track"], m.get("core"), m.get("nonband"), len(item["violations"]))
        return
    before = json.loads((args.before / "summary.json").read_text())
    after = json.loads((args.after / "summary.json").read_text())
    summary = compare(before, after)
    args.output.write_text(json.dumps(summary, indent=2))
    for key, value in summary.items():
        if key == "violation_count":
            print(key, value)
            continue
        for field, score in value["scores"].items():
            print(
                f"{key:8} {field:13} n={value['n_tracks']:3} "
                f"{score['before_mean']:.4f} -> {score['after_mean']:.4f} "
                f"delta {score['paired_delta'] * 100:+.2f} pp "
                f"[{score['paired_95_percent'][0] * 100:+.2f}, "
                f"{score['paired_95_percent'][1] * 100:+.2f}] "
                f"matches {score['before_matches']}->{score['after_matches']}"
                f"/{score['reference']} worse {score['tracks_worse']}"
            )


if __name__ == "__main__":
    main()
