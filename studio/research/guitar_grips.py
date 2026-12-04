"""Audit saved guitar TABs and evaluate the experimental comfort policy offline."""

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from arrangement.allocation import arrange, parts
from arrangement.domain import Record
from arrangement.guitar_fingering import MODEL_SHA256, Shape, position, width
from arrangement.percussion_parts import performed_bars
from arrangement.score.clock import ScoreClock
from arrangement.score.notation import score_xml
from arrangement.score.tablature import tab_xml
from research.guitar_grip_policy import candidate, stretch_mm
from research.tab_strings import (
    ROOT,
    assert_physical_nonregression,
    digest,
    metrics,
    performed,
)


def geometry(entries: list[Shape], prior: int | None = None) -> tuple[Record, int | None]:
    widths = [width(shape) for shape in entries if shape]
    mm = [stretch_mm(shape) for shape in entries if shape]
    jumps = []
    for shape in entries:
        pos = position(shape)
        if pos is not None and prior is not None:
            jumps.append(abs(pos - prior))
        prior = pos
    return {
        "active": len(widths),
        "wide": sum(w > 2 for w in widths),
        "width_sum": sum(widths),
        "max_width": max(widths, default=0),
        "stretch_mm_sum": sum(mm),
        "max_stretch_mm": max(mm, default=0),
        "transitions": len(jumps),
        "jump_sum": sum(jumps),
        "large_jumps": sum(j > 5 for j in jumps),
        "max_jump": max(jumps, default=0),
    }, prior


def summarize(rows: list[Record]) -> Record:
    result: Record = {}
    for k in geometry([])[0]:
        values = [r[k] for r in rows]
        result[k] = max(values, default=0) if k.startswith("max_") else sum(values)
    result.update(
        wide_rate=result["wide"] / max(1, result["active"]),
        mean_width=result["width_sum"] / max(1, result["active"]),
        mean_stretch_mm=result["stretch_mm_sum"] / max(1, result["active"]),
        mean_jump=result["jump_sum"] / max(1, result["transitions"]),
        large_jump_rate=result["large_jumps"] / max(1, result["transitions"]),
    )
    return result


def bar_geometry(source: Record, profile: Record, decisions: list[Record]) -> list[Record]:
    physical = performed_bars(decisions)
    size = max(len(source.get("timeline", [])), max(p["bar"] for p in source["phrases"]))
    clock = ScoreClock.from_source(source, size)
    result = []
    for player, _ in parts(source, profile, decisions):
        if not any(
            setup["instrument"] == "guitar" for setup in [player, *player.get("alternates", [])]
        ):
            continue
        prior = None
        for bar, durations in enumerate(clock.cell_lengths, 1):
            row = physical.get((player["id"], bar))
            entries: list[Shape] = (
                [tuple(map(tuple, t["string_fret"])) for t in row["technique"][: len(durations)]]
                if row and row["instrument"] == "guitar"
                else [()] * len(durations)
            )
            stats, prior = geometry(entries, prior)
            result.append({"player": player["id"], "bar": bar, **stats})
    return result


def reference_geometry(source: Record, notes: list[Record]) -> list[Record]:
    """Use annotated sounding intervals, splitting at the saved source's bar boundaries."""
    rows = []
    prior = None
    for bar in source["timeline"]:
        start, end = bar["start"], bar["end"]
        active = [n for n in notes if n["start"] < end and n["end"] > start]
        points = sorted(
            {start, end} | {n[k] for n in active for k in ("start", "end") if start < n[k] < end}
        )
        entries: list[Shape] = [
            tuple((n["string"], n["fret"]) for n in active if n["start"] <= t < n["end"])
            for t in points[:-1]
        ]
        stats, prior = geometry(entries, prior)
        rows.append({"player": "reference", "bar": bar["bar"], **stats})
    return rows


def xml_geometry(xml: bytes) -> list[Record]:
    """Count actual printed onset groups, including tie starts and stops."""
    result = []
    for part in ET.fromstring(xml).findall("part"):
        prior = None
        for m in part.findall("measure"):
            groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
            cursor = last = 0
            for e in m:
                duration = int(e.findtext("duration", "0"))
                if e.tag == "backup":
                    cursor -= duration
                elif e.tag == "forward":
                    cursor += duration
                elif e.tag == "note":
                    if e.find("chord") is None:
                        last = cursor
                        cursor += duration
                    groups[last]  # Retain rests as a break in the position sequence.
                    if e.find("notations/technical/string") is not None:
                        groups[last].append(
                            (
                                int(e.findtext("notations/technical/string", "0")),
                                int(e.findtext("notations/technical/fret", "0")),
                            )
                        )
            stats, prior = geometry([tuple(v) for _, v in sorted(groups.items())], prior)
            result.append({"player": part.get("id"), "bar": int(m.get("number", "0")), **stats})
    return result


def compare(source: Record, profile: Record, base: list[Record]) -> tuple[Record, list[Record]]:
    final = candidate(source, profile, base)
    assert len(base) == len(final)
    for a, b in zip(base, final):
        if a["instrument"] != "guitar" or a.get("cover_performance") or a.get("shared_cover"):
            assert a == b
        assert {k: v for k, v in a.items() if k not in {"technique", "cells", "changes"}} == {
            k: v for k, v in b.items() if k not in {"technique", "cells", "changes"}
        }
    attack_base, physical_base = performed(source, base, profile)
    attack_final, physical_final = performed(source, final, profile)
    assert_physical_nonregression(physical_base, physical_final)
    # Note omissions must be genuine subsets of previously performed attacks, not timing changes.
    before = {(n["pitch"], n["start"], n["end"]) for n in attack_base}
    after = {(n["pitch"], n["start"], n["end"]) for n in attack_final}
    assert after <= before
    bars_base = bar_geometry(source, profile, base)
    bars_final = bar_geometry(source, profile, final)
    report = {
        "base": {**summarize(bars_base), "attacks": len(attack_base), "hard": physical_base},
        "candidate": {
            **summarize(bars_final),
            "attacks": len(attack_final),
            "hard": physical_final,
        },
        "bar_rows": [
            {"variant": variant, **r}
            for variant, rows in (("base", bars_base), ("candidate", bars_final))
            for r in rows
        ],
    }
    return report, final


def package(item: Record, out: Path) -> Record:
    path = Path(item["review"])
    assert digest(path) == item["sha256"]
    saved = json.loads(path.read_text())
    source, profile, base = (saved[k] for k in ("source", "profile", "decisions"))
    report, final = compare(source, profile, base)
    out.mkdir()
    xml_rows: list[Record] = []
    for i, track in enumerate(parts(source, profile, final), 1):
        player = track[0]
        if player["instrument"] != "guitar":
            continue
        original = path.parent / "parts" / f"P{i}.tab.musicxml"
        assert original.exists()
        generated = tab_xml(
            score_xml(
                source["title"],
                source["tempo"],
                [track],
                final,
                source,
                part_only=True,
                share_layers=profile.get("share_keyboard_layers", False),
            ),
            "guitar",
        )
        (out / f"P{i}.tab.musicxml").write_bytes(generated)
        for variant, data in (("base", original.read_bytes()), ("candidate", generated)):
            xml_rows.extend(
                {"variant": variant, **r, "player": player["id"]} for r in xml_geometry(data)
            )
    report.update(
        id=item["id"],
        review_sha256=item["sha256"],
        xml_base=summarize([r for r in xml_rows if r["variant"] == "base"]),
        xml_candidate=summarize([r for r in xml_rows if r["variant"] == "candidate"]),
        xml_rows=xml_rows,
    )
    return report


def independent(item: Record, root: Path) -> Record:
    location = (
        root / "review/eg-run/grid4" / item["piece"]
        if item["cohort"] == "egset12"
        else root / "independent/grid4/sources" / item["id"]
    )
    for key in ("source", "label"):
        assert digest(Path(item[key])) == item[f"{key}_sha256"]
    path = location / "source.json"
    source = json.loads(path.read_text())
    assert source["mix_sha256"] == item["source_sha256"] and source["steps_per_beat"] == 4
    assert any(
        p.get("guitar_string_evidence", {}).get("model_sha256") == MODEL_SHA256
        for p in source["phrases"]
    )
    reference = item["reference"]
    ref_rows = reference_geometry(source, reference)
    result = {
        "id": item["id"],
        "cohort": item["cohort"],
        "player": item["player"],
        "source_sha256": item["source_sha256"],
        "label_sha256": item["label_sha256"],
        "analysis_sha256": digest(path),
        "reference_bar_rows": ref_rows,
        "reference_geometry": summarize(ref_rows),
    }
    for name in ("band-live", "six-piece"):
        profile = json.loads((ROOT / "profiles" / f"{name}.json").read_text())
        base = arrange(source, profile)
        report, final = compare(source, profile, base)
        for variant, rows in (("base", base), ("candidate", final)):
            notes, _ = performed(source, rows, profile)
            report[variant].update(metrics(reference, notes))
            with patch("research.tab_strings.TOLERANCE", 0.1):
                report[variant]["100ms"] = metrics(reference, notes)
        result[name] = report
    return result


def paired(rows: list[Record], profile: str, metric: str) -> Record:
    a = [r[profile]["base"][metric] for r in rows]
    b = [r[profile]["candidate"][metric] for r in rows]
    good = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not good:
        return {"n": 0, "undefined_base": a.count(None), "undefined_candidate": b.count(None)}
    base, final = np.array(good).T
    delta = final - base
    rng = np.random.default_rng(20261205)
    ci = np.percentile(rng.choice(delta, (4000, len(delta))).mean(axis=1), [2.5, 97.5])
    return {
        "n": len(good),
        "undefined_base": a.count(None),
        "undefined_candidate": b.count(None),
        "base": float(base.mean()),
        "candidate": float(final.mean()),
        "base_sd": float(base.std()),
        "candidate_sd": float(final.std()),
        "delta": float(delta.mean()),
        "ci95": ci.tolist(),
        "better_equal_worse": [
            int((delta > 0).sum()),
            int((delta == 0).sum()),
            int((delta < 0).sum()),
        ],
    }


def write_csv(path: Path, rows: list[Record]) -> None:
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("tune", "test"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    frozen = json.loads(args.frozen.read_text())
    manifest = Path(frozen["manifest"])
    assert digest(manifest) == frozen["manifest_sha256"]
    root = manifest.parent.parent
    packages = []
    for item in frozen["packages"]:
        if item["split"] != args.split:
            continue
        r = package(item, args.output / item["id"])
        for field in ("bar_rows", "xml_rows"):
            write_csv(args.output / item["id"] / f"{field}.csv", r.pop(field))
        packages.append(r)
        print(item["id"], r["base"]["wide"], r["candidate"]["wide"], flush=True)
    (args.output / "packages.json").write_text(json.dumps(packages, indent=2))
    results = []
    for item in json.loads(manifest.read_text()):
        if item["id"] not in frozen[args.split]:
            continue
        r = independent(item, root)
        write_csv(args.output / f"{item['id']}-reference.csv", r.pop("reference_bar_rows"))
        for profile in ("band-live", "six-piece"):
            write_csv(args.output / f"{item['id']}-{profile}.csv", r[profile].pop("bar_rows"))
        results.append(r)
        (args.output / "independent.json").write_text(json.dumps(results, indent=2))
        print(
            item["id"],
            r["band-live"]["base"]["tab_f1"],
            r["band-live"]["candidate"]["tab_f1"],
            flush=True,
        )
    summary = {}
    for cohort in sorted({r["cohort"] for r in results}):
        subset = [r for r in results if r["cohort"] == cohort]
        summary[cohort] = {
            p: {
                m: paired(subset, p, m)
                for m in (
                    "tab_f1",
                    "conditional_exact",
                    "pitch_f1",
                    "tab_interval_f1",
                    "wide_rate",
                    "mean_jump",
                )
            }
            for p in ("band-live", "six-piece")
        }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
