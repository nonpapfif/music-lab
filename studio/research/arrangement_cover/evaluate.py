"""Compare arrangements on identical excerpts of Slakh2100 Redux MIDI.

Run from studio with PYTHONPATH=. and the Studio development interpreter.
The corpus is external to Git; split membership comes from the Redux release.
"""

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pretty_midi

from acoustic.difficulty import assess_difficulty
from acoustic.structure import rank_phrases
from arrangement.allocation import arrange, parts
from arrangement.domain import Performer, Record, performing_parts
from arrangement.percussion_parts import performed_bars
from arrangement.playability import drum_limbs_fit
from arrangement.score.clock import ScoreClock
from arrangement.score.performance import sounding_events

CORE = {"keys", "guitar", "bass", "drums", "synth", "vocals"}
COVER = {"keys", "guitar", "synth"}


def family(program: int, drums: bool) -> str:
    if drums:
        return "drums"
    return (
        "keys",
        "bells",
        "organ",
        "guitar",
        "bass",
        "strings",
        "strings",
        "brass",
        "woodwind",
        "woodwind",
        "synth",
        "pad",
        "sound effects",
        "plucked",
        "bells",
        "sound effects",
    )[program // 8]


def midi_source(path: Path, bars: int = 12) -> Record | None:
    song = pretty_midi.PrettyMIDI(str(path))
    if any(s.numerator != 4 or s.denominator != 4 for s in song.time_signature_changes):
        return None
    beats = song.get_beats()
    if len(beats) < bars * 4 + 1:
        return None
    beats = beats[: bars * 4 + 1]
    if abs(float(beats[0])) > 0.05:
        return None
    boundaries = np.array(
        [a + (b - a) * i / 4 for a, b in itertools.pairwise(beats) for i in range(4)] + [beats[-1]]
    )
    tempo = float(60 / np.median(np.diff(beats)))
    if not 4 <= tempo <= 300:
        return None
    timeline = [
        {
            "bar": bar + 1,
            "start": float(boundaries[bar * 16]),
            "end": float(boundaries[(bar + 1) * 16]),
            "beats": beats[bar * 4 : bar * 4 + 4].tolist(),
            "cell_starts": boundaries[bar * 16 : (bar + 1) * 16].tolist(),
        }
        for bar in range(bars)
    ]
    phrases: list[Record] = []
    reference: list[Record] = []
    for index, instrument in enumerate(song.instruments):
        name = family(instrument.program, instrument.is_drum)
        identity = f"{name}_{index + 1}"
        role = {"drums": "drums", "bass": "bass", "guitar": "pulse"}.get(name, "harmony")
        cells: list[set[int]] = [set() for _ in boundaries[:-1]]
        attacks: list[set[int]] = [set() for _ in cells]
        for note in instrument.notes:
            if not 12 <= note.pitch <= 127 or not 0 <= note.start < boundaries[-1]:
                continue
            start = int(np.argmin(abs(boundaries - note.start)))
            if start >= len(cells):
                continue
            end = min(len(cells), max(start + 1, int(np.argmin(abs(boundaries - note.end)))))
            if instrument.is_drum:
                end = start + 1
            attacks[start].add(note.pitch)
            for step in range(start, end):
                cells[step].add(note.pitch)
            reference.append(
                {
                    "line": identity,
                    "family": name,
                    "pitch": note.pitch,
                    "onset": note.start,
                    "step": start,
                }
            )
        if not any(cells):
            continue
        for bar in range(bars):
            start = bar * 16
            end = start + 16
            notes = [sorted(c) for c in cells[start:end]]
            holds = [sorted(c - a) for c, a in zip(cells[start:end], attacks[start:end])]
            level, difficulty = assess_difficulty(
                notes,
                holds,
                boundaries[start:end].tolist(),
                float(boundaries[end]),
                beats[bar * 4 : bar * 4 + 4].tolist(),
                role,
            )
            phrases.append(
                {
                    "id": f"{identity}:{bar + 1}",
                    "bar": bar + 1,
                    "instrument": identity,
                    "role": role,
                    "level": level,
                    "difficulty": difficulty,
                    "required": False,
                    "cells": notes,
                    "continuations": holds,
                    "cell_states": ["pitched" if c else "rest" for c in notes],
                    # MIDI lacks acoustic prominence: use equal source levels.
                    "relative_bar_db": -12,
                    "bar_rms_dbfs": -24,
                }
            )
    nonband = sum(r["family"] not in CORE for r in reference)
    if nonband < 20:
        return None
    rank_phrases(phrases, timeline)
    return {
        "title": path.parent.name,
        "tempo": tempo,
        "beats_per_bar": 4,
        "steps_per_beat": 4,
        "timeline": timeline,
        "phrases": phrases,
        "reference": reference,
        "midi_path": str(path),
    }


def match_count(ref: list[float], est: list[float], tolerance: float) -> int:
    """Maximum one-to-one chronological matching for one pitch or pitch class."""
    i = j = matched = 0
    ref, est = sorted(ref), sorted(est)
    while i < len(ref) and j < len(est):
        difference = est[j] - ref[i]
        if abs(difference) <= tolerance + 1e-9:
            matched += 1
            i += 1
            j += 1
        elif difference < 0:
            j += 1
        else:
            i += 1
    return matched


def physical_attacks(
    source: Record, profile: Record, rows: list[Record]
) -> set[tuple[str, int, int]]:
    """Actual staff attacks, not unassigned source cells or merely ledger claims."""
    tracks = list(parts(source, profile, rows))
    clock = ScoreClock.from_source(source, len(tracks[0][1]))
    return {
        (player["id"], e.start, e.pitch)
        for player, bars in tracks
        for e in sounding_events(player, bars, rows, clock)
    }


def playability_violations(source: Record, profile: Record, rows: list[Record]) -> list[str]:
    performers = {p["id"]: Performer.from_record(p) for p in performing_parts(profile)}
    actual = performed_bars(rows)
    errors = []
    gear: set[tuple[str, int]] = set()
    for (name, bar), row in sorted(actual.items()):
        player = performers[name]
        setup = next(
            s
            for s in player.setups
            if s.instrument == row["instrument"] and s.equipment == row["equipment"]
        )
        if setup.equipment:
            key = setup.equipment, bar
            if key in gear:
                errors.append(f"{name}:{bar}: shared equipment conflict")
            gear.add(key)
        for distance in range(1, player.switch_rest_bars + 1):
            earlier = actual.get((name, bar - distance))
            if earlier and earlier["instrument"] != setup.instrument:
                errors.append(f"{name}:{bar}: switch without idle bars")
        for i, (cell, shape) in enumerate(zip(row["cells"], row["technique"])):
            fail = len(cell) > setup.polyphony or any(
                not setup.low <= n <= setup.high for n in cell
            )
            if setup.instrument in ("keys", "synth"):
                hands = shape["hands"]
                fail |= sorted(n for h in hands for n in h) != sorted(cell)
                fail |= any(
                    len(h) > 5 or (h and max(h) - min(h) > (9 if setup.level < 3 else 12))
                    for h in hands
                )
            elif setup.instrument in ("guitar", "bass"):
                fingers = shape["string_fret"]
                tuning = (
                    (64, 59, 55, 50, 45, 40) if setup.instrument == "guitar" else (43, 38, 33, 28)
                )
                fail |= len({s for s, _ in fingers}) != len(cell)
                fail |= any(
                    tuning[s - 1] + f != n or f > (21 if setup.instrument == "guitar" else 24)
                    for n, (s, f) in zip(cell, fingers)
                )
                frets = [f for _, f in fingers if f]
                fail |= bool(frets and max(frets) - min(frets) > (3 if setup.level < 3 else 5))
                if setup.instrument == "guitar":
                    # Independently count separate fretting positions. A barre cannot
                    # cross a played string at a lower fret (including an open string).
                    positions = 0
                    for fret in set(frets):
                        strings = sorted(s for s, f in fingers if f == fret)
                        positions += 1 + sum(
                            any(left < s < right and f < fret for s, f in fingers)
                            for left, right in itertools.pairwise(strings)
                        )
                    fail |= positions > 4
            elif setup.instrument == "drums":
                fail |= not drum_limbs_fit(set(cell))
            elif setup.instrument == "vocals":
                fail |= len(cell) > 1
            if fail:
                errors.append(f"{name}:{bar}:{i}: physical shape")
    return errors


def metrics(source: Record, rows: list[Record], profile: Record) -> Record:
    reference = source["reference"]
    families = {r["line"]: r["family"] for r in reference}
    refs: dict[tuple[str, int], list[float]] = defaultdict(list)
    quantized: Counter[tuple[str, int, int]] = Counter()
    for note in reference:
        line, pitch = note["line"], note["pitch"]
        key_pitch = pitch if note["family"] in CORE else pitch % 12
        refs[line, key_pitch].append(note["onset"])
        quantized[line, note["step"], key_pitch] += 1

    estimated: dict[tuple[str, int], list[float]] = defaultdict(list)
    est_grid: Counter[tuple[str, int, int]] = Counter()
    # Validate the actual playable staff provides every counted note.
    attacks = physical_attacks(source, profile, rows)
    starts = [0]
    for bar in source["timeline"]:
        starts.append(starts[-1] + len(bar["cell_starts"]))
    for row in rows:
        if row["status"] != "assigned":
            continue
        line = row["source_instrument"]
        if line not in families:
            continue
        core = families[line] in CORE
        if not core and row["instrument"] not in COVER:
            continue
        bar = row["bar"]
        holds = row["continuations"] or [[] for _ in row["cells"]]
        for i, (cell, held) in enumerate(zip(row["cells"], holds)):
            for pitch in set(cell) - set(held):
                if (row["player"], starts[bar - 1] + i, pitch) not in attacks:
                    continue
                key_pitch = pitch if core else pitch % 12
                estimated[line, key_pitch].append(source["timeline"][bar - 1]["cell_starts"][i])
                est_grid[line, (bar - 1) * 16 + i, key_pitch] += 1
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    family_counts: dict[str, Counter[str]] = defaultdict(Counter)
    source_counts: dict[str, Counter[str]] = defaultdict(Counter)

    def counters(line: str) -> tuple[Counter[str], Counter[str], Counter[str]]:
        family = families[line]
        group = "core" if family in CORE else "nonband"
        return groups[group], family_counts[family], source_counts[line]

    grid_matches = quantized & est_grid
    for (line, pitch), times in refs.items():
        exact = match_count(times, estimated[line, pitch], 0.05)
        for counter in counters(line):
            counter["reference"] += len(times)
            counter["50ms_matches"] += exact
    for (line, pitch), times in estimated.items():
        for counter in counters(line):
            counter["estimated"] += len(times)
    for (line, _, _), count in grid_matches.items():
        for counter in counters(line):
            counter["grid_matches"] += count
    # Per-line contour recall: both adjacent original melody attacks survived in the same line.
    attacks_by_line: dict[str, dict[int, int]] = defaultdict(dict)
    for note in reference:
        if note["family"] not in CORE:
            prior = attacks_by_line[note["line"]].get(note["step"], 0)
            attacks_by_line[note["line"]][note["step"]] = max(prior, note["pitch"])
    for line, top_line in attacks_by_line.items():
        positions = sorted(top_line)
        for a, b in itertools.pairwise(positions):
            for counter in counters(line):
                counter["transitions"] += 1
                counter["matched_transitions"] += bool(
                    grid_matches[line, a, top_line[a] % 12]
                    and grid_matches[line, b, top_line[b] % 12]
                )
    return {
        **{key: dict(counts) for key, counts in groups.items()},
        "families": {key: dict(counts) for key, counts in family_counts.items()},
        "sources": {key: dict(counts) for key, counts in source_counts.items()},
    }


def run(root: Path, profile: Record, split: str, count: int, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    results: list[Record] = []
    for path in sorted((root / split).glob("Track*/all_src.mid")):
        source = midi_source(path)
        if not source:
            continue
        rows = arrange(source, profile)
        item = {
            "track": path.parent.name,
            "metrics": metrics(source, rows, profile),
            "violations": playability_violations(source, profile, rows),
        }
        results.append(item)
        (output / f"{path.parent.name}.json").write_text(
            json.dumps({"source": source, "decisions": rows}, indent=1)
        )
        if len(results) == count:
            break
    (output / "summary.json").write_text(json.dumps(results, indent=2))
    if len(results) != count:
        raise RuntimeError(f"Only {len(results)} eligible tracks in {split}")
    for group in ("nonband", "core"):
        scores = [item["metrics"][group] for item in results]
        rates = [s.get("grid_matches", 0) / s["reference"] for s in scores]
        exact = [s.get("50ms_matches", 0) / s["reference"] for s in scores]
        print(
            group,
            "grid mean/std",
            np.mean(rates),
            np.std(rates),
            "50ms mean/std",
            np.mean(exact),
            np.std(exact),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", type=Path, default=Path("profiles/band-live.json"))
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    run(args.root, json.loads(args.profile.read_text()), args.split, args.count, args.output)


if __name__ == "__main__":
    main()
