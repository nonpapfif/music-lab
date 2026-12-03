"""Replay Studio's score stages on saved runs without changing the run.

From studio/: python -m research.score_loss ARRANGEMENT CLIP_DIR
The stem-onset metric reproduces the 2026-12-02 comparison (not ground truth).
The raw-model metric is one-to-one exact-pitch retention at 50 ms, no offset rule.
"""

import argparse
import copy
import json
from collections import Counter
from contextlib import ExitStack
from itertools import accumulate
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import librosa
import mido
import soundfile as sf

from acoustic.note_grid import NearestNoteGrid
from acoustic.note_model import NoteSpan
from acoustic.quality_fixture import Attack, note_metrics
from acoustic.source_midi import SourceMidiWriter
from arrangement import allocation
from arrangement.domain import Performer, Record, performing_parts
from arrangement.percussion_parts import performed_bars
from arrangement.playability import realize
from arrangement.score.clock import ScoreClock
from arrangement.score.performance import sounding_events


def midi_attacks(path: Path) -> dict[str, list[Attack]]:
    midi = mido.MidiFile(path)
    tempos = []
    for track in midi.tracks:
        tick = 0
        for message in track:
            tick += message.time
            if message.type == "set_tempo":
                tempos.append((tick, message.tempo))
    tempos = sorted(tempos) or [(0, 500000)]
    if tempos[0][0] != 0:
        tempos.insert(0, (0, 500000))

    def seconds(tick: int) -> float:
        elapsed = 0.0
        prior, tempo = tempos[0]
        for t, next_tempo in tempos[1:]:
            if t >= tick:
                break
            elapsed += mido.tick2second(t - prior, midi.ticks_per_beat, tempo)
            prior, tempo = t, next_tempo
        return float(elapsed + mido.tick2second(tick - prior, midi.ticks_per_beat, tempo))

    result = {}
    for track in midi.tracks:
        tick = 0
        attacks = []
        for message in track:
            tick += message.time
            if message.type == "note_on" and message.velocity and message.channel != 9:
                attacks.append(Attack(message.note, seconds(tick)))
        if attacks:
            result[track.name] = attacks
    return result


def xml_attack_counts(path: Path) -> dict[str, int]:
    score = ET.parse(path)
    names = {
        p.attrib["id"]: p.findtext("part-name", "") for p in score.findall("./part-list/score-part")
    }
    return {
        names[p.attrib["id"]]: sum(
            n.find("pitch") is not None and n.find("tie[@type='stop']") is None
            for n in p.findall("./measure/note")
        )
        for p in score.findall("./part")
    }


def summary(notes: list[Attack], onsets: list[float], reference: list[Attack]) -> Record:
    attacks = sorted({round(n.start, 3) for n in notes})
    matched = [min(abs(o - a) for a in attacks) for o in onsets] if attacks else []
    found = sum(d <= 0.06 for d in matched)
    valid = sum(any(abs(a - o) <= 0.06 for o in onsets) for a in attacks)
    return {
        "notes": len(notes),
        "attacks": len(attacks),
        "stem_attacks": len(onsets),
        "stem_attacks_found": found,
        "stem_attack_recall": found / max(1, len(onsets)),
        "attack_support": valid / max(1, len(attacks)),
        "raw_pitch_onset": note_metrics(reference, notes, 0.05),
    }


def row_attacks(rows: list[Record], source: Record) -> list[Attack]:
    notes: list[Attack] = []
    for row in rows:
        starts = source["timeline"][row["bar"] - 1]["cell_starts"]
        notes.extend(
            Attack(n, t)
            for t, cell, holds in zip(starts, row["cells"] or [], row["continuations"])
            for n in cell
            if n not in holds
        )
    return notes


def replay(
    source: Record,
    profile: Record,
    *,
    final_setups: dict[tuple[str, int], int] | None = None,
) -> tuple[list[Record], list[Record], list[Record]]:
    """Capture realization stages and optionally the final internal setup identities."""
    before_holds: list[Record] = []
    before_split: list[Record] = []
    maintain = allocation.maintain_holds
    split = allocation.split_guitar_voices

    def capture_holds(rows: list[Record]) -> None:
        before_holds.extend(copy.deepcopy(rows))
        maintain(rows)

    def capture_split(doc: Record, roster: list[Performer], rows: list[Record]) -> list[Record]:
        before_split.extend(copy.deepcopy(rows))
        return split(doc, roster, rows)

    with ExitStack() as stack:
        stack.enter_context(patch.object(allocation, "maintain_holds", capture_holds))
        stack.enter_context(patch.object(allocation, "split_guitar_voices", capture_split))
        if final_setups is not None:
            repair = allocation.enforce_live_frets
            cover = allocation.cover_sources

            def remember(rows: list[Record]) -> None:
                assert final_setups is not None
                final_setups.clear()
                final_setups.update(
                    {
                        (r["player"], r["bar"]): r["_setup_index"]
                        for r in rows
                        if r["status"] == "assigned"
                    }
                )

            def capture_repair(roster: list[Performer], rows: list[Record], enabled: bool) -> None:
                repair(roster, rows, enabled)
                remember(rows)

            def capture_cover(doc: Record, roster: list[Performer], rows: list[Record]) -> None:
                cover(doc, roster, rows)
                remember(rows)

            stack.enter_context(patch.object(allocation, "enforce_live_frets", capture_repair))
            stack.enter_context(patch.object(allocation, "cover_sources", capture_cover))
        final = allocation.arrange(source, profile)
    return before_holds, before_split, final


def playability_probe(
    source: Record, profile: Record, selected: list[Record]
) -> tuple[list[Record], list[Record], int]:
    """Replay the chosen setup without its phrase-level skill penalty (not reallocation)."""
    players = {p["id"]: Performer.from_record(p) for p in performing_parts(profile)}
    phrases = {p["id"]: p for p in source["phrases"]}
    range_only: list[Record] = []
    no_skill: list[Record] = []
    folds = 0
    for row in selected:
        player = players[row["player"]]
        setup = next(s for s in player.setups if s.instrument == row["instrument"])
        phrase = phrases[row["phrase"]]
        folds += sum(not setup.low <= a.pitch <= setup.high for a in row_attacks([phrase], source))
        group = [p for p in phrases.values() if p["bar"] == row["bar"]]
        rests = allocation.source_rests(group).get(setup.instrument, set())
        mapped_cells = []
        mapped_holds = []
        for i, (notes, held) in enumerate(zip(phrase["cells"], phrase["continuations"])):
            origins: dict[int, set[int]] = {}
            for note in notes if i not in rests else []:
                available = [p for p in range(setup.low, setup.high + 1) if (p - note) % 12 == 0]
                if available:
                    folded = min(available, key=lambda p: abs(p - note))
                    origins.setdefault(folded, set()).add(note)
            mapped_cells.append(list(origins))
            mapped_holds.append([p for p, ns in origins.items() if ns <= set(held)])
        range_only.append({**row, "cells": mapped_cells, "continuations": mapped_holds})
        choice = realize(
            {**phrase, "level": min(phrase["level"], setup.level)},
            player,
            setup,
            source["steps_per_beat"],
            rests,
        )
        if choice:
            no_skill.append({**row, "cells": choice.cells, "continuations": choice.continuations})
    return range_only, no_skill, folds


def measure(folder: Path, clips: Path) -> Record:
    report = json.loads((folder / "review.json").read_text())
    source, profile = report["source"], report["profile"]
    pre_hold, pre_split, final = replay(source, profile)
    if final != report["decisions"]:
        raise ValueError("Saved decisions differ from the current arrangement code")
    tracks = list(allocation.parts(source, profile, final))
    clock = ScoreClock.from_source(source, len(source["timeline"]))
    boundaries = list(accumulate((d for bar in clock.cell_lengths for d in bar), initial=0.0))
    bar_ends = list(accumulate(len(bar) for bar in clock.cell_lengths))
    rows = performed_bars(final)
    midi = midi_attacks(folder / "guide.mid")
    xml_counts = xml_attack_counts(folder / "score.musicxml")
    stages: Record = {}
    for part in ("guitar", "bass"):
        track = next(t for t in source["tracks"] if t["name"] == part)
        spans = [NoteSpan(**n) for n in track["model_notes"]]
        raw = [Attack(n.pitch, n.start) for n in spans]
        grid = NearestNoteGrid(
            [t for b in source["timeline"] for t in b["cell_starts"]],
            source["timeline"][-1]["end"],
            spans,
        )
        quantized = [Attack(pitch, t) for t, cell in grid.cells.items() for pitch in cell.attacks]
        filtered = [
            Attack(n.pitch, n.start) for n in SourceMidiWriter.quantized_spans(track["events"])
        ]
        phrases = [p for p in source["phrases"] if p["instrument"] == part]
        selected = [r for r in pre_hold if r["source_instrument"] == part]
        assigned = {r["phrase"] for r in selected if r["status"] == "assigned"}

        def assigned_rows(decisions: list[Record], part: str = part) -> list[Record]:
            return [
                r for r in decisions if r["source_instrument"] == part and r["status"] == "assigned"
            ]

        sounding = []
        for player, bars in tracks:
            for event in sounding_events(player, bars, final, clock):
                bar = next(i + 1 for i, end in enumerate(bar_ends) if event.start < end)
                row = rows[player["id"], bar]
                if row["source_instrument"] == part:
                    sounding.append(Attack(event.pitch, boundaries[event.start]))
        # The historical comparison selected player names containing "guitar" or "bass".
        guide = [a for name, notes in midi.items() if part in name.lower() for a in notes]
        y, sr = sf.read(clips / f"{part}.flac", always_2d=True)
        audio = librosa.resample(y.mean(1), orig_sr=sr, target_sr=22050)
        onsets = librosa.onset.onset_detect(
            y=audio, sr=22050, hop_length=256, units="time"
        ).tolist()
        range_only, neutral, folds = playability_probe(source, profile, assigned_rows(pre_hold))
        trace = {
            "raw_model": raw,
            "raw_midi": [
                a for notes in midi_attacks(folder / track["midi_path"]).values() for a in notes
            ],
            "nearest_grid": quantized,
            "spectral_filter": filtered,
            "ranked_source": row_attacks(phrases, source),
            "allocated_source": row_attacks([p for p in phrases if p["id"] in assigned], source),
            "realized": row_attacks(assigned_rows(pre_hold), source),
            "maintained_holds": row_attacks(assigned_rows(pre_split), source),
            "guitar_voicing": row_attacks(assigned_rows(final), source),
            "sounding_events": sounding,
            "guide_named_parts": guide,
        }
        stages[part] = {
            "grid_same_pitch_collisions": len(grid.collisions),
            "allocation_status": dict(Counter(r["status"] for r in selected)),
            "players": dict(Counter(r["player"] for r in assigned_rows(final))),
            "changes": dict(Counter(c for r in assigned_rows(pre_split) for c in r["changes"])),
            "stages": {name: summary(notes, onsets, raw) for name, notes in trace.items()},
            "playability_probe": {
                "source_attacks_outside_assigned_range": folds,
                "range_and_rest_only": summary(row_attacks(range_only, source), onsets, raw),
                "without_phrase_skill_penalty": summary(row_attacks(neutral, source), onsets, raw),
            },
        }
    return {
        "tempo": source["tempo"],
        "steps": source["steps_per_beat"],
        "parts": stages,
        "midi_notes_by_player": {name: len(notes) for name, notes in midi.items()},
        "xml_notes_by_player": xml_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arrangement", type=Path)
    parser.add_argument("clips", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.arrangement, args.clips), indent=2))


if __name__ == "__main__":
    main()
