"""Build additive known-answer mixtures and score Studio stage artifacts.

Input manifest entries specify aligned mono/stereo WAV/FLAC sources and note labels.
All generated audio, references, run manifests and results belong outside the repository.
"""

from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from collections import defaultdict
from itertools import accumulate
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from acoustic.note_grid import NearestNoteGrid
from acoustic.note_model import NoteSpan
from acoustic.quality_fixture import Attack, note_metrics
from acoustic.source_midi import SourceMidiWriter
from arrangement.domain import performing_parts
from arrangement.percussion_parts import performed_bars
from arrangement.score.clock import ScoreClock
from research.live_separation_conditions import crowd_noise, rms, room, stereo
from research.score_loss import midi_attacks, row_attacks
from research.separation_benchmark import RATE, Audio, si_sdr
from stem_separation.runtime import file_sha256

Record = dict[str, Any]
TARGETS = ("guitar", "keys", "synth")
KEYBOARD = {"keys", "piano", "synth"}
ONSET_TOLERANCE = 0.05 + 1e-9


def read(path: Path) -> Record:
    return json.loads(path.read_text())


def write(path: Path, data: Record) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def audio(path: Path) -> Audio:
    data, rate = sf.read(path, dtype="float64", always_2d=True)
    if rate != RATE or not len(data) or not np.isfinite(data).all():
        raise ValueError(f"Invalid source: {path}")
    return stereo(data)


def with_level(data: Audio, level: float) -> Audio:
    if rms(data) <= 1e-10 or level <= 0:
        raise ValueError("A known source must have nonzero energy")
    return data * (level / rms(data))


def mix_sources(
    sources: dict[str, Audio], condition: str, audience: Audio | None = None
) -> tuple[dict[str, Audio], Audio, Audio]:
    """Preserve exact additive waveforms for separation SDR; no codec or dynamic gain."""
    if not sources or len({a.shape for a in sources.values()}) != 1:
        raise ValueError("Sources must share a fixed sample clock")
    if condition not in ("studio", "live-real", "live-synthetic"):
        raise ValueError(f"Unknown mixture condition: {condition}")
    refs = {k: room(v) if condition != "studio" else v.copy() for k, v in sources.items()}
    music = np.sum(list(refs.values()), axis=0)
    level = rms(music) * 10 ** (-12 / 20)
    if condition == "live-real":
        if audience is None or audience.shape != music.shape:
            raise ValueError("The audience clip must match the source clock")
        noise = with_level(audience, level)
    elif condition == "live-synthetic":
        noise = crowd_noise(len(music), level)
    else:
        noise = np.zeros_like(music)
    mixture = music + noise
    gain = min(1.0, 0.9 / max(1e-12, float(np.max(np.abs(mixture)))))
    return {k: v * gain for k, v in refs.items()}, mixture * gain, noise * gain


def prepare(spec: Path, destination: Path) -> None:
    """Build all frozen conditions from explicitly aligned source files."""
    document = read(spec)
    destination.mkdir(parents=True, exist_ok=False)
    items: list[Record] = []
    for entry in document["items"]:
        for name, digest in entry.get("aligned_sha256", {}).items():
            if file_sha256(Path(entry["sources"][name])) != digest:
                raise ValueError(f"Source checksum mismatch: {entry['id']}/{name}")
        components = {k: audio(Path(v)) for k, v in entry["sources"].items()}
        audience = audio(Path(entry["audience"]))
        for condition in document["conditions"]:
            refs, mixture, noise = mix_sources(components, condition, audience)
            ident = f"{entry['id']}-{condition}"
            folder = destination / ident
            folder.mkdir()
            paths = {}
            for name, data in {**refs, "mix": mixture, "noise": noise}.items():
                path = folder / f"{name}.wav"
                sf.write(path, data, RATE, subtype="FLOAT")
                paths[name] = {"path": str(path), "sha256": file_sha256(path)}
            items.append(
                {
                    **entry,
                    "id": ident,
                    "case": entry["id"],
                    "condition": condition,
                    "files": paths,
                    "frames": len(mixture),
                    "mix_rms": rms(mixture),
                    "noise_rms": rms(noise),
                }
            )
    write(destination / "manifest.json", {"spec_sha256": file_sha256(spec), "items": items})


def metric(
    reference: list[Record],
    estimated: list[Record],
    *,
    offset: bool = False,
    fingering: bool = False,
) -> Record:
    """Maximum-cardinality 50 ms exact-pitch matching, optional offset/string/fret."""
    a = [Attack(n["pitch"], n["start"]) for n in reference]
    b = [Attack(n["pitch"], n["start"]) for n in estimated]
    if not offset and not fingering:
        return note_metrics(a, b, ONSET_TOLERANCE)
    count = 0
    for p in {n.pitch for n in a} & {n.pitch for n in b}:
        left = [n for n in reference if n["pitch"] == p]
        right = [n for n in estimated if n["pitch"] == p]
        valid = np.array(
            [
                [
                    abs(x["start"] - y["start"]) <= ONSET_TOLERANCE
                    and (
                        not offset
                        or abs(x["end"] - y["end"])
                        <= max(0.05, 0.2 * (x["end"] - x["start"])) + 1e-9
                    )
                    and (
                        not fingering
                        or (x["string"], x["fret"]) == (y.get("string"), y.get("fret"))
                    )
                    for y in right
                ]
                for x in left
            ]
        )
        rows, cols = linear_sum_assignment(~valid)
        count += int(valid[rows, cols].sum())
    return {
        "reference": len(a),
        "estimated": len(b),
        "matches": count,
        "precision": count / max(1, len(b)),
        "recall": count / max(1, len(a)),
        "f1": 2 * count / max(1, len(a) + len(b)),
    }


def family(name: str) -> str:
    return "keyboard" if name in KEYBOARD else name


def source_part(name: str) -> str:
    return "keys" if name == "piano" else name


def xml_notes(
    path: Path,
    clock: ScoreClock,
    tempo: float,
    staff: str | None = None,
) -> list[tuple[str, int, Record]]:
    """Parse written attacks on the exact saved piecewise grid (including pickups)."""
    steps = clock.steps
    bar_starts = list(accumulate((sum(bar) for bar in clock.cell_lengths), initial=0.0))
    result = []
    for part in ET.parse(path).findall("./part"):
        name = staff or part.attrib["id"]
        divisions = 1
        for index, measure in enumerate(part.findall("measure")):
            divisions = int(measure.findtext("attributes/divisions", str(divisions)))
            bounds = list(accumulate(clock.cell_lengths[index], initial=bar_starts[index]))
            lengths = clock.cell_lengths[index]
            ticks = [0]
            for cell in range(len(lengths)):
                if len(lengths) == clock.beats * clock.steps:
                    boundary = ticks[-1] + divisions // steps
                else:
                    boundary = max(
                        ticks[-1] + 1, round(sum(lengths[: cell + 1]) * tempo / 60 * divisions)
                    )
                ticks.append(boundary)
            tick = last = 0
            for child in measure:
                duration = int(child.findtext("duration", "0"))
                if child.tag in ("backup", "forward"):
                    tick += duration if child.tag == "forward" else -duration
                if child.tag != "note":
                    continue
                onset = last if child.find("chord") is not None else tick
                if child.find("chord") is None:
                    last = tick
                    tick += duration
                if child.find("pitch") is None or child.find("tie[@type='stop']") is not None:
                    continue
                if onset not in ticks:
                    raise ValueError(f"Written attack not on saved grid: {path} bar {index + 1}")
                step = ticks.index(onset)
                pitch_step = child.findtext("pitch/step", "")
                pitch = (
                    12 * (1 + int(child.findtext("pitch/octave", "0")))
                    + {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[pitch_step]
                    + int(child.findtext("pitch/alter", "0"))
                )
                if step >= len(bounds) - 1:
                    raise ValueError(
                        f"Written attack outside audible clock: {path} bar {index + 1}"
                    )
                note: Record = {"pitch": pitch, "start": bounds[step]}
                string = child.findtext("notations/technical/string")
                fret = child.findtext("notations/technical/fret")
                if string is not None and fret is not None:
                    note.update(string=int(string), fret=int(fret))
                result.append((name, index + 1, note))
    return result


def stages(review: Record, folder: Path) -> dict[str, dict[str, list[Record]]]:
    """Use saved source/decision identities, actual guide and written score, not player labels."""
    source, profile, decisions = review["source"], review["profile"], review["decisions"]
    clock = ScoreClock.from_source(source, len(source["timeline"]))
    ledger: dict[str, dict[str, list[Record]]] = defaultdict(lambda: defaultdict(list))

    def add(part: str, stage: str, notes: list[Record]) -> None:
        ledger[source_part(part)][stage].extend(notes)
        if family(part) == "keyboard":
            ledger["keyboard"][stage].extend(notes)

    for track in source["tracks"]:
        add(track["name"], "raw", track["model_notes"])
        if track["name"] in KEYBOARD | {"guitar"}:
            spans = [NoteSpan(**n) for n in track["model_notes"]]
            grid = NearestNoteGrid(
                [t for bar in source["timeline"] for t in bar["cell_starts"]],
                source["timeline"][-1]["end"],
                spans,
            )
            add(
                track["name"],
                "nearest_grid",
                [{"pitch": p, "start": t} for t, cell in grid.cells.items() for p in cell.attacks],
            )
            add(
                track["name"],
                "spectral_filter",
                [
                    {"pitch": n.pitch, "start": n.start}
                    for n in SourceMidiWriter.quantized_spans(track["events"])
                ],
            )
    for name, rows in (
        ("phrases", source["phrases"]),
        ("arranged", [r for r in decisions if r["status"] == "assigned"]),
    ):
        key = "instrument" if name == "phrases" else "source_instrument"
        for row in rows:
            events = [{"pitch": n.pitch, "start": n.start} for n in row_attacks([row], source)]
            add(row[key], name, events)
            if name == "arranged" and row[key] == row["instrument"] == "guitar":
                add("guitar", "native_arranged", events)
    physical = performed_bars(decisions)
    assigned: dict[tuple[str, int], list[Record]] = defaultdict(list)
    for row in decisions:
        if row["status"] == "assigned":
            assigned[(row["player"], row["bar"])].append(row)

    def credit(player: str, bar: int, note: Record, stage: str) -> None:
        row = physical.get((player, bar))
        if not row:
            return
        options = assigned[(player, bar)]
        candidates = {source_part(r["source_instrument"]) for r in options}
        if len(candidates) > 1:
            matches = {
                source_part(r["source_instrument"])
                for r in options
                if any(
                    n.pitch == note["pitch"] and abs(n.start - note["start"]) < 0.001
                    for n in row_attacks([r], source)
                )
            }
            if matches:
                candidates = matches
        if len(candidates) == 1:
            part = next(iter(candidates))
            if part == "guitar" and stage == "tab" and row["instrument"] != "guitar":
                return
            add(part, stage, [note])
            if part == row["instrument"] == "guitar" and stage in ("score", "guide"):
                add(part, "native_" + stage, [note])
        elif candidates and candidates <= KEYBOARD:
            ledger["keyboard"][stage].append(note)
            ledger["ambiguous"][stage].append(note)
        else:
            ledger["ambiguous"][stage].append(note)

    staff_names = {f"P{i}": p["id"] for i, p in enumerate(performing_parts(profile), 1)}
    for staff, bar, note in xml_notes(folder / "score.musicxml", clock, source["tempo"]):
        credit(staff_names[staff], bar, note, "score")
    for path in sorted((folder / "parts").glob("*.tab.musicxml")):
        staff = path.name.split(".")[0]
        for _, bar, note in xml_notes(path, clock, source["tempo"], staff=staff):
            credit(staff_names[staff], bar, note, "tab")
    bar_starts = list(accumulate((sum(bar) for bar in clock.cell_lengths), initial=0.0))
    for player, notes in midi_attacks(folder / "guide.mid").items():
        for attack in notes:
            bar = bisect_right(bar_starts, attack.start + 1e-4)
            credit(player, bar, {"pitch": attack.pitch, "start": attack.start}, "guide")
    return ledger


def evaluate(item: Record, folder: Path, individual: bool = False) -> Record:
    for name, file in item["files"].items():
        if file_sha256(Path(file["path"])) != file["sha256"]:
            raise ValueError(f"Frozen source checksum mismatch: {item['id']}/{name}")
    result: Record = {}
    refs = item["notes"]
    ledger = stages(read(folder / "review.json"), folder)
    pairs = [
        ("guitar", refs["guitar"]),
        ("keyboard", refs["keys"] + refs["synth"]),
    ]
    if individual:
        pairs.extend((("keys", refs["keys"]), ("synth", refs["synth"])))
    for instrument, reference in pairs:
        current = ledger[instrument]
        result[instrument] = {
            stage: metric(reference, current.get(stage, []))
            for stage in (
                "raw",
                "nearest_grid",
                "spectral_filter",
                "phrases",
                "arranged",
                "guide",
                "score",
            )
        }
        result[instrument]["raw_offset"] = metric(reference, current.get("raw", []), offset=True)
        result[instrument]["raw_pitch_class"] = metric(
            [{**n, "pitch": n["pitch"] % 12} for n in reference],
            [{**n, "pitch": n["pitch"] % 12} for n in current.get("raw", [])],
        )
        if instrument == "guitar":
            for stage in ("native_arranged", "native_score"):
                result[instrument][stage] = metric(reference, current.get(stage, []))
            result[instrument]["tab"] = metric(reference, current.get("tab", []))
            result[instrument]["tab_exact"] = metric(
                reference, current.get("tab", []), fingering=True
            )
    return {"id": item["id"], "stages": result, "ledger": ledger}


def separation_metrics(reference: Audio, estimate: Audio) -> Record:
    if reference.shape != estimate.shape:
        raise ValueError("Reference and estimate clocks differ")
    error = float(np.sum((reference - estimate) ** 2))
    scale_invariant = si_sdr(reference, estimate)
    return {
        "sdr": float(10 * np.log10(np.sum(reference**2) / max(error, 1e-18))),
        "si_sdr": scale_invariant if np.isfinite(scale_invariant) else None,
        "estimate_rms": rms(estimate),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("spec", type=Path)
    prep.add_argument("destination", type=Path)
    score = sub.add_parser("score")
    score.add_argument("manifest", type=Path)
    score.add_argument("item")
    score.add_argument("folder", type=Path)
    score.add_argument("output", type=Path)
    score.add_argument("--individual", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.spec, args.destination)
    else:
        item = next(i for i in read(args.manifest)["items"] if i["id"] == args.item)
        write(args.output, evaluate(item, args.folder, args.individual))


if __name__ == "__main__":
    main()
