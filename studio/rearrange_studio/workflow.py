"""Application use cases for source acquisition, edits and arrangement rendering."""

import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

from rearrange_studio.demo import demo_source
from rearrange_studio.store import ROOT, Data, read, save


@contextmanager
def artifact_directory(folder: Path) -> Iterator[Path]:
    path = folder / uuid.uuid4().hex
    path.mkdir()
    completed = False
    try:
        yield path
        completed = True
    finally:
        if not completed:
            shutil.rmtree(path)


class Staff(TypedDict):
    owner: str
    name: str


def staff_map(profile: Data) -> dict[str, Staff]:
    from arrangement.domain import performing_parts

    return {
        f"P{i}": Staff(owner=p.get("owner") or p["id"], name=p["id"])
        for i, p in enumerate(performing_parts(profile), 1)
    }


class Variant(TypedDict):
    id: str
    name: str
    files: list[str]
    players: list[str]
    staves: dict[str, Staff]
    source_revision: int
    analysis_id: str


def apply_edit(phrase: Data, cells: list[list[int]] | None, size: int, audible: int) -> None:
    if cells and any(cells[audible:]):
        raise ValueError(
            f"Bar {phrase['bar']} has only {audible} audible grid steps. Leave padding empty."
        )
    previous = phrase["cells"]
    if previous == cells:
        return
    phrase.setdefault("original_cells", previous)
    original_states = phrase.get("cell_states", [])
    original_holds = phrase.get("continuations", [])
    changed = [
        i for i in range(size) if previous is None or cells is None or previous[i] != cells[i]
    ]
    phrase["musician_edited_steps"] = sorted(
        set(phrase.get("musician_edited_steps", [])) | set(changed)
    )
    states = []
    holds: list[list[int]] = []
    for i in range(size):
        if i >= audible:
            states.append("padding")
            holds.append([])
            continue
        notes = cells[i] if cells is not None else []
        fallback = "unknown" if cells is None else "pitched" if notes else "rest"
        states.append(
            original_states[i] if i not in changed and i < len(original_states) else fallback
        )
        old_hold = original_holds[i] if i < len(original_holds) and i not in changed else []
        holds.append(
            [n for n in old_hold if n in notes and (i == 0 or cells and n in cells[i - 1])]
        )
    phrase.update(cells=cells, cell_states=states, continuations=holds)
    if cells:
        phrase["level"] = max(phrase["level"], min(5, max(map(len, cells))))


def presets() -> dict[str, Data]:
    return {p.stem: read(p) for p in sorted((ROOT / "profiles").glob("*.json"))}


def reviewed_source(folder: Path, state: Data, edits: list[Data]) -> Data:
    from arrangement.score.clock import ScoreClock

    source = read(folder / state["source"])
    phrases = {(p["bar"], p["id"]): p for p in source["phrases"]}
    from arrangement.domain import bar_size

    clock = (
        ScoreClock.from_source(
            source, max(len(source.get("timeline", [])), max(p["bar"] for p in source["phrases"]))
        )
        if edits
        else None
    )
    for edit in edits:
        if (
            not isinstance(edit, dict)
            or not isinstance(edit.get("id"), str)
            or type(edit.get("bar")) is not int
        ):
            raise ValueError("Expected an edit with a phrase ID and bar.")
        phrase = phrases.get((edit["bar"], edit["id"]))
        if phrase is None or "cells" not in edit or "required" not in edit:
            raise ValueError("Unknown or incomplete phrase edit.")
        size = bar_size(source, phrase["bar"])
        cells = edit["cells"]
        if cells is not None and (
            not isinstance(cells, list)
            or len(cells) != size
            or any(
                not isinstance(c, list) or any(type(n) is not int or not 12 <= n <= 127 for n in c)
                for c in cells
            )
        ):
            raise ValueError("Each step must contain valid MIDI pitches.")
        if type(edit["required"]) is not bool:
            raise ValueError("Required must be true or false.")
        if clock:
            apply_edit(phrase, cells, size, len(clock.cell_lengths[phrase["bar"] - 1]))
        phrase["required"] = edit["required"]
    return source


def arrange(folder: Path, state: Data, profile: Data, source: Data | None = None) -> Data:
    from arrangement.engine import render_arrangement

    if source is None:
        source = read(folder / state["source"])
    # Also reject evidence saved by an earlier reanalysis that lost the prepared clock.
    if "prepared_reference" in state:
        for phrase in source["phrases"]:
            phrase.pop("guitar_technique_evidence", None)
    if not isinstance(profile.get("players"), list) or not 1 <= len(profile["players"]) <= 16:
        raise ValueError("A lineup needs 1 to 16 performers.")
    with artifact_directory(folder) as path:
        key = path.name
        old = (folder / state["source"]).parent
        if "mix_path" in source:
            source["mix_path"] = os.path.relpath(old / source["mix_path"], path)
        for track in source.get("tracks", []):
            for field in ("path", "midi_path"):
                if track.get(field):
                    track[field] = os.path.relpath(old / track[field], path)
        render_arrangement(source, profile, path)
        save(path / "source.json", source)
        save(path / "profile.json", profile)
        files = [str(f.relative_to(path)) for f in sorted(path.rglob("*")) if f.is_file()]
        record: Variant = {
            "id": key,
            "name": profile["name"],
            "files": files,
            "players": [p["id"] for p in profile["players"]],
            "staves": staff_map(profile),
            "source_revision": state["revision"],
            "analysis_id": state["analysis_id"],
        }
        return {
            "revision": state["revision"] + 1,
            "source": f"{key}/source.json",
            "arrangements": [*state["arrangements"], record],
        }


def analyze(folder: Path, state: Data) -> Data:
    from acoustic.analysis import analyze_audio

    with artifact_directory(folder) as path:
        if state.get("demo"):
            source = demo_source(path)
            media = {"Reference": f"{path.name}/reference.wav"}
        else:
            inputs = state["inputs"]
            stems = {name: folder / rel for name, rel in inputs["stems"].items()}
            source = analyze_audio(
                folder / inputs["mix"],
                path,
                bpm=state["bpm"],
                first_downbeat=state.get("first_downbeat"),
                steps_per_beat=state.get("steps_per_beat", 2),
                prepared_reference=state.get("prepared_reference"),
                prepared_input="prepared_reference" in state,
                beats_per_bar=state["meter"],
                stems=stems,
                backend=state["backend"],
                tsumugi_bass=state.get("tsumugi_bass", False),
                synth_pitch_ranker=state.get("synth_pitch_ranker", False),
                guitar_palm_mute=state.get("guitar_palm_mute") is True,
                guitar_mix_provenance=state.get("guitar_mix_provenance"),
                guitar_pull_off=state.get("guitar_pull_off") is True,
                synth_pitch_combined=state.get("synth_pitch_combined", False),
                tsumugi_guitar=state.get("tsumugi_guitar", False),
                # Sessions predating automatic synth selection retain their old decoder.
                tsumugi_synth=state.get("tsumugi_synth", False),
                tsumugi_keys=state.get("tsumugi_keys", False),
                meter_map=None if state.get("prepared_reference") else state.get("meter_map"),
            )
            source["title"] = state["title"]
            save(path / "source.json", source)
            media = {"Reference": f"{path.name}/{source['mix_path']}"}
            for item in source.get("tracks", []):
                if item["path"] != source["mix_path"]:
                    media[item["name"]] = f"{path.name}/{item['path']}"
        midi = {
            t["name"]: {"path": t["midi_path"], "kind": t.get("midi_kind", "candidate")}
            for t in source.get("tracks", [])
            if t.get("midi_path")
        }
        archive = {"id": path.name, "revision": state["revision"] + 1, "midi": midi}
        return {
            "source": f"{path.name}/source.json",
            "analysis_id": path.name,
            "analyses": [*state.get("analyses", []), archive],
            "original_source": f"{path.name}/source.json",
            "media": media,
            "title": source["title"],
            "revision": state["revision"] + 1,
        }
