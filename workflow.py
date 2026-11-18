"""Application use cases for source acquisition, edits and arrangement rendering."""

import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

from session_store import ROOT, Data, read, save
from studio_demo import demo_source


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


class Variant(TypedDict):
    id: str
    name: str
    files: list[str]
    players: list[str]
    source_revision: int
    analysis_id: str


def apply_edit(phrase: Data, cells: list[list[int]] | None, size: int) -> None:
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
    holds = []
    for i in range(size):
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


def arrange(folder: Path, state: Data, profile: Data, edits: list[Data]) -> Data:
    from engine import render_arrangement

    source = read(folder / state["source"])
    phrases = {(p["bar"], p["id"]): p for p in source["phrases"]}
    for edit in edits:
        phrase = phrases[(edit["bar"], edit["id"])]
        cells = edit["cells"]
        if cells is not None and (
            len(cells) != source.get("beats_per_bar", 4) * source.get("steps_per_beat", 1)
            or any(
                not isinstance(c, list)
                or len(c) > 32
                or any(type(n) is not int or not 0 <= n <= 127 for n in c)
                for c in cells
            )
        ):
            raise ValueError("Each step must contain valid MIDI pitches.")
        if type(edit["required"]) is not bool:
            raise ValueError("Required must be true or false.")
        apply_edit(phrase, cells, source.get("beats_per_bar", 4) * source.get("steps_per_beat", 1))
        phrase["required"] = edit["required"]
    if not isinstance(profile.get("players"), list) or not 1 <= len(profile["players"]) <= 16:
        raise ValueError("A lineup needs 1 to 16 performers.")
    with artifact_directory(folder) as path:
        key = path.name
        old = (folder / state["source"]).parent
        if "mix_path" in source:
            source["mix_path"] = os.path.relpath(old / source["mix_path"], path)
        for track in source.get("tracks", []):
            track["path"] = os.path.relpath(old / track["path"], path)
        render_arrangement(source, profile, path)
        save(path / "source.json", source)
        save(path / "profile.json", profile)
        files = [str(f.relative_to(path)) for f in sorted(path.rglob("*")) if f.is_file()]
        record: Variant = {
            "id": key,
            "name": profile["name"],
            "files": files,
            "players": [p["id"] for p in profile["players"]],
            "source_revision": state["revision"],
            "analysis_id": state["analysis_id"],
        }
        return {
            "revision": state["revision"] + 1,
            "source": f"{key}/source.json",
            "arrangements": [*state["arrangements"], record],
        }


def analyze(folder: Path, state: Data) -> Data:
    from audio_analysis import analyze_audio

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
                beats_per_bar=state["meter"],
                stems=stems,
                backend=state["backend"],
            )
            source["title"] = state["title"]
            save(path / "source.json", source)
            media = {"Reference": f"{path.name}/{source['mix_path']}"}
            for item in source.get("tracks", []):
                if item["path"] != source["mix_path"]:
                    media[item["name"]] = f"{path.name}/{item['path']}"
        return {
            "source": f"{path.name}/source.json",
            "analysis_id": path.name,
            "original_source": f"{path.name}/source.json",
            "media": media,
            "title": source["title"],
            "revision": state["revision"] + 1,
        }
