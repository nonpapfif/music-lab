"""Build a song's three tone banks and cue sheet from its profile and local stems."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory

import numpy as np
from mantra_presets import build_mantra
from pedalboard.io import AudioFile
from qc_recipes import build_nolly
from studio_presets import build_synth
from tone_common import shifted

if Path(__file__).parent.name == "tone-desk":
    sys.path.insert(0, str(Path(__file__).parent))
    from runtime_paths import PROFILES, SETS, music_input
else:
    from tone_set.runtime_paths import PROFILES, SETS, music_input


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measure(path: Path, bounds: list[float], rate: float, frames: int) -> list[float]:
    with AudioFile(str(path)) as audio:
        if audio.samplerate != rate or audio.frames != frames:
            raise ValueError(f"Audio timing differs from the reference: {path}")
        levels = []
        for start, end in pairwise(bounds):
            count = round(end * rate) - round(start * rate)
            block = audio.read(count)
            if block.shape[1] != count or not np.isfinite(block).all():
                raise ValueError(f"Invalid audio near {start}s in {path}")
            power = float(np.mean(np.square(block, dtype=np.float64)))
            levels.append(round(10 * math.log10(max(1e-12, power)), 2))
        return levels


def clock(seconds: float) -> str:
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}:{rest:04.1f}"


def link(folder: str, name: str | None, suffix: str) -> str:
    return f"[{name}](<{folder}/{name}.{suffix}>)" if name else "—"


def build(profile_path: Path, output: Path, options: argparse.Namespace) -> None:
    profile = json.loads(profile_path.read_text())
    source_folder = music_input(profile["source"])
    source = json.loads((source_folder / "source.json").read_text())
    mix = source_folder / "reference/input.flac"
    if digest(mix) != source["sha256"]:
        raise ValueError("Reference audio differs from the song's recorded source")
    with AudioFile(str(mix)) as audio:
        rate, frames = audio.samplerate, audio.frames
    duration = frames / rate
    cues = profile["cues"]
    bounds = [float(cue[0]) for cue in cues] + [duration]
    if bounds[0] != 0 or any(a >= b for a, b in pairwise(bounds)):
        raise ValueError("Cue starts must cover the reference in increasing order from zero")
    paths = {"mix": mix}
    for part, second in profile["second_stems"].items():
        paths[part] = source_folder / "FLAC" / f"{part}.flac"
        paths[part + "_second"] = music_input(second)
    levels = {part: measure(path, bounds, rate, frames) for part, path in paths.items()}

    for channel in ("Mantra", "QC", "MiniFreak"):
        (output / channel).mkdir()
    voice_names = {name for row in cues for name in row[2:4] if name}
    for name in sorted(voice_names):
        edits = {"reverbActive": "false"} if options.no_vocal_reverb else {}
        build_mantra(
            music_input(profile["vocal_bank"]) / f"{name}.xml",
            output / "Mantra" / f"{name}.xml",
            edits,
        )
    for spec in profile["guitar"].values():
        edits = {**spec["settings"], "name": spec["name"]}
        amp_gain = ("cleanGain", "crunchGain", "rhythmGain", "leadGain")[int(edits["selectedAmp"])]
        edits[amp_gain] = str(shifted(float(edits[amp_gain]), options.guitar_gain))
        build_nolly(
            Path(profile["guitar_template"]),
            output / "QC" / (spec["name"] + ".xml"),
            edits,
        )
    for spec in profile["synth"].values():
        build_synth(spec, options.synth_cutoff, output / "MiniFreak")

    evidence = []
    rows = []
    for i, (start, label, lead, backing, guitar_role) in enumerate(cues):
        db = {k: v[i] for k, v in levels.items()}
        # Both model outputs must support a layer before it is suggested to the player.
        conservative = {p: min(db[p], db[p + "_second"]) for p in profile["second_stems"]}
        keys = max(("organ", "strings"), key=conservative.__getitem__)
        synth = profile["synth"][keys]["name"] if conservative[keys] >= db["mix"] - 29 else None
        guitar = (
            profile["guitar"][guitar_role]["name"]
            if conservative["guitar"] >= db["mix"] - 32
            else None
        )
        evidence.append(
            {
                "start_seconds": start,
                "end_seconds": bounds[i + 1],
                "section": label,
                "rms_dbfs": db,
                "lead": lead,
                "optional_backing": backing,
                "suggested_guitar": guitar,
                "suggested_keyboard": synth,
            }
        )
        cells = [
            f"{clock(start)}–{clock(bounds[i + 1])}",
            label,
            link("Mantra", lead, "xml"),
            link("Mantra", backing, "xml"),
            link("QC", guitar, "xml"),
            link("MiniFreak", synth, "mnfx"),
        ]
        rows.append("| " + " | ".join(cells) + " |")
    report = {
        "title": profile["title"],
        "source": source["source_url"],
        "reference_sha256": source["sha256"],
        "duration_seconds": duration,
        "files_measured": {name: str(path) for name, path in paths.items()},
        "profile": profile_path.name,
        "profile_sha256": digest(profile_path),
        "requested_tone": options.tone,
        "options": {
            "no_vocal_reverb": options.no_vocal_reverb,
            "guitar_gain_offset": options.guitar_gain,
            "synth_cutoff_offset": options.synth_cutoff,
        },
        "human_listening_verified": False,
        "hardware_verified": False,
        "cues": evidence,
    }
    (output / "effects.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    guide = Template(profile_path.with_suffix(".md").read_text()).substitute(
        cues="\n".join(rows),
        tone=options.tone or profile["title"],
    )
    (output / "Guide.md").write_text(guide)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("song", nargs="?", default="KICK BACK")
    parser.add_argument("--out", type=Path)
    phrases = json.loads((PROFILES / "tone-phrases.json").read_text())
    parser.add_argument("--tone", default="", help="Comma-separated choices: " + ", ".join(phrases))
    parser.set_defaults(no_vocal_reverb=False, guitar_gain=0.0, synth_cutoff=0.0)
    args = parser.parse_args()
    used = set()
    for phrase in args.tone.split(",") if args.tone else []:
        phrase = phrase.strip()
        if phrase not in phrases:
            parser.error("Unknown tone request. Choose from: " + ", ".join(phrases))
        key, value = phrases[phrase]
        if key in used:
            parser.error("Choose one tone request per channel")
        setattr(args, key, value)
        used.add(key)
    songs = {p.stem: p for p in (PROFILES / "songs").glob("*.json")}
    slug = re.sub(r"[\s_-]+", "-", args.song.strip().lower())
    if slug not in songs:
        parser.error("Available songs: " + ", ".join(sorted(songs)))
    target = args.out or SETS / f"{slug} {datetime.now():%Y-%m-%d %H-%M-%S-%f}"
    target = target.resolve()
    if target.exists():
        parser.error(f"Choose a new output folder: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".tone-") as tmp:
        staging = Path(tmp) / "set"
        staging.mkdir()
        build(songs[slug], staging, args)
        staging.rename(target)
    print(target / "Guide.md")


if __name__ == "__main__":
    main()
