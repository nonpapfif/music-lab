"""Freeze Slakh note/family labels and aligned separation inputs from round two."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pretty_midi
import soundfile as sf

from acoustic.file_identity import file_sha256
from research.arrangement_cover.evaluate import family

Record = dict[str, Any]


def label(program: int, drums: bool) -> str:
    if not drums and program in (52, 53, 54):
        return "choir"
    return family(program, drums)


def freeze(round2: Path, midi_root: Path, output: Path) -> None:
    """Reuse all 32 published validation/test tracks, including negative excerpts."""
    import yaml

    previous = json.loads((round2 / "frozen-dataset.json").read_text())
    records: list[Record] = []
    for row in previous["tracks"]:
        split, track = row["split"], row["track"]
        parent = round2 / "source" / split / track
        meta = parent / "metadata.yaml"
        if file_sha256(meta) != row["metadata_sha256"]:
            raise ValueError(f"Metadata changed: {meta}")
        midi = midi_root / split / track / "all_src.mid"
        score = pretty_midi.PrettyMIDI(str(midi))
        stems = yaml.safe_load(meta.read_text())["stems"]
        if len(stems) != len(score.instruments):
            raise ValueError(f"MIDI does not align with stem registry: {track}")
        start = row["excerpt_start_frame"] / 44100
        duration = row["excerpt_frames"] / 44100
        refs = []
        sources = []
        for (stem, info), inst in zip(sorted(stems.items()), score.instruments):
            if bool(info["is_drum"]) != inst.is_drum or (
                not inst.is_drum and info["program_num"] != inst.program
            ):
                raise ValueError(f"MIDI program does not align: {track}/{stem}")
            if not info["audio_rendered"]:
                continue
            source = parent / f"{stem}.flac"
            digest = file_sha256(source)
            if digest != row["source_hashes"][source.name]:
                raise ValueError(f"Stem changed: {source}")
            name = label(int(inst.program), inst.is_drum)
            wave, rate = sf.read(
                source, start=row["excerpt_start_frame"], frames=row["excerpt_frames"]
            )
            if rate != 44100 or len(wave) != row["excerpt_frames"]:
                raise ValueError(f"Stem clock mismatch: {source}")
            sources.append(
                {
                    "family": name,
                    "path": str(source),
                    "sha256": digest,
                    "rms": float(np.sqrt(np.mean(wave**2))),
                }
            )
            for note in inst.notes:
                if start <= note.start < start + duration:
                    refs.append(
                        {
                            "family": name,
                            "stem": stem,
                            "pitch": int(note.pitch),
                            "start": note.start - start,
                            "end": min(note.end - start, duration),
                        }
                    )
        rendered = round2 / "rendered" / split / track / "mixture.wav"
        mix_hash = file_sha256(rendered)
        run = round2 / "runs" / split / track
        separation: dict[str, str] = {}
        for model, prefix, targets in (
            ("bs-roformer-sw-fixed-installed", "sw", ("guitar", "piano", "other")),
            ("mvsep-mega-53", "mega", ("guitar", "piano", "keys", "synth", "organ")),
        ):
            directory = run / model
            job = json.loads((directory / "job.json").read_text())
            if job["input_sha256"] != mix_hash:
                raise ValueError(f"Separation input differs: {directory}")
            for target in targets:
                path = directory / f"{target}.wav"
                if not path.is_file():
                    raise ValueError(f"Missing separation output: {path}")
                separation[f"{prefix}-{target}"] = str(path)
        beats = score.get_beats()
        local = beats[(beats >= start) & (beats < start + duration)] - start
        tempo = float(60 / np.median(np.diff(local)))
        downbeats = score.get_downbeats()
        within = downbeats[(downbeats >= start) & (downbeats < start + duration)]
        downbeat = float(within[0] - start) if len(within) else float(local[0])
        records.append(
            {
                "split": split,
                "track": track,
                "midi": str(midi),
                "midi_sha256": file_sha256(midi),
                "metadata_sha256": file_sha256(meta),
                "source_start": start,
                "duration": duration,
                "bpm": tempo,
                "downbeat": downbeat,
                "beats": local.tolist(),
                "mixture": str(rendered),
                "mixture_sha256": mix_hash,
                "separation": separation,
                "separation_sha256": {k: file_sha256(Path(v)) for k, v in separation.items()},
                "sources": sources,
                "reference": sorted(refs, key=lambda n: n["start"]),
            }
        )
    with output.open("x") as f:
        json.dump(
            {
                "parent_manifest_sha256": file_sha256(round2 / "frozen-dataset.json"),
                "tracks": records,
            },
            f,
            indent=2,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round2", type=Path)
    parser.add_argument("midi_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    freeze(args.round2, args.midi_root, args.output)


if __name__ == "__main__":
    main()
