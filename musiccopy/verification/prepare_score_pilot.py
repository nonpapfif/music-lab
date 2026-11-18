"""Freeze local audio and independent note estimates for the real score pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import soundfile as sf

from musiccopy.runtime import ROOT, assets_root

WINDOWS = {"calibration": (16, 24), "holdout": (48, 56)}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def secondary_notes(
    run: Path, model_path: Path, part: str, output: str, instruments: list[str]
) -> None:
    import torch
    from muscriptor.events import NoteEndEvent
    from muscriptor.transcription_model import TranscriptionModel

    torch.set_num_threads(4)
    model = TranscriptionModel.load_model(model_path.resolve(strict=True))
    for window in WINDOWS:
        folder = run / "inputs" / window
        audio, rate = sf.read(folder / f"{part}.wav", dtype="float32", always_2d=True)
        notes = []
        for event in model.transcribe(
            (torch.from_numpy(audio.T.copy()), rate),
            instruments=instruments,
        ):
            if isinstance(event, NoteEndEvent):
                onset = event.start_event
                notes.append(
                    {
                        "pitch": onset.pitch,
                        "start_seconds": onset.start_time,
                        "end_seconds": event.end_time,
                    }
                )
        with (folder / output).open("x") as stream:
            stream.write(json.dumps({"notes": notes}) + "\n")


def prepare(source: Path, volume: Path, run: Path) -> None:
    volume = volume.resolve(strict=True)
    if not volume.is_mount() or not run.resolve().is_relative_to(volume):
        raise ValueError("The run must be on the mounted external volume")
    metadata = json.loads((source / "source.json").read_text())
    files = {
        "mix": source / "reference/input.flac",
        "guitar": source / "FLAC/guitar.flac",
        "keyboard": source / "FLAC/piano.flac",
        "bass": source / "FLAC/bass.flac",
    }
    hashes = {name: digest(path) for name, path in files.items()}
    if hashes["mix"] != metadata["sha256"]:
        raise ValueError("Recording hash differs from the recorded source")
    shape = {(sf.info(path).samplerate, sf.info(path).frames) for path in files.values()}
    if len(shape) != 1:
        raise ValueError("Source and stems have different sample rates or frame counts")
    run.mkdir(parents=True, exist_ok=False)
    (run / "scratch").mkdir()
    environment = {
        name: os.environ[name] for name in ("HOME", "PATH", "LANG") if name in os.environ
    }
    environment.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        PYTHONDONTWRITEBYTECODE="1",
        TMPDIR=str(run / "scratch"),
        NUMBA_CACHE_DIR=str(run / "scratch" / "numba"),
    )
    environment["MCOPY_ASSETS_ROOT"] = str(assets_root())
    network_denied = ["/usr/bin/sandbox-exec", "-p", "(version 1) (allow default) (deny network*)"]
    primary = sys.executable
    secondary = assets_root() / "environments/muscriptor/bin/python"
    weights = assets_root() / "models/transcription"
    tab_model = weights / "tabcnn-gpfx/tabcnn-gpfx.onnx"
    (piano_model,) = (weights / "muscriptor").rglob("model.safetensors")
    command: list[str | Path]
    for window, (start, end) in WINDOWS.items():
        folder = run / "inputs" / window
        folder.mkdir(parents=True)
        for name, path in files.items():
            with sf.SoundFile(path) as stream:
                rate = stream.samplerate
                stream.seek(start * rate)
                samples = stream.read((end - start) * rate, dtype="float32", always_2d=True)
                if len(samples) != (end - start) * rate:
                    raise ValueError("Incomplete source window")
            sf.write(folder / f"{name}.wav", samples, rate, subtype="FLOAT")
        for part in ("guitar", "keyboard", "bass"):
            command = [
                primary,
                "-m",
                "musiccopy.transcription.audio_worker",
                "transcribe",
                "--input",
                folder / f"{part}.wav",
                "--output",
                folder / f"{part}-primary.json",
                "--part",
                part,
            ]
            with (folder / f"{part}-primary.log").open("wb") as log:
                subprocess.run(
                    [*network_denied, *command],
                    cwd=ROOT,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        command = [
            secondary,
            "-m",
            "musiccopy.transcription.transcribe_tabcnn",
            "--input",
            folder / "guitar.wav",
            "--model",
            tab_model,
            "--output",
            folder / "tabcnn",
            "--start",
            "0",
            "--duration",
            str(end - start),
        ]
        with (folder / "guitar-reference.log").open("wb") as log:
            subprocess.run(
                [*network_denied, *command],
                cwd=ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        print(f"{window} primary and guitar reference complete", flush=True)
    with (run / "keyboard-reference.log").open("wb") as log:
        subprocess.run(
            [
                *network_denied,
                secondary,
                "-m",
                "musiccopy.verification.prepare_score_pilot",
                "--piano-reference",
                piano_model,
                "--run",
                run,
            ],
            cwd=ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    inputs = {
        str(path.relative_to(run)): digest(path)
        for path in sorted((run / "inputs").rglob("*"))
        if path.is_file()
    }
    (run / "recording.json").write_text(
        json.dumps(
            {
                "source_id": metadata["source_id"],
                "source_url": metadata["source_url"],
                "source_offset_seconds": metadata["source_start_seconds"],
                "windows_seconds": WINDOWS,
                "source_files_sha256": hashes,
                "frozen_inputs_sha256": inputs,
                "model_sha256": {
                    path.name: digest(path)
                    for path in (
                        weights / "guitar_v1_5.pth",
                        weights / "other_v1_5.pth",
                        weights / "bass_v2.pth",
                        tab_model,
                        piano_model,
                    )
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Frozen input evidence: {run / 'recording.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--volume", type=Path)
    parser.add_argument("--piano-reference", type=Path)
    parser.add_argument("--guitar-alternate", type=Path)
    args = parser.parse_args()
    if args.piano_reference:
        secondary_notes(
            args.run,
            args.piano_reference,
            "keyboard",
            "keyboard-reference.json",
            ["acoustic_piano", "electric_piano"],
        )
    elif args.guitar_alternate and args.volume:
        volume = args.volume.resolve(strict=True)
        if not volume.is_mount() or not args.run.resolve().is_relative_to(volume):
            raise ValueError("The run must be on the mounted external volume")
        secondary_notes(
            args.run,
            args.guitar_alternate,
            "guitar",
            "guitar-alternate.json",
            ["acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar"],
        )
        files = [args.run / "inputs" / window / "guitar-alternate.json" for window in WINDOWS]
        (args.run / "alternate-evidence.json").write_text(
            json.dumps({str(path.relative_to(args.run)): digest(path) for path in files}, indent=2)
            + "\n"
        )
    elif args.source and args.volume:
        prepare(args.source, args.volume, args.run)
    else:
        parser.error("Provide the source and mounted volume")


if __name__ == "__main__":
    main()
