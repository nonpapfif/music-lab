"""Generate independent tone presets from a local recording, a description, or both."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from mantra_presets import save_vocal
from pedalboard.io import AudioFile
from qc_catalog import describe_chain
from qc_recipes import guitar_chains
from studio_presets import SYNTH_TEMPLATES, save_synth
from tone_common import normalized

if Path(__file__).parent.name == "tone-desk":
    sys.path.insert(0, str(Path(__file__).parent))
    from generate import digest
    from runtime_paths import MODEL_PYTHON, MUSIC, PROFILES, ROOT, SETS, music_input
else:
    from tone_set.generate import digest
    from tone_set.runtime_paths import MODEL_PYTHON, MUSIC, PROFILES, ROOT, SETS, music_input

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".aiff", ".aif", ".m4a", ".ogg"}
DOMAINS = {
    "Mantra": ("space", "echo", "brightness", "weight"),
    "QC": ("gain", "brightness", "weight", "space", "echo"),
    "MiniFreak": ("timbre", "brightness", "attack", "release"),
}
CONTROLS = {
    "space": ("dry", "room", "hall"),
    "echo": ("off", "on"),
    "brightness": ("dark", "bright"),
    "weight": ("thin", "full"),
    "gain": ("clean", "light", "medium", "heavy"),
    "timbre": tuple(SYNTH_TEMPLATES),
    "attack": ("slow", "fast"),
    "release": ("short", "long"),
}
MODEL_NAME = "Qwen2.5-7B-Instruct-4bit"


def find_recording(value: str) -> tuple[Path, dict[str, Any] | None]:
    direct = Path(value).expanduser()
    if direct.is_file():
        return direct.resolve(), next(
            (profile for path, profile in song_profiles() if path.samefile(direct)), None
        )
    needle = normalized(direct.stem if direct.suffix.lower() in AUDIO_EXTENSIONS else value)
    profiles = [
        (path, profile)
        for path, profile in song_profiles()
        if normalized(profile["title"]) == needle
    ]
    if profiles:
        return profiles[0]
    candidates = []
    for folder, dirs, files in os.walk(MUSIC):
        base = Path(folder)
        dirs[:] = [
            name
            for name in dirs
            if not name.startswith(".") and name not in {"__pycache__", "models", "sets"}
        ]
        for filename in files:
            path = base / filename
            if (
                path.suffix.lower() in AUDIO_EXTENSIONS
                and normalized(path.stem) == needle
                or (
                    filename == "input.flac"
                    and base.name == "reference"
                    and normalized(base.parent.name) == needle
                )
            ):
                candidates.append(path)
    if len(candidates) != 1:
        raise ValueError(
            "Recording name is ambiguous; choose a file."
            if candidates
            else "Recording was not found; choose a file."
        )
    return candidates[0], None


def song_profiles() -> list[tuple[Path, dict[str, Any]]]:
    profiles = []
    for entry in sorted((PROFILES / "songs").glob("*.json")):
        profile = json.loads(entry.read_text())
        path = music_input(profile["source"]) / "reference/input.flac"
        if path.is_file():
            profiles.append((path, profile))
    return profiles


def analyze(path: Path) -> dict[str, Any]:
    with AudioFile(str(path)) as audio:
        frame_count = audio.frames
        rate = audio.samplerate
        if frame_count < 1 or rate < 1:
            raise ValueError("Recording has no samples.")
        width = min(round(rate), frame_count)
        starts = np.linspace(0, frame_count - width, num=min(24, 1 + frame_count // width))
        rms = []
        high_ratios = []
        for start in starts:
            audio.seek(int(start))
            signal = audio.read(width)
            if not np.isfinite(signal).all():
                raise ValueError("Recording contains invalid samples.")
            power = float(np.mean(np.square(signal, dtype=np.float64)))
            if power < 1e-9:
                continue
            rms.append(10 * np.log10(power))
            spectrum = np.sum(np.abs(np.fft.rfft(signal * np.hanning(width))) ** 2, axis=0)
            split = round(2400 * width / rate)
            if np.sum(spectrum) > 0:
                high_ratios.append(float(np.sum(spectrum[split:]) / np.sum(spectrum)))
    if not rms or not high_ratios:
        raise ValueError("Recording has no measurable audio.")
    return {
        "path": str(path),
        "sha256": digest(path),
        "duration_seconds": round(frame_count / rate, 3),
        "rms_dbfs": round(float(np.median(rms)), 2),
        "high_band_power_ratio": round(float(np.median(high_ratios)), 5),
        "dynamics_db": round(float(np.percentile(rms, 90) - np.percentile(rms, 10)), 2),
    }


def interpret(channel: str, request: str) -> tuple[dict[str, str], list[str]]:
    if not request.strip():
        return {}, []
    domains = {key: CONTROLS[key] for key in DOMAINS[channel]}
    payload = {"channel": channel, "allowed": domains, "description": request}
    result = subprocess.run(
        [str(MODEL_PYTHON), str(ROOT / "interpret_model.py")],
        input=json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        check=False,
        capture_output=True,
        timeout=180,
    )
    if result.returncode:
        detail = result.stderr.strip().splitlines()[-1:] or ["No error details."]
        raise ValueError("The local language model could not interpret the request. " + detail[0])
    data = json.loads(result.stdout)
    if not isinstance(data, dict):
        raise TypeError("The local model did not return a tone object.")
    unsupported = data.pop("unsupported", [])
    if (
        not isinstance(unsupported, list)
        or any(not isinstance(item, str) for item in unsupported)
        or any(key not in domains or val not in domains[key] for key, val in data.items())
    ):
        raise ValueError("The local model returned unsupported tone controls.")
    return data, unsupported


def create(
    channel: str,
    title: str,
    recording: str,
    request: str,
    output: Path | None = None,
) -> Path:
    if not (recording.strip() or request.strip()):
        raise ValueError("Enter a reference recording or a tone description.")
    path, profile = find_recording(recording.strip()) if recording.strip() else (None, None)
    analyzed_path = path
    if path and path.parent.name == "reference":
        stem_name = {"Mantra": "vocals.flac", "QC": "guitar.flac", "MiniFreak": "piano.flac"}[
            channel
        ]
        if channel == "MiniFreak" and profile:
            stem_name = "organ.flac"
        stem = path.parent.parent / "FLAC" / stem_name
        if stem.is_file():
            analyzed_path = stem
    evidence = analyze(analyzed_path) if analyzed_path else {}
    if path:
        evidence["reference_path"] = str(path)
        evidence["reference_sha256"] = evidence["sha256"] if analyzed_path == path else digest(path)
        evidence["audio_role"] = "model-separated stem" if analyzed_path != path else "mix"
    if profile and path:
        source = json.loads((path.parent.parent / "source.json").read_text())
        if evidence["reference_sha256"] != source["sha256"]:
            raise ValueError("Reference audio differs from the song's recorded source.")
    intent, unsupported = interpret(channel, request)
    if request.strip() and not intent:
        raise ValueError("No supported tone direction was recognized.")
    label = title.strip() or (
        profile["title"]
        if profile
        else (
            path.parent.parent.name
            if path.name == "input.flac" and path.parent.name == "reference"
            else path.stem
        )
        if path
        else channel
    )
    label = re.sub(r"[^\w. -]", "-", label).strip(" .")[:55] or channel
    output = output or SETS / f"{label} {channel} {datetime.now():%Y-%m-%d %H-%M-%S-%f}"
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".studio-", dir=output.parent) as tmp:
        folder = Path(tmp) / channel
        folder.mkdir()
        high = evidence.get("high_band_power_ratio", 0.10)
        dynamics = evidence.get("dynamics_db", 11)
        if channel == "Mantra":
            reference_presets = None
            if profile:
                names = sorted({name for row in profile["cues"] for name in row[2:4] if name})
                bank = music_input(profile["vocal_bank"])
                reference_presets = {name: bank / f"{name}.xml" for name in names}
            assets = save_vocal(folder, label, intent, high, reference_presets)
        elif channel == "QC":
            assets = guitar_chains(label, intent, high, dynamics, profile)
        else:
            assets = save_synth(folder, label, intent, high, dynamics, profile)
        if channel == "QC":
            describe_chain(folder / "Quad Cortex Settings.md", assets)
        report = {
            "title": label,
            "channel": channel,
            "request": request,
            "interpretation_engine": MODEL_NAME if request.strip() else None,
            "interpretation": intent,
            "unsupported": unsupported,
            "audio": evidence,
            "song_profile": profile["title"] if profile else None,
            "assets": assets,
            "human_listening_verified": False,
            "hardware_verified": False,
        }
        (folder / "Generation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        folder.rename(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channel", choices=DOMAINS)
    parser.add_argument("--title", default="")
    parser.add_argument("--recording", default="")
    parser.add_argument("--description", default="")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(create(args.channel, args.title, args.recording, args.description, args.out))
