"""Controlled same-clock mixtures and held-out separation/transcription comparisons."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import yaml

from acoustic.note_model import BasicPitch

from . import basic, tsumugi
from .evaluate import run_item
from .prepare import SLAKH_BASE, digest, download

RATE = 44100
COHORTS = ("slakh", "slakh-keys", "slakh-synth")
PRODUCT_SETTINGS = {
    "guitar": "frame=0.47,onset=0.7,min=7",
    "synth": "frame=0.2,onset=0.7,min=10",
    "keyboard": basic.DEFAULT.name,
    "bass": basic.DEFAULT.name,
}


def category(item: dict[str, Any]) -> str:
    if item["part"] != "keyboard":
        return str(item["part"])
    program = item["program"] // 8
    return {0: "piano", 2: "organ", 10: "synth-lead", 11: "synth-pad"}[program]


def separation_target(kind: str) -> tuple[str, str]:
    if kind in {"guitar", "bass", "piano"}:
        return "bs-roformer-sw-fixed-installed", kind
    return "mvsep-mega-53", "synth" if kind.startswith("synth-") else kind


def read_window(path: Path, start: int, frames: int) -> np.ndarray:
    signal, rate = sf.read(path, start=start, frames=frames, dtype="float32", always_2d=True)
    if rate != RATE or len(signal) != frames:
        raise ValueError(f"Frozen source does not cover complete sample window: {path}")
    return signal.mean(axis=1)


def make_mix(tracks: list[np.ndarray]) -> tuple[np.ndarray, float]:
    if len(tracks) < 2 or len({x.shape for x in tracks}) != 1:
        raise ValueError("A mixture needs aligned, equally sized sources")
    mix = np.sum(tracks, axis=0, dtype=np.float64)
    if not np.isfinite(mix).all():
        raise ValueError("Non-finite mixture samples")
    gain = min(1.0, 0.95 / max(float(np.max(np.abs(mix))), 1e-12))
    return np.column_stack((mix * gain, mix * gain)), gain


def prepare(root: Path) -> None:
    plan_path = root / "separated-plan.json"
    if plan_path.exists():
        raise FileExistsError("The separated plan is immutable; use the existing plan")
    rows = [
        i
        for ds in COHORTS
        for i in json.loads((root / f"{ds}-manifest.json").read_text())
        if i["split"] == "test"
    ]
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in rows:
        groups.setdefault(item["group"], []).append(item)
    selected = []
    for kind, count in (
        ("guitar", 3),
        ("synth-lead", 3),
        ("synth-pad", 3),
        ("piano", 2),
        ("organ", 2),
        ("bass", 2),
    ):
        candidates = sorted(
            (i for i in rows if category(i) == kind and len(i["reference"]) >= 10),
            key=lambda i: i["id"],
        )
        random.Random(f"20261203/separated/{kind}").shuffle(candidates)
        used: set[str] = set()
        for item in candidates:
            if item["group"] in used:
                continue
            frames = sf.info(item["source"]).frames
            start = round(item["offset"] * RATE)
            target = read_window(Path(item["source"]), 0, frames)
            tracks = [target]
            sources = [{"id": item["id"], "path": item["source"], "sha256": item["source_sha256"]}]
            # Only one selected stem from each other broad family. No additional
            # same-family part can create unlabeled reference notes in the target.
            for family in ("guitar", "bass", "keyboard"):
                if family == item["part"]:
                    continue
                for other in sorted(groups[item["group"]], key=lambda i: i["id"]):
                    if other["part"] != family:
                        continue
                    source = Path(other["original_source"])
                    if sf.info(source).frames < start + frames:
                        continue
                    audio = read_window(source, start, frames)
                    if np.sqrt(np.mean(audio**2)) < 1e-4:
                        continue
                    tracks.append(audio)
                    sources.append(
                        {"id": other["id"], "path": str(source), "sha256": digest(source)}
                    )
                    break
            if len(tracks) < 2:
                continue
            # A rendered drum stem adds a realistic rhythm distractor while
            # remaining outside the guitar/bass/keyboard reference families.
            original = Path(item["original_source"])
            metadata = yaml.safe_load((original.parent.parent / "metadata.yaml").read_text())
            drums = next(
                (
                    name
                    for name, data in sorted(metadata["stems"].items())
                    if data["is_drum"] and data["audio_rendered"]
                ),
                None,
            )
            if drums:
                drum = original.parent / f"{drums}.flac"
                url = item["audio_url"].rsplit("/", 1)[0] + f"/{drums}.flac"
                if not url.startswith(SLAKH_BASE + "/"):
                    raise ValueError("Unexpected dataset URL")
                # Use a separate copy, not the frozen source directories.
                if not drum.exists():
                    drum = download(url, root / "separated" / "drums" / item["group"] / drum.name)
                if sf.info(drum).frames >= start + frames:
                    tracks.append(read_window(drum, start, frames))
                    sources.append({"id": drums, "path": str(drum), "sha256": digest(drum)})
            directory = root / "separated" / item["id"]
            directory.mkdir(parents=True, exist_ok=True)
            mixture = directory / "mix.flac"
            mixed, gain = make_mix(tracks)
            sf.write(mixture, mixed, RATE, subtype="PCM_24")
            model, stem = separation_target(kind)
            selected.append(
                {
                    "item": item,
                    "category": kind,
                    "model": model,
                    "target": stem,
                    "mix": str(mixture),
                    "mix_sha256": digest(mixture),
                    "frames": frames,
                    "source_offset_samples": start,
                    "mix_gain": gain,
                    "sources": sources,
                }
            )
            used.add(item["group"])
            print(f"Prepared {kind} {item['id']} from {len(tracks)} sources", flush=True)
            if len(used) == count:
                break
        if len(used) != count:
            raise ValueError(f"Insufficient eligible frozen test items for {kind}")
    plan_path.write_text(json.dumps(selected, indent=2) + "\n")


def load_plan(root: Path, include_bass: bool) -> list[dict[str, Any]]:
    return [
        row
        for row in json.loads((root / "separated-plan.json").read_text())
        if include_bass or row["category"] != "bass"
    ]


def separate(root: Path, deadline: float, include_bass: bool) -> None:
    for row in load_plan(root, include_bass):
        if time.monotonic() >= deadline:
            return
        directory = Path(row["mix"]).parent
        reference = directory / "recording" / "manifest.json"
        output = directory / "bundle"
        if (output / "manifest.json").exists():
            continue
        if not reference.exists():
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "recording_timeline",
                    str(reference.parent),
                    "--title",
                    row["item"]["id"],
                    "--input",
                    row["mix"],
                    "--bpm",
                    "120",
                    "--first-downbeat",
                    "0",
                ],
                check=True,
            )
        if digest(Path(row["mix"])) != row["mix_sha256"]:
            raise ValueError("Mixture identity changed")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "stem_analysis",
                "separate",
                str(reference),
                str(output),
                "--model",
                row["model"],
                "--targets",
                row["target"],
            ],
            check=True,
        )
        print(f"Separated {row['item']['id']}", flush=True)


def separated_item(row: dict[str, Any]) -> dict[str, Any]:
    bundle = Path(row["mix"]).parent / "bundle"
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest["frames"] != row["frames"] or manifest["sample_rate"] != RATE:
        raise ValueError("Separation changed the frozen sample clock")
    source = bundle / manifest["stems"][row["target"]]["path"]
    if sf.info(source).frames != row["frames"]:
        raise ValueError("Separated waveform length mismatch")
    return {
        **row["item"],
        "dataset": "separated",
        "source": str(source),
        "source_sha256": digest(source),
    }


def score_separated(
    root: Path, model: str, deadline: float, include_bass: bool, weights: Path | None
) -> None:
    runner: Any = None
    if model == "basic":
        runner = BasicPitch()
    elif model == "tsumugi":
        runner = tsumugi.Runner()
    elif model == "muscriptor":
        from muscriptor import TranscriptionModel

        if weights is None:
            raise ValueError("MuScriptor requires --weights")
        weight_hash = digest(weights)
        runner = TranscriptionModel.load_model(weights, device="mps")
    for row in load_plan(root, include_bass):
        if time.monotonic() >= deadline:
            return
        if model == "tabcnn" and row["category"] != "guitar":
            continue
        if not (Path(row["mix"]).parent / "bundle/manifest.json").exists():
            continue
        item = separated_item(row)
        folder = root / "runs" / "separated" / model
        if model == "muscriptor":
            from .muscriptor_eval import evaluate_item

            evaluate_item(item, runner, weight_hash, folder / item["id"])
        else:
            if model == "basic":
                family = "synth" if row["category"].startswith("synth-") else item["part"]
                settings = list(dict.fromkeys([basic.DEFAULT.name, PRODUCT_SETTINGS[family]]))
            elif model == "tsumugi":
                source = row["item"]
                selection = json.loads(
                    (root / "runs" / source["dataset"] / "tsumugi/selections.json").read_text()
                )[source["part"]]
                settings = list(dict.fromkeys([selection["default"], selection["selected"]]))
            else:
                settings = ["default"]
            run_item(model, item, settings, runner, folder)
        print(f"Scored separated {model} {item['id']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "action", choices=["prepare", "separate", "basic", "tsumugi", "tabcnn", "muscriptor"]
    )
    parser.add_argument("--minutes", type=float, default=35)
    parser.add_argument("--include-bass", action="store_true")
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if not 0 < args.minutes <= 45:
        parser.error("--minutes must be positive and at most 45")
    deadline = time.monotonic() + args.minutes * 60
    if args.action == "prepare":
        prepare(args.root)
    elif args.action == "separate":
        separate(args.root, deadline, args.include_bass)
    else:
        score_separated(args.root, args.action, deadline, args.include_bass, args.weights)


if __name__ == "__main__":
    main()
