"""Freeze, separate, predict, and score the prospective multi-engine synth panel."""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import soundfile as sf

from acoustic.media import decode
from acoustic.note_model import BasicPitch
from audio_transcription import inspect_stems
from musiccopy.runtime import assets_root

from .metrics import score
from .synth_panel_data import (
    CLASSES,
    ENGINES,
    FRAMES,
    RATE,
    SECONDS,
    digest,
    performance,
    soundfont,
    write_json,
    write_midi,
)

GAP = 2 * RATE
MODELS = ("basic", "tsumugi")
METRICS = ("onset", "offset")
CONDITIONS = ("clean", "separated")


def verify(path: Path, sha256: str) -> Path:
    if digest(path) != sha256:
        raise ValueError(f"Frozen asset changed: {path}")
    return path


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def expected_ids() -> set[str]:
    return {
        f"{engine}-{kind}-{patch}-{rep}"
        for engine in ENGINES
        for kind in CLASSES
        for patch in range(2)
        for rep in range(2)
    }


def backing(
    row: dict[str, Any], config: dict[str, Any], folder: Path
) -> tuple[np.ndarray, dict[str, Any]]:
    beat = 60 / row["bpm"]
    tonic = row["tonic"]
    rng = np.random.default_rng(int.from_bytes(row["id"].encode(), "little") % 2**64)
    guitar, bass = [], []
    drums = np.zeros(FRAMES)
    for i in range(int(9.8 / beat)):
        start = 0.35 + i * beat
        root = tonic + (0, 5, 7, 0)[(i // 4) % 4]
        for interval in (0, 4, 7):
            onset = round(start + interval * 0.003, 3)
            guitar.append(
                {
                    "start": onset,
                    "end": round(onset + 0.56 * beat, 3),
                    "pitch": 48 + root + interval,
                    "velocity": 77,
                }
            )
        bass.append(
            {
                "start": round(start, 3),
                "end": round(start + 0.78 * beat, 3),
                "pitch": 31 + root,
                "velocity": 85,
            }
        )
        size = round(RATE * 0.16)
        time = np.arange(size) / RATE
        hit = (
            np.sin(2 * np.pi * (48 * time + 1.5 * (1 - np.exp(-time * 35)))) * np.exp(-time * 25)
            if i % 2 == 0
            else rng.normal(size=size) * np.exp(-time * 34) * 0.55
        )
        location = round(start * RATE)
        drums[location : location + size] += hit
    instruments = []
    files = {}
    for name, program, notes in (("guitar", 25, guitar), ("bass", 33, bass)):
        audio = soundfont(Path(config["renderer"]), Path(config["bank"]), program, notes)
        if np.max(np.abs(audio)) >= 1:
            raise ValueError("Backing SoundFont render clipped")
        audio /= max(float(np.sqrt(np.mean(audio**2))), 1e-9)
        instruments.append(audio)
        midi = folder / f"{name}.mid"
        write_midi(midi, notes)
        files[name] = {"program": program, "midi": str(midi), "sha256": digest(midi)}
    drums /= max(float(np.sqrt(np.mean(drums**2))), 1e-9)
    mixed = instruments[0] * np.array([0.9, 0.55]) + instruments[1] * 0.7 + drums[:, None] * 0.45
    return mixed, files


def freeze(root: Path) -> None:
    if (root / "frozen.json").exists():
        raise FileExistsError("Panel already frozen")
    config = read(root / "assets.json")
    rows = [row for engine in ENGINES for row in read(root / engine / "manifest.json")]
    if {row["id"] for row in rows} != expected_ids() or len(rows) != len(expected_ids()):
        raise ValueError("Incomplete or duplicate panel")
    mixture_folder = root / "mixtures"
    mixture_folder.mkdir()
    chunks: list[np.ndarray] = []
    mixtures = []
    for row in rows:
        source = verify(Path(row["source"]), row["source_sha256"])
        verify(Path(row["label"]), row["label_sha256"])
        if row["state"].get("state"):
            verify(Path(row["state"]["state"]), row["state"]["state_sha256"])
        reference, tonic, bpm = performance(row["id"], row["class"])
        if (reference, tonic, bpm) != (row["reference"], row["tonic"], row["bpm"]):
            raise ValueError("Performance generator does not match frozen render")
        audio, rate = sf.read(source, dtype="float64", always_2d=True)
        if rate != RATE or audio.shape != (FRAMES, 2) or not np.isfinite(audio).all():
            raise ValueError("Invalid render")
        if row["rep"] != 0:
            continue
        folder = mixture_folder / row["id"]
        folder.mkdir()
        other, backing_files = backing(row, config, folder)
        backing_gain = float(np.sqrt(np.mean(audio**2) / np.mean(other**2)))
        mix = audio + backing_gain * other
        gain = min(1.0, 0.95 / float(np.max(np.abs(mix))))
        backing_path = folder / "backing.wav"
        sf.write(backing_path, other * backing_gain * gain, RATE, subtype="FLOAT")
        path = folder / "mix.wav"
        sf.write(path, mix * gain, RATE, subtype="PCM_24")
        # Concatenate the quantized mixtures, with fixed two-second guards.
        chunk, _ = sf.read(path, dtype="float64", always_2d=True)
        mixtures.append(
            {
                "id": row["id"],
                "start_frame": len(chunks) // 2 * (FRAMES + GAP),
                "frames": FRAMES,
                "mix": str(path),
                "mix_sha256": digest(path),
                "backing": str(backing_path),
                "backing_sha256": digest(backing_path),
                "backing_midi": backing_files,
                "backing_gain": backing_gain,
                "common_gain": gain,
            }
        )
        chunks.extend((chunk, np.zeros((GAP, 2))))
    mixture = root / "panel-mix.flac"
    sf.write(mixture, np.concatenate(chunks), RATE, subtype="PCM_24")
    write_json(
        root / "frozen.json",
        {
            "items": rows,
            "mixtures": mixtures,
            "mix": str(mixture),
            "mix_sha256": digest(mixture),
            "frames": len(chunks) // 2 * (FRAMES + GAP),
            "protocol_sha256": digest(root / "FROZEN.md"),
            "assets_sha256": digest(root / "assets.json"),
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "basic_sha256": digest(assets_root() / "models/basic-pitch/nmp.onnx"),
            "tsumugi_sha256": digest(assets_root() / "models/transcription/other_v1_5.pth"),
        },
    )


def separate(root: Path) -> None:
    manifest = read(root / "frozen.json")
    mix = verify(Path(manifest["mix"]), manifest["mix_sha256"])
    timeline = root / "recording" / "manifest.json"
    bundle = root / "bundle"
    if not timeline.is_file():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "recording_timeline",
                str(timeline.parent),
                "--title",
                "Synthetic Synth Panel",
                "--input",
                str(mix),
                "--bpm",
                "120",
                "--first-downbeat",
                "0",
            ],
            check=True,
        )
    if not (bundle / "manifest.json").is_file():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "stem_analysis",
                "separate",
                str(timeline),
                str(bundle),
                "--model",
                "live-video-ensemble",
                "--targets",
                "synth",
            ],
            check=True,
        )
    result = inspect_stems(bundle / "manifest.json", timeline)
    if result["recording_id"] != manifest["mix_sha256"] or result["frames"] != manifest["frames"]:
        raise ValueError("Separated sample clock or source identity changed")
    if result["model"]["routes"] != {"synth": "mega"}:
        raise ValueError("Unexpected default live synth route")
    source = Path(result["stem_paths"]["synth"])
    output = root / "separated"
    output.mkdir()
    rows = []
    for item in manifest["mixtures"]:
        wave, rate = sf.read(
            source,
            start=item["start_frame"],
            frames=item["frames"],
            dtype="float64",
            always_2d=True,
        )
        if wave.shape != (FRAMES, 2) or rate != RATE:
            raise ValueError("Extracted sample window changed")
        path = output / f"{item['id']}.flac"
        sf.write(path, wave, RATE, subtype="PCM_24")
        rows.append({**item, "source": str(path), "source_sha256": digest(path)})
    write_json(
        root / "separated.json",
        {
            "bundle_sha256": digest(bundle / "manifest.json"),
            "items": rows,
            "model": result["model"],
            "frozen_sha256": digest(root / "frozen.json"),
        },
    )


def items(root: Path) -> list[dict[str, Any]]:
    manifest = read(root / "frozen.json")
    separated = read(root / "separated.json")
    verify(root / "frozen.json", separated["frozen_sha256"])
    verify(root / "bundle/manifest.json", separated["bundle_sha256"])
    verify(root / "FROZEN.md", manifest["protocol_sha256"])
    verify(root / "assets.json", manifest["assets_sha256"])
    clean = {item["id"]: item for item in manifest["items"]}
    expected_separated = {ident for ident in expected_ids() if ident.endswith("-0")}
    if (
        set(clean) != expected_ids()
        or len(manifest["items"]) != len(clean)
        or {item["id"] for item in separated["items"]} != expected_separated
        or len(separated["items"]) != len(expected_separated)
    ):
        raise ValueError("Incomplete or duplicate frozen panel")
    combined = [{**item, "case": item["id"] + "-clean"} for item in clean.values()] + [
        {**clean[item["id"]], **item, "condition": "separated", "case": item["id"] + "-separated"}
        for item in separated["items"]
    ]
    for item in combined:
        verify(Path(item["source"]), item["source_sha256"])
        verify(Path(item["label"]), item["label_sha256"])
    return combined


def predict(root: Path, model: str) -> None:
    from musiccopy.transcription.audio_worker import transcribe

    manifest = read(root / "frozen.json")
    basic = None
    infer: Any = None
    loader: Any = None
    if model == "basic":
        verify(assets_root() / "models/basic-pitch/nmp.onnx", manifest["basic_sha256"])
        basic = BasicPitch()
    else:
        verify(assets_root() / "models/transcription/other_v1_5.pth", manifest["tsumugi_sha256"])
        sys.path.insert(0, str(assets_root() / "vendor/tsumugi"))
        infer = importlib.import_module("instrument_agnostic_amt.amt.cli.infer")
        loader = infer._load_model_and_settings
        cache: dict[Path, Any] = {}

        def load(checkpoint_path: Path, **kwargs: Any) -> Any:
            if checkpoint_path not in cache:
                cache[checkpoint_path] = loader(checkpoint_path, **kwargs)
            return cache[checkpoint_path]

        infer._load_model_and_settings = load
    output = root / model
    output.mkdir(exist_ok=True)
    try:
        for item in items(root):
            source = Path(item["source"])
            path = output / (item["case"] + ".json")
            if path.exists():
                if read(path)["source_sha256"] != item["source_sha256"]:
                    raise ValueError("Prediction receipt source differs")
                continue
            if basic is not None:
                notes = [asdict(note) for note in basic.predict(decode(source), family="synth")]
            else:
                raw_path = output / (item["case"] + "-worker.json")
                transcribe(source, raw_path, "keyboard")
                receipt = read(raw_path)
                if receipt["identity"]["source_sha256"] != item["source_sha256"]:
                    raise ValueError("Tsumugi worker source differs")
                notes = [
                    {"pitch": n["pitch"], "start": n["start_seconds"], "end": n["end_seconds"]}
                    for n in receipt["notes"]
                ]
            notes = [
                {**n, "end": min(n["end"], SECONDS)}
                for n in notes
                if 0 <= n["start"] < min(n["end"], SECONDS)
            ]
            write_json(path, {"source_sha256": item["source_sha256"], "notes": notes})
            print(model, item["case"], flush=True)
    finally:
        if infer is not None:
            infer._load_model_and_settings = loader


def summarize(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    strata: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    values: dict[str, list[float]] = {model: [] for model in MODELS}
    counts = {model: {"reference": 0, "estimated": 0, "matches": 0} for model in MODELS}
    for row in rows:
        for model in MODELS:
            result = row["metrics"][model]
            values[model].append(result[metric]["f1"])
            counts[model]["reference"] += result["reference_count"]
            counts[model]["estimated"] += result["estimate_count"]
            counts[model]["matches"] += result[metric + "_matches"]
        strata[row["engine"], row["class"]][row["patch"]].append(
            values["tsumugi"][-1] - values["basic"][-1]
        )
    rng = np.random.default_rng(20261204)
    bootstrap = np.zeros(20000)
    for patches in strata.values():
        patch_means = np.array([mean(delta) for delta in patches.values()])
        sampled = rng.choice(patch_means, (len(bootstrap), len(patch_means)), replace=True)
        bootstrap += sampled.mean(axis=1) / len(strata)
    results = {}
    for model, numbers in values.items():
        count = counts[model]
        results[model] = {
            "mean": mean(numbers),
            "sd": stdev(numbers) if len(numbers) > 1 else 0.0,
            **count,
            "pooled_f1": 2 * count["matches"] / (count["reference"] + count["estimated"]),
            "pooled_precision": count["matches"] / count["estimated"] if count["estimated"] else 0,
            "pooled_recall": count["matches"] / count["reference"],
        }
    return {
        "n": len(rows),
        "patches": sum(len(group) for group in strata.values()),
        "models": results,
        "delta": mean(values["tsumugi"]) - mean(values["basic"]),
        "ci95": np.percentile(bootstrap, [2.5, 97.5]).tolist(),
    }


def decision(summary: dict[str, Any]) -> dict[str, Any]:
    failures = []
    for condition in CONDITIONS:
        for metric in METRICS:
            overall = summary[condition]["overall"][metric]
            if overall["ci95"][0] <= 0:
                failures.append(f"{condition}/overall/{metric}: lower CI must exceed zero")
            for kind in CLASSES:
                result = summary[condition][kind][metric]
                if result["delta"] < -0.03 or result["ci95"][0] <= -0.10:
                    failures.append(f"{condition}/{kind}/{metric}: noninferiority failed")
    return {"adopt_tsumugi": not failures, "failures": failures}


def evaluate(root: Path) -> None:
    output = root / "results.json"
    if output.exists():
        raise FileExistsError("Final score already exists")
    rows = []
    for item in items(root):
        results = {}
        for model in MODELS:
            path = root / model / (item["case"] + ".json")
            receipt = read(path)
            if item["source_sha256"] != receipt["source_sha256"]:
                raise ValueError(f"Prediction source differs: {path}")
            results[model] = score(item["reference"], receipt["notes"])
        rows.append({**item, "metrics": results})
    summary = {}
    for condition in CONDITIONS:
        subset = [row for row in rows if row["condition"] == condition]
        groups = {"overall": subset}
        groups.update({kind: [row for row in subset if row["class"] == kind] for kind in CLASSES})
        groups.update(
            {engine: [row for row in subset if row["engine"] == engine] for engine in ENGINES}
        )
        summary[condition] = {
            group: {metric: summarize(selected, metric) for metric in METRICS}
            for group, selected in groups.items()
        }
    write_json(
        output,
        {
            "frozen_sha256": digest(root / "frozen.json"),
            "separated_sha256": digest(root / "separated.json"),
            "rows": rows,
            "summary": summary,
            "decision": decision(summary),
        },
    )
    print(json.dumps(decision(summary), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("freeze", "separate", "basic", "tsumugi", "evaluate"))
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.root)
    elif args.stage == "separate":
        separate(args.root)
    elif args.stage == "evaluate":
        evaluate(args.root)
    else:
        predict(args.root, args.stage)


if __name__ == "__main__":
    main()
