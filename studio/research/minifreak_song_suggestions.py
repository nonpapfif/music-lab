"""Separate retained rehearsal sources and prepare local MiniFreak audition candidates.

Research-only. The source and section identities are frozen before separation; window
selection is independent of preset matching. Run the separate stage under the shared
heavy-model lease. Match runs the existing Tone CLI with unchanged default retrieval.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import shutil
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from acoustic.media import decode
from acoustic.note_model import BasicPitch
from acoustic.source_midi import SourceMidiWriter
from stem_separation.registry import PACKAGED_REGISTRY, read_models
from stem_separation.runtime import assets_root
from stem_separation.separation_model_worker import model_asset_hashes, model_sha256

SONGS = (
    "vaundy-zero",
    "sakanaction-wasurerarenaino",
    "samurai-heart",
    "thornapple-lion-on-the-shore",
    "romantic-punch-sleepwalk",
    "mac-demarco-chamber-of-reflection",
    "tame-impala-the-moment",
    "silica-gel-big-void",
    "yerin-baek-dance-on-you",
    "lee-young-ji-yerin-baek-a-long-walk",
    "penthouse-123",
    "kenshi-yonezu-kanden",
    "kenshi-yonezu-kick-back",
    "official-hige-dandism-universe",
)
KEYS = ("synth", "digital-piano", "organ", "piano", "brass", "strings", "bowed_strings", "bells")
CONTROLS = ("bass", "guitar", "vocal", "drums")
TARGETS = (*KEYS, "keys", *CONTROLS)
WINDOW = 6
MAX_WINDOWS = 2
# Existing song notes specify useful audition anchors, not isolated patch truth.
ANCHORS: dict[str, list[tuple[int, str]]] = {
    "sakanaction-wasurerarenaino": [(13, "synth"), (156, "synth")],
    "mac-demarco-chamber-of-reflection": [(6, "synth"), (6, "organ")],
    "tame-impala-the-moment": [(1, "synth"), (139, "synth")],
    "silica-gel-big-void": [(0, "piano"), (4, "synth")],
    "romantic-punch-sleepwalk": [(70, "synth"), (178, "synth")],
}


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write(path: Path, obj: Any) -> None:
    with path.open("x") as handle:
        json.dump(obj, handle, indent=2, allow_nan=False)
        handle.write("\n")


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def frozen_source(package: Path) -> dict[str, Any]:
    run_paths = [
        path
        for path in package.glob("*/run.json")
        if path.parent.name in {"agent", "song-agent", "song-agent-default"}
    ]
    if len(run_paths) != 1:
        raise ValueError(f"Ambiguous package agent: {package}")
    run = read(run_paths[0])
    agent = run_paths[0].parent
    evidence = max(agent.glob("recording/*/evidence.json"))
    section_file = max(agent.glob("refined_sections/*/evidence.json"))
    recording = read(evidence)["data"]
    audio = Path(recording["audio_path"])
    if sha(audio) != recording["audio"]["sha256"]:
        raise ValueError(f"Prepared audio identity mismatch: {audio}")
    original = Path(run["audio"]["path"])
    if sha(original) != run["audio"]["sha256"]:
        raise ValueError(f"Original audio identity mismatch: {original}")
    return {
        "song": package.name,
        "artist_song": run["artist_song"],
        "version": run["version"],
        "title": run["title"],
        "original": run["audio"],
        "audio": str(audio),
        "audio_sha256": recording["audio"]["sha256"],
        "frames": recording["audio"]["frames"],
        "rate": recording["audio"]["sample_rate"],
        "source": recording["source"],
        "section_file": str(section_file),
        "section_sha256": sha(section_file),
        "sections": read(section_file)["data"]["sections"],
        "recording_evidence": str(evidence),
        "recording_evidence_sha256": sha(evidence),
        "anchors": ANCHORS.get(package.name, []),
    }


def freeze(packages: Path, root: Path) -> None:
    model = next(m for m in read_models(PACKAGED_REGISTRY) if m["id"] == "mvsep-mega-53")
    items = [frozen_source(packages / song) for song in SONGS]
    if any(item["rate"] != 44100 for item in items):
        raise ValueError("Expected prepared 44.1 kHz audio")
    write(
        root / "frozen.json",
        {
            "model": model,
            "model_sha256": model_sha256(model),
            "assets": model_asset_hashes(model),
            "targets": TARGETS,
            "window_seconds": WINDOW,
            "maximum_windows": MAX_WINDOWS,
            "items": items,
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )


def run_command(command: list[str], log: Path, cwd: Path) -> int:
    with log.open("x") as handle:
        handle.write(json.dumps(command) + "\n")
        handle.flush()
        return subprocess.run(
            command,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode


def separate(root: Path, frozen: dict[str, Any], item: dict[str, Any]) -> None:
    target = root / item["song"]
    target.mkdir(exist_ok=True)
    work = target / "mega"
    work.mkdir()
    job = {
        "input": item["audio"],
        "input_sha256": item["audio_sha256"],
        "model_sha256": frozen["model_sha256"],
        "output": str(work),
        "model": frozen["model"],
        "targets": frozen["targets"],
        "selected_outputs": frozen["targets"],
        "strict_targets": True,
    }
    write(work / "job.json", job)
    python = assets_root() / "environments/msst/bin/python"
    status = run_command(
        [
            str(python),
            "-B",
            "-m",
            "stem_separation.separation_model_worker",
            "--job",
            str(work / "job.json"),
        ],
        work / "worker.log",
        Path(__file__).resolve().parents[1],
    )
    if status:
        raise RuntimeError(f"Separation exited {status}; see {work / 'worker.log'}")
    receipt = read(work / "raw-manifest.json")
    if (
        receipt["input_sha256"] != item["audio_sha256"]
        or receipt["model_sha256"] != frozen["model_sha256"]
    ):
        raise ValueError("Separation receipt identity mismatch")
    outputs = {}
    for name in frozen["targets"]:
        path = work / f"{name}.wav"
        info = sf.info(path)
        if (info.frames, info.samplerate, info.channels) != (item["frames"], item["rate"], 2):
            raise ValueError(f"Unexpected output clock: {path}: {info}")
        outputs[name] = {"path": str(path), "sha256": sha(path), "frames": info.frames}
    write(target / "separation.json", {"outputs": outputs, "job": job, "receipt": receipt})


def rms(x: np.ndarray[Any, Any]) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def db(value: float) -> float:
    return 20 * math.log10(max(value, 1e-12))


def correlation(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any]) -> float:
    # Same-sample linear overlap is only a leakage warning, never source purity.
    a, b = x.astype(np.float64), y.astype(np.float64)
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    den = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(abs(np.sum(a * b) / den)) if den > 1e-12 else 0.0


def describe_window(
    mix: np.ndarray[Any, Any],
    target: np.ndarray[Any, Any],
    controls: dict[str, np.ndarray[Any, Any]],
) -> dict[str, Any]:
    level = db(rms(target))
    ratio = level - db(rms(mix))
    overlap = {key: correlation(target, audio) for key, audio in controls.items()}
    worst = max(overlap.values())
    # Conservative screening, not a calibrated presence or separation score.
    usable = level >= -58 and ratio >= -38 and worst <= 0.75
    return {
        "dbfs": level,
        "relative_db": ratio,
        "control_correlations": overlap,
        "usable": usable,
        "screen_score": ratio - 24 * worst,
    }


def section_for(item: dict[str, Any], start: int) -> dict[str, Any]:
    return max(
        item["sections"],
        key=lambda s: max(0, min(s["end"], start + WINDOW) - max(s["start"], start)),
    )


def choose_windows(rows: list[dict[str, Any]], anchors: list[list[Any]]) -> list[dict[str, Any]]:
    eligible = [r for r in rows if r["usable"]]
    selected: list[dict[str, Any]] = []
    for start, layer in anchors:
        matching = [r for r in eligible if r["start"] == start and r["layer"] == layer]
        if matching:
            selected.append(matching[0])
    # Prioritize a dedicated synth output; then prefer distinct section and label.
    while len(selected) < MAX_WINDOWS:
        candidates = [
            row
            for row in eligible
            if row not in selected
            and all(row["section_start"] != prior["section_start"] for prior in selected)
        ]
        if not candidates:
            break
        prefer_synth = not selected and any(r["layer"] == "synth" for r in candidates)
        if prefer_synth:
            candidates = [r for r in candidates if r["layer"] == "synth"]
        selected.append(max(candidates, key=lambda r: r["screen_score"]))
    return selected[:MAX_WINDOWS]


def prepare(root: Path, item: dict[str, Any]) -> None:
    target = root / item["song"]
    separation = read(target / "separation.json")
    paths = {key: Path(value["path"]) for key, value in separation["outputs"].items()}
    paths["mix"] = Path(item["audio"])
    rate = item["rate"]
    duration = item["frames"] / rate
    starts = set(range(0, int(duration) - WINDOW + 1, WINDOW))
    starts.update(int(x[0]) for x in item["anchors"] if x[0] + WINDOW <= duration)
    rows = []
    for start in sorted(starts):
        audio = {
            key: sf.read(
                path, start=start * rate, frames=WINDOW * rate, dtype="float32", always_2d=True
            )[0]
            for key, path in paths.items()
        }
        if any(a.shape != (WINDOW * rate, 2) or not np.isfinite(a).all() for a in audio.values()):
            raise ValueError("Invalid aligned window")
        section = section_for(item, start)
        controls = {key: audio[key] for key in CONTROLS}
        for layer in KEYS:
            row = describe_window(audio["mix"], audio[layer], controls)
            rows.append(
                {
                    **row,
                    "start": start,
                    "end": start + WINDOW,
                    "layer": layer,
                    "section": section["name"],
                    "section_start": section["start"],
                    "section_end": section["end"],
                    "keys_correlation": correlation(audio[layer], audio["keys"]),
                }
            )
    chosen = choose_windows(rows, item["anchors"])
    # Commit the objective selection before any note inference or preset rendering.
    write(target / "screen.json", {"rows": rows, "selected": chosen})
    model = BasicPitch()
    prepared = []
    for index, row in enumerate(chosen, 1):
        dest = target / f"section-{index:02}"
        dest.mkdir()
        ref = dest / "reference.wav"
        audio, _ = sf.read(
            paths[row["layer"]],
            start=row["start"] * rate,
            frames=WINDOW * rate,
            dtype="float32",
            always_2d=True,
        )
        sf.write(ref, audio, rate, subtype="FLOAT")
        # Estimate MIDI only from the candidate audio; do not borrow unrelated MIDI.
        notes = model.predict(decode(ref), family="synth")
        usable = [n for n in notes if 0 <= n.start < n.end <= WINDOW - 0.1]
        result = {
            **row,
            "reference": str(ref),
            "reference_sha256": sha(ref),
            "notes": [asdict(n) for n in notes],
            "used_notes": len(usable),
        }
        if usable:
            midi = dest / "performance.mid"
            SourceMidiWriter().write_spans(
                midi, "synth", 120, usable, WINDOW, "excerpt_raw_model_spans"
            )
            result |= {"midi": str(midi), "midi_sha256": sha(midi)}
        write(dest / "input.json", result)
        prepared.append(result)
    write(target / "prepared.json", prepared)


def match(root: Path, item: dict[str, Any], tone_python: Path) -> None:
    target = root / item["song"]
    rows = read(target / "prepared.json")
    for entry in read(root / "factory-hashes.json"):
        if sha(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"Frozen factory source changed: {entry['path']}")
    tone = Path(__file__).resolve().parents[2] / "tone"
    for index, row in enumerate(rows, 1):
        if not row.get("midi"):
            continue
        dest = target / f"section-{index:02}"
        if sha(Path(row["reference"])) != row["reference_sha256"]:
            raise ValueError("Reference changed")
        if sha(Path(row["midi"])) != row["midi_sha256"]:
            raise ValueError("MIDI changed")
        for mode in ("full", "adaptive"):
            # Separate product CLI invocations share only that section's cache.
            for attempt in range(1, 3):
                folder = dest / f"{mode}-{attempt}"
                if folder.exists():
                    manifest = folder / "manifest.json"
                    if manifest.exists() and read(manifest).get("status") == "complete":
                        break
                    continue
                code = run_command(
                    [
                        str(tone_python),
                        "-B",
                        "-m",
                        "minifreak_lab.matcher",
                        row["reference"],
                        row["midi"],
                        str(folder),
                        "--cache",
                        str(dest / "cache"),
                        "--factory-list",
                        str(root / "factory-list.json"),
                        "--search-mode",
                        mode,
                        "--blind-seed",
                        "20261205",
                    ],
                    dest / f"{mode}-{attempt}.log",
                    tone,
                )
                if code == 0:
                    break
                if code != -11:
                    break


def spectral_distribution(path: Path) -> np.ndarray[Any, Any]:
    """Power-normalized log-frequency CDF, not part of the matcher objective."""
    audio, rate = sf.read(path, always_2d=True, dtype="float64")
    if rate != 48000:
        factor = math.gcd(rate, 48000)
        audio = resample_poly(audio, 48000 // factor, rate // factor, axis=0)
    frames = np.lib.stride_tricks.sliding_window_view(audio, 4096, axis=0)[::960]
    power = np.mean(np.abs(np.fft.rfft(frames * np.hanning(4096), axis=-1)) ** 2, axis=(0, 1))
    hz = np.fft.rfftfreq(4096, 1 / 48000)
    edges = 40 * 2 ** (np.arange(217) / 24)
    distribution, _ = np.histogram(hz, bins=edges, weights=power)
    if not np.isfinite(distribution).all() or distribution.sum() <= 0:
        raise ValueError(f"Invalid power distribution: {path}")
    return np.cumsum(distribution / distribution.sum())


def completed_manifest(section: Path, mode: str) -> tuple[Path, dict[str, Any]] | None:
    for attempt in (1, 2):
        folder = section / f"{mode}-{attempt}"
        manifest = folder / "manifest.json"
        if manifest.is_file():
            result = read(manifest)
            if result.get("status") == "complete":
                return folder, result
    return None


def evaluate_section(section: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    row = read(section / "input.json")
    result: dict[str, Any] = {"input": row, "modes": {}, "candidates": []}
    if "midi" not in row:
        result["status"] = "no_estimated_midi"
        return result
    spectrum = spectral_distribution(Path(row["reference"]))
    for mode in ("full", "adaptive"):
        completed = completed_manifest(section, mode)
        if completed is None:
            result["modes"][mode] = {"status": "unavailable"}
            continue
        folder, manifest = completed
        source = manifest["selected_source"]
        result["modes"][mode] = {
            "status": "complete",
            "manifest": str(folder / "manifest.json"),
            "source_name": source["name"],
            "source_sha256": source["source_sha256"],
            "plugin_identity": manifest["plugin_identity"],
            "comparison": manifest["comparison"],
            "timing": manifest["timing"],
        }
        for label in ("A", "B"):
            candidate = manifest[label]
            if not candidate["reload_validation_passed"]:
                continue
            preset = folder / candidate["preset"]
            if sha(preset) != candidate["preset_sha256"]:
                raise ValueError(f"Candidate preset changed: {preset}")
            values = []
            for take in candidate["fresh_reloads"]:
                audio = folder / take["file"]
                if sha(audio) != take["sha256"]:
                    raise ValueError(f"Reload audio changed: {audio}")
                values.append(float(np.sum(np.abs(spectrum - spectral_distribution(audio))) / 24))
            name = "retrieval" if label == "A" else mode
            if label == "A" and mode == "adaptive":
                name = "adaptive-retrieval"
            patch = section.parent / "patches" / f"{section.name}-{name}.vstpreset"
            patch.parent.mkdir(exist_ok=True)
            # Independent, non-overwriting copies for rehearsal.
            with preset.open("rb") as incoming, patch.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
            if sha(patch) != candidate["preset_sha256"]:
                raise ValueError("Patch copy hash mismatch")
            result["candidates"].append(
                {
                    "mode": name,
                    "source_name": source["name"],
                    "source_sha256": source["source_sha256"],
                    "category": metadata[source["source"]]["category"],
                    "subtype": metadata[source["source"]]["subtype"],
                    "preset": str(patch),
                    "preset_sha256": sha(patch),
                    "product_loss": candidate["reference_score_median"],
                    "product_range": candidate["reference_score_range"],
                    "transport_mean": float(np.mean(values)),
                    "transport_replays": values,
                    "edits": manifest["tuning"].get("selected_edits", {}) if label == "B" else {},
                    "product_improved": label == "B"
                    and manifest["comparison"]["improvement_evidence"] == "improved",
                }
            )
    candidates = result["candidates"]
    baseline = next((r for r in candidates if r["mode"] == "retrieval"), None)
    if baseline is None:
        baseline = next((r for r in candidates if r["mode"] == "adaptive-retrieval"), None)
    if baseline:
        # An edited candidate must pass product evidence and beat the retrieval
        # by the held-out acoustic metric, not just its optimized search score.
        eligible = [baseline] + [
            r
            for r in candidates
            if r["mode"] in {"full", "adaptive"}
            and r["product_improved"]
            and r["transport_mean"] < baseline["transport_mean"]
        ]
        result["preferred"] = min(eligible, key=lambda r: r["transport_mean"])
    result["status"] = "audition_only" if result.get("preferred") else "no_validated_preset"
    return result


def evaluate(root: Path, item: dict[str, Any]) -> None:
    target = root / item["song"]
    metadata = {r["path"]: r["metadata"] for r in read(root / "factory-hashes.json")}
    sections = sorted(target.glob("section-*"))
    rows = [evaluate_section(section, metadata) for section in sections]
    write(target / "evaluation.json", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--stage", required=True, choices=("freeze", "separate", "prepare", "match", "evaluate")
    )
    parser.add_argument("--song", choices=SONGS)
    parser.add_argument("--packages", type=Path)
    parser.add_argument("--tone-python", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "freeze":
        if args.packages is None:
            parser.error("--packages required")
        freeze(args.packages.resolve(), root)
        return
    frozen = read(root / "frozen.json")
    if not args.song:
        parser.error("--song required")
    item = next(item for item in frozen["items"] if item["song"] == args.song)
    print(args.stage, item["song"], time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
    if args.stage == "separate":
        owner = root.parent / "sep.lock/owner"
        if not owner.is_file() or Path.cwd().parent.name not in owner.read_text():
            raise RuntimeError("Acquire the shared heavy-model lock first")
        separate(root, frozen, item)
    elif args.stage == "prepare":
        prepare(root, item)
    elif args.stage == "match":
        if args.tone_python is None:
            parser.error("--tone-python required")
        # Prevent overlapping retries when local audition commands share a result root.
        with (root / item["song"] / "match.lock").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            match(root, item, args.tone_python)
    elif args.stage == "evaluate":
        evaluate(root, item)


if __name__ == "__main__":
    main()
