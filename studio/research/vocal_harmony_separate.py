"""Prepare and collect batched Mega-53 harmony mixtures under an exclusive lease."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from acoustic.file_identity import file_sha256
from research.vocal_harmony_eval import read_records
from stem_separation.registry import DEFAULT_REGISTRY, read_models
from stem_separation.runtime import assets_root, module_command
from stem_separation.separation_model_worker import model_sha256

RATE = 44100
TARGETS = ("lead-vocal", "back-vocal", "vocal")


def order(record: dict[str, Any]) -> bytes:
    return hashlib.sha256(("20261204:" + record["id"]).encode()).digest()


def load_stereo(path: Path, frames: int | None = None, start: int = 0) -> np.ndarray:
    x, sr = sf.read(
        path, start=start, frames=-1 if frames is None else frames, always_2d=True, dtype="float32"
    )
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    if sr != RATE:
        x = resample_poly(x, RATE, sr, axis=0)
    return x


def prepare(
    records: list[dict[str, Any]],
    musdb: Path,
    output: Path,
    split: str,
    batch_size: int,
    choir_count: int,
    mantra_count: int,
) -> None:
    if any(r["split"] != split for r in records):
        raise ValueError("Mixed splits in separation build")
    choir = sorted([r for r in records if r["dataset"] != "mantra"], key=order)[:choir_count]
    mantra = sorted([r for r in records if r["dataset"] == "mantra"], key=order)[:mantra_count]
    if len(choir) != choir_count or len(mantra) != mantra_count:
        raise ValueError("Insufficient items")
    songs = sorted(p for p in musdb.iterdir() if p.is_dir() and (p / "download.json").is_file())
    if len(songs) != 50:
        raise ValueError("Expected all 50 MUSDB test songs")
    songs = songs[:25] if split == "tune" else songs[25:]
    output.mkdir(parents=True, exist_ok=False)
    all_rows = []
    hashes_verified: set[Path] = set()
    for first in range(0, len(choir + mantra), batch_size):
        batch = output / f"batch-{first // batch_size:02d}"
        batch.mkdir()
        position = 0
        audio = []
        receipt = []
        for index, r in enumerate((choir + mantra)[first : first + batch_size], first):
            song = songs[index % len(songs)]
            path = Path(r["paths"]["mix"])
            vocals = load_stereo(path)
            count = len(vocals)
            info = sf.info(song / "bass.wav")
            max_start = info.frames - count
            if info.samplerate != RATE or max_start < 0:
                raise ValueError("MUSDB sample clock or duration changed")
            offset = int(
                np.random.default_rng(int.from_bytes(order(r)[:8], "big")).integers(
                    0, max_start + 1
                )
            )
            backing = np.zeros_like(vocals)
            checks = json.loads((song / "download.json").read_text())
            for name in ("drums.wav", "bass.wav", "other.wav"):
                source = song / name
                if source not in hashes_verified:
                    if file_sha256(source) != checks[name]["sha256"]:
                        raise ValueError(f"MUSDB checksum mismatch: {source}")
                    hashes_verified.add(source)
                backing += load_stereo(source, count, offset)
            backing *= np.sqrt(np.mean(vocals * vocals)) / max(
                1e-8, float(np.sqrt(np.mean(backing * backing)))
            )
            mix = vocals + backing
            mix *= min(1.0, 0.95 / max(1e-8, float(np.max(abs(mix)))))
            receipt.append(
                {
                    "id": r["id"],
                    "truth": r["truth_path"],
                    "start": position,
                    "frames": count,
                    "song": str(song),
                    "offset": offset,
                    "accompaniment_sha256": {
                        n: checks[n]["sha256"] for n in ("drums.wav", "bass.wav", "other.wav")
                    },
                    "vocals_sha256": file_sha256(path),
                }
            )
            audio.extend([mix, np.zeros((RATE, 2), np.float32)])
            position += count + RATE
        sf.write(batch / "mix.wav", np.concatenate(audio), RATE, subtype="FLOAT")
        (batch / "catalog.json").write_text(json.dumps(receipt, indent=2))
        all_rows.extend(receipt)
    (output / "manifest.json").write_text(json.dumps(all_rows, indent=2))


def run(batch: Path, lease: Path, owner: str) -> None:
    if not (lease / "owner").is_file() or owner not in (lease / "owner").read_text():
        raise ValueError("Current worker does not own the separation lease")
    model = next(m for m in read_models(DEFAULT_REGISTRY) if m["id"] == "mvsep-mega-53")
    out = batch / "raw"
    out.mkdir(exist_ok=False)
    source = batch / "mix.wav"
    job = {
        "input": str(source),
        "output": str(out),
        "model": model,
        "targets": list(TARGETS),
        "selected_outputs": list(TARGETS),
        "strict_targets": True,
        "input_sha256": file_sha256(source),
        "model_sha256": model_sha256(model),
    }
    receipt = batch / "job.json"
    receipt.write_text(json.dumps(job, indent=2))
    python = assets_root() / "environments/msst/bin/python"
    with (batch / "command.log").open("x") as log:
        subprocess.run(
            [
                *module_command(python, "separation_model_worker", unbuffered=True),
                "--job",
                str(receipt),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=1500,
        )


def collect(root: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for batch in sorted(root.glob("batch-*")):
        entries = json.loads((batch / "catalog.json").read_text())
        identity = json.loads((batch / "job.json").read_text())
        receipt = json.loads((batch / "raw" / "raw-manifest.json").read_text())
        if (
            receipt["status"] != "complete"
            or receipt["input_sha256"] != identity["input_sha256"]
            or receipt["model_sha256"] != identity["model_sha256"]
            or file_sha256(batch / "mix.wav") != identity["input_sha256"]
            or set(receipt["prompts"]) != set(TARGETS)
        ):
            raise ValueError(f"Separation identity changed: {batch}")
        for entry in entries:
            ident = entry["id"]
            folder = output / ident
            folder.mkdir()
            original = json.loads(Path(entry["truth"]).read_text())
            original["extra_files"] = [
                *original.get("extra_files", []),
                entry["truth"],
                str(Path(entry["truth"]).parent / "f0.npz"),
                str(batch / "catalog.json"),
                str(batch / "job.json"),
                str(batch / "raw" / "raw-manifest.json"),
            ]
            for role, name in (
                ("sep_lead", "lead-vocal"),
                ("sep_backing", "back-vocal"),
                ("sep_mix", "vocal"),
            ):
                data = load_stereo(batch / "raw" / (name + ".wav"), entry["frames"], entry["start"])
                if len(data) != entry["frames"]:
                    raise ValueError("Separator returned an incorrect sample clock")
                path = folder / (role + ".wav")
                sf.write(path, data, RATE, subtype="FLOAT")
                original["paths"][role] = str(path)
            p = folder / "truth.json"
            p.write_text(json.dumps(original, indent=2))
            records.append(str(p))
    (output / "manifest.json").write_text(json.dumps(records, indent=2))


def merge(clean: list[Path], separated: list[Path], output: Path) -> None:
    base = read_records(clean)
    extra = {r["id"]: r for r in read_records(separated)}
    if set(extra) - {r["id"] for r in base}:
        raise ValueError("Separated ID outside clean panel")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for r in base:
        if r["id"] not in extra:
            records.append(r["truth_path"])
            continue
        other = extra[r["id"]]
        for k in ("lead", "backing", "mix"):
            if r["paths"][k] != other["paths"][k]:
                raise ValueError("Separated source path does not match frozen clean audio")
        r["paths"].update({k: v for k, v in other["paths"].items() if k.startswith("sep_")})
        source = Path(r.pop("truth_path"))
        frame = source.parent / "f0.npz"
        r["extra_files"] = [
            str(frame),
            str(source),
            other["truth_path"],
            *r.get("extra_files", []),
            *[p for p in other.get("extra_files", []) if Path(p).name != "f0.npz"],
        ]
        folder = output / r["id"]
        folder.mkdir()
        path = folder / "truth.json"
        path.write_text(json.dumps(r, indent=2))
        records.append(str(path))
    (output / "manifest.json").write_text(json.dumps(records, indent=2))


def routing(manifest: Path, output: Path) -> None:
    """Measure source projection for the separated pilot, not perceptual isolation."""
    rows = []
    for r in read_records([manifest]):
        paths = r["paths"]
        lead = load_stereo(Path(paths["lead"])).mean(axis=1)
        back = load_stereo(Path(paths["backing"])).mean(axis=1)
        columns = np.column_stack([lead, back])
        row = {"id": r["id"], "dataset": r["dataset"], "voice_count": len(r["voices"])}
        for role in ("sep_lead", "sep_backing", "sep_mix"):
            x = load_stereo(Path(paths[role])).mean(axis=1)
            n = min(len(x), len(columns))
            gain, _, _, _ = np.linalg.lstsq(columns[:n], x[:n], rcond=None)
            predicted = columns[:n] @ gain
            row[role] = {
                "lead_gain": float(gain[0]),
                "backing_gain": float(gain[1]),
                "relative_residual_rms": float(
                    np.linalg.norm(x[:n] - predicted) / max(1e-8, np.linalg.norm(x[:n]))
                ),
            }
        rows.append(row)
    with output.open("x") as f:
        json.dump(rows, f, indent=2)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("musdb", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("split", choices=("tune", "test"))
    a.add_argument("manifests", type=Path, nargs="+")
    a.add_argument("--choir", type=int, required=True)
    a.add_argument("--mantra", type=int, required=True)
    a.add_argument("--batch-size", type=int, default=8)
    b = sub.add_parser("run")
    b.add_argument("batch", type=Path)
    b.add_argument("lease", type=Path)
    b.add_argument("owner")
    c = sub.add_parser("collect")
    c.add_argument("root", type=Path)
    c.add_argument("output", type=Path)
    d = sub.add_parser("merge")
    d.add_argument("output", type=Path)
    d.add_argument("--clean", type=Path, nargs="+", required=True)
    d.add_argument("--separated", type=Path, nargs="*", default=[])
    e = sub.add_parser("routing")
    e.add_argument("manifest", type=Path)
    e.add_argument("output", type=Path)
    args = p.parse_args()
    if args.mode == "prepare":
        prepare(
            read_records(args.manifests),
            args.musdb,
            args.output,
            args.split,
            args.batch_size,
            args.choir,
            args.mantra,
        )
    elif args.mode == "run":
        run(args.batch, args.lease, args.owner)
    elif args.mode == "collect":
        collect(args.root, args.output)
    elif args.mode == "merge":
        merge(args.clean, args.separated, args.output)
    else:
        routing(args.manifest, args.output)


if __name__ == "__main__":
    main()
