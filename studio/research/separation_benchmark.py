"""Offline separation benchmark against aligned, labelled WAV references."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from stem_separation.registry import PACKAGED_REGISTRY, read_models
from stem_separation.runtime import RESOURCES, ROOT, assets_root, file_sha256, module_command
from stem_separation.separation_model_worker import model_sha256

Audio = NDArray[np.float64]
MUSDB = ("vocals", "drums", "bass", "other")
SLAKH = ("drums", "bass", "guitar", "piano", "other")
MULTITRACK = ("vocals", *SLAKH)
DEFAULT = "guitar-bsroformer"
MEGA = "mvsep-mega-53"
VIPER = "msst-6"
LISTRA = "lead-rhythm-listra92"
RATE = 44100


def reference_stems(dataset: str) -> tuple[str, ...]:
    return {"musdb": MUSDB, "slakh": SLAKH, "multitrack": MULTITRACK}[dataset]


def read_audio(path: Path, frames: int, mono: bool = False) -> Audio:
    data, rate = sf.read(path, dtype="float64", always_2d=True)
    if rate != RATE or data.shape[0] != frames or not np.isfinite(data).all():
        raise ValueError(f"Unaligned or nonfinite audio: {path}")
    if mono:
        data = data.mean(axis=1, keepdims=True)
    return np.asarray(data, dtype=np.float64)


def si_sdr(reference: Audio, estimate: Audio) -> float:
    """Zero-mean, single-scale SI-SDR over all samples and channels."""
    if reference.shape != estimate.shape:
        raise ValueError("SI-SDR inputs differ in shape")
    ref = reference - reference.mean(axis=0)
    est = estimate - estimate.mean(axis=0)
    energy = float(np.sum(ref**2))
    if energy == 0:
        return float("nan")
    target = ref * (float(np.sum(est * ref)) / energy)
    power = float(np.sum(target**2))
    error = float(np.sum((est - target) ** 2))
    if power == 0:
        return float("-inf")
    return float(10 * np.log10(power / error)) if error else float("inf")


def make_estimates(
    mix: Audio, systems: dict[str, dict[str, Audio]], dataset: str
) -> dict[str, dict[str, Audio]]:
    """Fixed, untuned mappings and equal-weight ensembles."""
    sw = systems[DEFAULT]
    stems = reference_stems(dataset)
    baseline = {stem: sw[stem] for stem in stems}
    if dataset == "musdb":
        baseline["other"] = sw["other"] + sw["guitar"] + sw["piano"]
    result = {DEFAULT: baseline}
    if VIPER in systems and dataset == "musdb":
        vocal = systems[VIPER]["vocals"]
        # A vocal-only model does not predict the MUSDB "other" class.
        result["viper-vocal-sw-rest"] = {**baseline, "vocals": vocal}
    if MEGA not in systems:
        return result
    mega_raw = systems[MEGA]
    if dataset == "musdb":
        mega = {stem: mega_raw[stem] for stem in ("vocals", "drums", "bass")}
    else:
        mega = {stem: mega_raw[stem] for stem in stems if stem != "other"}
    mega["other"] = mix - sum(mega.values(), np.zeros_like(mix))
    average = {stem: (baseline[stem] + mega[stem]) / 2 for stem in stems}
    result.update({MEGA: mega, "average-sw-mega": average})
    if VIPER in systems and dataset == "musdb":
        result["average-three-vocals"] = {
            **average,
            "vocals": (baseline["vocals"] + mega["vocals"] + systems[VIPER]["vocals"]) / 3,
        }
    return result


def priority_estimates(systems: dict[str, dict[str, Audio]]) -> dict[str, dict[str, Audio]]:
    """Predeclared target-level guitar and keyboard comparisons."""
    sw = systems[DEFAULT]
    results = {
        DEFAULT: {
            "guitar": sw["guitar"],
            "piano": sw["piano"],
            "keys": sw["piano"],
            "synth": sw["other"],
        },
    }
    if MEGA in systems:
        mega = systems[MEGA]
        guitar_subtypes = mega["acoustic-guitar"] + mega["electric-guitar"]
        keys_components = mega["piano"] + mega["synth"] + mega["organ"]
        results.update(
            {
                MEGA: {stem: mega[stem] for stem in ("guitar", "piano", "keys", "synth")},
                "average-sw-mega": {
                    stem: (results[DEFAULT][stem] + mega[stem]) / 2
                    for stem in ("guitar", "piano", "keys", "synth")
                },
                "mega-guitar-subtypes": {"guitar": guitar_subtypes},
                "average-sw-mega-subtypes": {"guitar": (sw["guitar"] + guitar_subtypes) / 2},
                "mega-keys-components": {"keys": keys_components},
                "sw-piano-mega-synth-organ": {"keys": sw["piano"] + mega["synth"] + mega["organ"]},
            }
        )
    return results


def dump(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def evaluate(
    references: dict[str, Audio], estimates: dict[str, Audio], *, sdr_only: bool = False
) -> dict[str, dict[str, Any]]:
    """Official museval BSS Eval v4, one-second windows, no permutation or padding."""
    museval = importlib.import_module("museval")
    names = [name for name in references if np.any(references[name])]
    refs = np.stack([references[name] for name in names])
    ests = np.stack([estimates[name] for name in names])
    if refs.shape != ests.shape:
        raise ValueError("Reference and estimate shapes differ")
    if sdr_only:
        # In BSS Eval *images*, e_spat + e_interf + e_artif algebraically equals
        # estimate - reference (with identical zero padding). The fitted distortion
        # filters cancel out of SDR; computing them is needed only for ISR/SIR/SAR.
        # Keep museval's frame slicing, validation, silent-frame policy and dB ratio.
        metrics = museval.metrics
        metrics.validate(refs, ests)
        framer = metrics.Framing(RATE, RATE, refs.shape[1])
        sdr = np.full((len(names), framer.nwin), np.nan)
        for index, frame in enumerate(framer):
            ref_frame, est_frame = refs[:, frame], ests[:, frame]
            if metrics._any_source_silent(ref_frame) or metrics._any_source_silent(est_frame):
                continue
            for row, (ref, est) in enumerate(zip(ref_frame, est_frame, strict=True)):
                sdr[row, index] = metrics._safe_db(np.sum(ref**2), np.sum((est - ref) ** 2))
    else:
        sdr, _, _, _ = museval.evaluate(refs, ests, win=RATE, hop=RATE, mode="v4", padding=False)
    rows = {}
    for name, values, ref, est in zip(names, sdr, refs, ests, strict=True):
        rows[name] = {
            "sdr_db": finite(float(np.nanmedian(values))),
            "si_sdr_db": finite(si_sdr(ref, est)),
            "sdr_frames_db": [finite(float(x)) for x in values],
            "valid_frames": int(np.count_nonzero(np.isfinite(values))),
        }
    return rows


def run_command(command: list[str], log_path: Path) -> None:
    print(f"Running {log_path.parent}", flush=True)
    with log_path.open("a") as log:
        log.write(os.fsdecode(subprocess.list2cmdline(command)) + "\n")
        log.flush()
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def render_default(
    source: Path, output: Path, python: Path, model: dict[str, Any]
) -> dict[str, Path]:
    targets = ["vocals", "drums", "bass", "guitar", "piano", "other"]
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    record = json.loads(manifest.read_text()) if manifest.exists() else {}
    if record.get("status") != "completed":
        run_command(
            module_command(python, "local_separate", unbuffered=True)
            + [
                "--model",
                DEFAULT,
                "--input",
                str(source),
                "--output",
                str(output),
                "--targets",
                *targets,
            ],
            output / "command.log",
        )
        record = json.loads(manifest.read_text())
    if (
        record["input_sha256"] != file_sha256(source)
        or record["model_sha256"] != model_sha256(model)
        or record["status"] != "completed"
    ):
        raise ValueError("Default output does not match input identity")
    paths = {item["name"]: Path(item["flac"]) for item in record["stems"]}
    if set(paths) != set(targets):
        raise ValueError("Default separation is incomplete")
    for item in record["stems"]:
        if file_sha256(Path(item["flac"])) != item["flac_sha256"]:
            raise ValueError("Default FLAC hash mismatch")
    return paths


def render_worker(
    source: Path, output: Path, python: Path, model: dict[str, Any], targets: list[str]
) -> dict[str, Path]:
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "raw-manifest.json"
    digest = model_sha256(model)
    for asset in model["assets"]:
        if asset.get("sha256") and file_sha256(Path(asset["path"])) != asset["sha256"]:
            raise ValueError("Worker asset differs from registry checksum")
    job = {
        "input": str(source),
        "output": str(output),
        "model": model,
        "targets": targets,
        "selected_outputs": targets,
        "strict_targets": True,
        "input_sha256": file_sha256(source),
        "model_sha256": digest,
    }
    if manifest.exists():
        record = json.loads(manifest.read_text())
        for key in ("input_sha256", "model_sha256"):
            if record[key] != job[key]:
                raise ValueError(f"Saved worker identity differs: {key}")
        if record["prompts"] != targets or record["status"] != "complete":
            raise ValueError("Saved worker targets differ")
    else:
        dump(output / "job.json", job)
        run_command(
            module_command(python, "separation_model_worker", unbuffered=True)
            + ["--job", str(output / "job.json")],
            output / "command.log",
        )
    paths = {target: output / f"{target}.wav" for target in targets}
    identity_path = output / "raw-files.json"
    identity = {target: file_sha256(path) for target, path in paths.items()}
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Saved worker output hashes differ")
    if not identity_path.exists():
        dump(identity_path, identity)
    return paths


def process(
    track: Path,
    output: Path,
    dataset: str,
    models: dict[str, Any],
    python: Path,
    run_listra: bool,
    priority: bool,
    sdr_only: bool,
) -> None:
    stems = reference_stems(dataset)
    source = track / "mixture.wav"
    frames = sf.info(source).frames
    mono = dataset == "slakh"
    mix = read_audio(source, frames, mono)
    refs = {stem: read_audio(track / f"{stem}.wav", frames, mono) for stem in stems}
    priority_refs = {
        stem: read_audio(track / f"{stem}.wav", frames, mono)
        for stem in ("guitar", "piano", "keys", "synth")
        if priority and (track / f"{stem}.wav").is_file()
    }
    default_paths = render_default(
        source, output / DEFAULT, python, models["bs-roformer-sw-fixed-installed"]
    )
    systems = {
        DEFAULT: {stem: read_audio(path, frames, mono) for stem, path in default_paths.items()}
    }

    def score_current() -> None:
        for method, estimates in make_estimates(mix, systems, dataset).items():
            destination = output / f"metrics-{method}.json"
            if destination.exists():
                continue
            print(f"Scoring {track.name}: {method}", flush=True)
            scores = evaluate(refs, estimates, sdr_only=sdr_only)
            dump(destination, {"track": track.name, "method": method, "scores": scores})
        if priority:
            for method, estimates in priority_estimates(systems).items():
                destination = output / f"priority-metrics-{method}.json"
                if destination.exists():
                    continue
                scores = {}
                for stem in estimates.keys() & priority_refs.keys():
                    ref = priority_refs[stem]
                    if np.any(ref):
                        print(f"Scoring {track.name}: {method}/{stem}", flush=True)
                        scores.update(
                            evaluate({stem: ref}, {stem: estimates[stem]}, sdr_only=sdr_only)
                        )
                dump(destination, {"track": track.name, "method": method, "scores": scores})

    score_current()
    mega_targets = ["vocal", "drums", "bass", "guitar", "piano"]
    if priority:
        mega_targets += ["acoustic-guitar", "electric-guitar", "keys", "synth", "organ"]
    mega_paths = render_worker(source, output / MEGA, python, models[MEGA], mega_targets)
    mega_paths["vocals"] = mega_paths.pop("vocal")
    systems[MEGA] = {stem: read_audio(path, frames, mono) for stem, path in mega_paths.items()}
    score_current()
    if dataset == "musdb":
        viper_paths = render_worker(source, output / VIPER, python, models[VIPER], ["vocals"])
        systems[VIPER] = {
            stem: read_audio(path, frames, mono) for stem, path in viper_paths.items()
        }
        score_current()
    if run_listra:
        lead = render_worker(
            default_paths["guitar"], output / LISTRA, python, models[LISTRA], ["Lead"]
        )["Lead"]
        guitar = read_audio(default_paths["guitar"], frames, mono)
        lead_audio = read_audio(lead, frames, mono)
        rhythm = guitar - lead_audio
        dump(
            output / LISTRA / "role-diagnostic.json",
            {
                "reference_available": False,
                "lead_rms": float(np.sqrt(np.mean(lead_audio**2))),
                "rhythm_rms": float(np.sqrt(np.mean(rhythm**2))),
                "note": "Rhythm is input minus lead; summed accuracy cannot validate role separation.",
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("musdb", "slakh", "multitrack"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--track", action="append")
    parser.add_argument("--listra", action="store_true", help="Render lead; no role ground truth")
    parser.add_argument("--priority", action="store_true", help="Evaluate labelled guitar and keys")
    parser.add_argument(
        "--sdr-only",
        action="store_true",
        help="Use algebraically equivalent museval image SDR, without other metrics",
    )
    args = parser.parse_args()
    models = {
        model["id"]: model
        for registry in (PACKAGED_REGISTRY, RESOURCES / "guitar-models.json")
        for model in read_models(registry)
    }
    python = assets_root() / "environments/msst/bin/python"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    names = [p for p in sorted(args.data.resolve().iterdir()) if p.is_dir()]
    if args.track:
        names = [p for p in names if p.name in args.track]
        if len(names) != len(set(args.track)):
            raise ValueError("Requested tracks were not found")
    for track in names[: args.limit]:
        process(
            track,
            output / track.name,
            args.dataset,
            models,
            python,
            args.listra,
            args.priority,
            args.sdr_only,
        )


if __name__ == "__main__":
    main()
