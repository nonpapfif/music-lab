from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections import Counter
from typing import Any

import librosa
import mir_eval.transcription
import numpy as np
import soundfile as sf
import torch
from numpy.typing import NDArray
from scipy.signal import butter, find_peaks, resample_poly, sosfilt

from scripts.continuous_research import save_checkpoint, timestamp, write_json
from scripts.evaluate_notes import note_arrays, score_notes
from scripts.midi_to_notes import read_midi
from scripts.prepare_research_data import OPEN_PITCHES
from scripts.research_model import (
    FRAMES,
    HOP,
    KINDS,
    LOW,
    PITCHES,
    ROOT,
    SAMPLES,
    SR,
    PitchNetwork,
    chord_shapes,
    decode,
    evaluate_model,
    features,
    load_bank,
    make_example,
)

OUTPUT = ROOT / "runs/audit-2026-10-31"
Example = tuple[Any, ...]
Notes = list[dict[str, Any]]


def onset_decode(
    probabilities: NDArray[np.float32], kind: int, active_threshold: float, onset_threshold: float
) -> Notes:
    result: Notes = []
    for pitch in range(PITCHES):
        active = probabilities[kind * 3, pitch] >= active_threshold
        changes = np.diff(np.pad(active.astype(int), (1, 1)))
        for start, end in zip(
            np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True
        ):
            if end - start < 3:
                continue
            onset = probabilities[kind * 3 + 1, pitch, start:end]
            peaks, _ = find_peaks(np.pad(onset, (1, 1)), height=onset_threshold, distance=3)
            boundaries = [int(start + peak - 1) for peak in peaks]
            if not boundaries:
                continue
            for left, right in zip(boundaries, [*boundaries[1:], int(end)], strict=True):
                if right - left >= 3:
                    result.append(
                        {
                            "start_seconds": left * HOP / SR,
                            "end_seconds": right * HOP / SR,
                            "midi_pitch": LOW + pitch,
                            "kind": KINDS[kind],
                        }
                    )
    return result


def infer(model: PitchNetwork, x: NDArray[np.float32]) -> NDArray[np.float32]:
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(x[None]).to("mps")).sigmoid().cpu().numpy()[0]


def local_normalization(model: PitchNetwork, x: NDArray[np.float32]) -> NDArray[np.float32]:
    block = 100
    context = (FRAMES - block) // 2
    padded = np.pad(x, ((0, 0), (0, 0), (context, FRAMES)), mode="edge")
    output = []
    for start in range(0, x.shape[-1], block):
        window = padded[:, :, start : start + FRAMES].copy()
        window = (window - window.mean()) / max(float(window.std()), 1e-4)
        output.append(infer(model, window)[:, :, context : context + block])
    return np.concatenate(output, axis=-1)[:, :, : x.shape[-1]]


def reference_notes(example: Example, kind: int) -> Notes:
    return [
        {"start_seconds": s, "end_seconds": e, "midi_pitch": p, "kind": KINDS[kind]}
        for s, e, p, origin in example[2]
        if origin == kind
    ]


def total_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(r["matched_notes"] for r in rows)
    fp = sum(r["false_positives"] for r in rows)
    fn = sum(r["false_negatives"] for r in rows)
    return {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / (2 * tp + fp + fn)}


def decoder_metrics(
    examples: list[Example],
    probabilities: list[NDArray[np.float32]],
    active: float | None = None,
    onset: float | None = None,
) -> dict[str, Any]:
    by_kind: dict[str, Any] = {}
    absent_counts: Counter[str] = Counter()
    for kind, name in enumerate(KINDS):
        rows = []
        for example, prediction in zip(examples, probabilities, strict=True):
            reference = reference_notes(example, kind)
            estimate = (
                decode(prediction, kind)
                if active is None or onset is None
                else onset_decode(prediction, kind, active, onset)
            )
            rows.append(score_notes(reference, estimate, 0.05, False))
            if not reference:
                absent_counts[f"{example[3]}:{name}"] += len(estimate)
        by_kind[name] = total_counts(rows)
    return {
        "by_kind": by_kind,
        "mean_note_f1": float(np.mean([row["f1"] for row in by_kind.values()])),
        "false_notes_on_absent_origins": dict(absent_counts),
    }


def matches(reference: Notes, estimate: Notes, tolerance: float) -> list[tuple[int, int]]:
    if not reference or not estimate:
        return []
    ri, rp = note_arrays(reference)
    ei, ep = note_arrays(estimate)
    return mir_eval.transcription.match_notes(
        ri, rp, ei, ep, onset_tolerance=tolerance, pitch_tolerance=50, offset_ratio=None
    )


def error_details(reference: Notes, estimate: Notes) -> dict[str, Any]:
    paired = matches(reference, estimate, 0.05)
    matched_estimates = {j for _, j in paired}
    buckets: Counter[str] = Counter()
    failures = []
    for index, note in enumerate(estimate):
        if index in matched_estimates:
            continue
        start, pitch = note["start_seconds"], note["midi_pitch"]
        same = [n for n in reference if n["midi_pitch"] == pitch]
        nearby = [n for n in same if abs(n["start_seconds"] - start) <= 0.2]
        if nearby:
            nearest = min(nearby, key=lambda n: abs(n["start_seconds"] - start))
            delta = start - nearest["start_seconds"]
            category = "extra_attack_within_50ms" if abs(delta) <= 0.05 else "onset_50_to_200ms"
        elif any(n["start_seconds"] <= start < n["end_seconds"] for n in same):
            category, delta = "same_pitch_during_sustain", None
        else:
            concurrent = [
                n for n in reference if n["start_seconds"] - 0.1 <= start <= n["end_seconds"]
            ]
            intervals = [pitch - n["midi_pitch"] for n in concurrent]
            category = (
                "octave_candidate"
                if any(abs(d) in (12, 24) for d in intervals)
                else "upper_harmonic_candidate"
                if any(d in (19, 28, 31) for d in intervals)
                else "other_pitch_or_unlabeled"
            )
            delta = None
        buckets[category] += 1
        failures.append({**note, "category": category, "nearest_onset_delta_seconds": delta})
    loose = matches(reference, estimate, 0.2)
    deltas = [estimate[j]["start_seconds"] - reference[i]["start_seconds"] for i, j in loose]
    return {
        "baseline": score_notes(reference, estimate, 0.05, False),
        "tolerance_sweep": {
            str(ms): score_notes(reference, estimate, ms / 1000, False)
            for ms in (10, 25, 50, 100, 200)
        },
        "false_positive_categories": dict(buckets),
        "unmatched_estimates": failures,
        "matched_200ms_onset_delta_median_seconds": float(np.median(deltas)) if deltas else None,
        "interpretation": "Diagnostic error candidates against unreviewed source MIDI",
    }


def external_inputs() -> tuple[dict[str, NDArray[np.float32]], Notes]:
    root = ROOT / "data/continuous-v1/P3_music"
    inputs = {}
    for name in ("directinput", "micamp"):
        path = root / f"audio/{name}/{name}_01.wav"
        audio, rate = sf.read(path, frames=16 * 48000, dtype="float32", always_2d=True)
        if rate != 48000:
            raise ValueError("Unexpected external source sample rate")
        inputs[name] = features(resample_poly(audio, 147, 320, axis=0).astype(np.float32))
    reference = [
        {**n, "end_seconds": min(n["end_seconds"], 16.0)}
        for n in read_midi(root / "midi/midi_01.mid")
        if n["start_seconds"] < 16
    ]
    return inputs, reference


def clipped_decode(prediction: NDArray[np.float32], parameters: dict[str, float] | None) -> Notes:
    notes = (
        decode(prediction, 0)
        if parameters is None
        else onset_decode(prediction, 0, parameters["active"], parameters["onset"])
    )
    return [
        {**n, "end_seconds": min(n["end_seconds"], 16.0)} for n in notes if n["start_seconds"] < 16
    ]


def bank_audit() -> dict[str, Any]:
    result = {}
    for name in ("train_p1", "validation_p2"):
        bank = load_bank(ROOT / f"data/continuous-v1/{name}.npz")
        rows = []
        for (string, fret), wave in bank.items():
            f0 = librosa.yin(wave, fmin=60, fmax=1600, sr=SR, frame_length=2048, hop_length=512)
            times = np.arange(len(f0)) * 512 / SR
            observed = float(np.median(f0[(times >= 0.08) & (times < 0.65)]))
            expected = OPEN_PITCHES[string] + fret
            cents = 1200 * np.log2(observed / (440 * 2 ** ((expected - 69) / 12)))
            rows.append({"string": string, "fret": fret, "cents_from_label": float(cents)})
        result[name] = {
            "assets": len(rows),
            "median_absolute_cents": float(np.median([abs(r["cents_from_label"]) for r in rows])),
            "over_60_cent_candidates": [r for r in rows if abs(r["cents_from_label"]) > 60],
            "method": "YIN median from 80 to 650 ms; algorithmic cross-check, not human truth",
        }
    return result


def controlled_inputs(model: PitchNetwork, parameters: dict[str, float]) -> dict[str, Any]:
    bank = load_bank(ROOT / "data/continuous-v1/validation_p2.npz")
    clean_results: dict[str, Any] = {}
    for effect in ("clean", "drive"):
        rows = []
        intervals: Counter[int] = Counter()
        generated_counts: Counter[str] = Counter()
        for string in range(1, 7):
            for fret in (0, 12):
                if (string, fret) not in bank:
                    continue
                audio = np.zeros(SAMPLES, dtype=np.float32)
                left, right = round(0.25 * SR), round(0.8 * SR)
                asset = bank[(string, fret)][: right - left].copy()
                asset[-220:] *= np.linspace(1, 0, 220, dtype=np.float32)
                audio[left:right] = asset * 0.6
                if effect == "drive":
                    audio = sosfilt(
                        butter(2, 4500, fs=SR, output="sos"), np.tanh(8 * audio)
                    ).astype(np.float32)
                pitch = OPEN_PITCHES[string] + fret
                reference = [
                    {
                        "start_seconds": 0.25,
                        "end_seconds": 0.8,
                        "midi_pitch": pitch,
                        "kind": "performed",
                    }
                ]
                prediction = infer(model, features(audio))
                original = decode(prediction, 0)
                candidate = onset_decode(prediction, 0, parameters["active"], parameters["onset"])
                rows.append(
                    {
                        "original": score_notes(reference, original, 0.05, False),
                        "onset_required": score_notes(reference, candidate, 0.05, False),
                    }
                )
                intervals.update(
                    int(n["midi_pitch"] - pitch) for n in original if n["midi_pitch"] != pitch
                )
                for kind in (1, 2):
                    generated_counts[KINDS[kind]] += len(decode(prediction, kind))
        clean_results[effect] = {
            "examples": len(rows),
            "original": total_counts([r["original"] for r in rows]),
            "onset_required": total_counts([r["onset_required"] for r in rows]),
            "wrong_pitch_note_intervals": dict(intervals),
            "false_effect_notes": dict(generated_counts),
        }
    noise_results = []
    noise = np.random.default_rng(371).normal(size=SAMPLES).astype(np.float32)
    for scale in (0.0, 0.000001, 0.0001, 0.01):
        prediction = infer(model, features(noise * scale))
        noise_results.append(
            {
                "noise_standard_deviation": scale,
                "original_false_notes": {
                    name: len(decode(prediction, k)) for k, name in enumerate(KINDS)
                },
                "onset_required_false_notes": {
                    name: len(
                        onset_decode(prediction, k, parameters["active"], parameters["onset"])
                    )
                    for k, name in enumerate(KINDS)
                },
            }
        )
    return {"isolated_notes": clean_results, "silence_and_noise": noise_results}


def inspect_checkpoint(
    validation: list[Example], inputs: dict[str, NDArray[np.float32]], reference: Notes
) -> dict[str, Any]:
    snapshot = OUTPUT / "snapshot-best.pt"
    shutil.copyfile(ROOT / "models/continuous/best.pt", snapshot)
    checkpoint = torch.load(snapshot, map_location="cpu", weights_only=True)
    model = PitchNetwork(checkpoint["settings"]["width"]).to("mps")
    model.load_state_dict(checkpoint["model"])
    probabilities = [infer(model, example[0]) for example in validation]
    baseline = decoder_metrics(validation, probabilities)
    sweep = []
    for active in (0.5, 0.65, 0.8, 0.9):
        for onset in (0.3, 0.5, 0.7):
            sweep.append(
                {
                    "active": active,
                    "onset": onset,
                    **decoder_metrics(validation, probabilities, active, onset),
                }
            )
    selected = max(sweep, key=lambda row: row["mean_note_f1"])
    parameters = {key: selected[key] for key in ("active", "onset")}
    external = {}
    cached: dict[str, Any] = {}
    for name, x in inputs.items():
        for normalization in ("whole_16_seconds", "local_2_seconds"):
            prediction = (
                infer(model, x)
                if normalization == "whole_16_seconds"
                else local_normalization(model, x)
            )
            cached[f"{name}_{normalization}"] = prediction
            original = clipped_decode(prediction, None)
            candidate = clipped_decode(prediction, parameters)
            external[f"{name}:{normalization}"] = {
                "original": error_details(reference, original),
                "onset_required": error_details(reference, candidate),
                "original_notes": original,
                "onset_required_notes": candidate,
            }
    np.savez_compressed(OUTPUT / "snapshot-predictions.npz", **cached)
    report = {
        "created_at": timestamp(),
        "checkpoint": {
            "trial": checkpoint["trial"],
            "step": checkpoint["step"],
            "settings": checkpoint["settings"],
            "fingerprint": checkpoint["fingerprint"],
            "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        },
        "synthetic_original": baseline,
        "decoder_sweep": sweep,
        "decoder_selected_on_synthetic_only": parameters,
        "external_development": external,
        "reference_notes": reference,
        "bank_pitch_crosscheck": bank_audit(),
        "controlled_inputs": controlled_inputs(model, parameters),
        "target_positive_fraction_by_head": np.mean(
            np.stack([example[1] for example in validation]), axis=(0, 2, 3)
        ).tolist(),
        "labels_human_reviewed": False,
        "reserved_music02_used": False,
        "listening_reviewed": False,
    }
    write_json(OUTPUT / "checkpoint-audit.json", report)
    del model
    torch.mps.empty_cache()
    return parameters


def training_comparison(
    validation: list[Example],
    inputs: dict[str, NDArray[np.float32]],
    reference: Notes,
    parameters: dict[str, float],
) -> None:
    bank = load_bank(ROOT / "data/continuous-v1/train_p1.npz")
    shapes = chord_shapes(bank)
    rows = []
    started = time.monotonic()
    for name, positive_weights in (("original", (20, 50, 50)), ("lower_weight", (4, 10, 10))):
        seed = 104731
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = PitchNetwork(24).to("mps")
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        weight = torch.tensor(positive_weights * 3, dtype=torch.float32, device="mps").reshape(
            9, 1, 1
        )
        for step in range(1, 6001):
            model.train()
            batch = [make_example(bank, shapes, rng) for _ in range(8)]
            x = torch.from_numpy(np.stack([example[0] for example in batch])).to("mps")
            y = torch.from_numpy(np.stack([example[1] for example in batch])).to("mps")
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(x), y, pos_weight=weight
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite audit training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            if step % 100 == 0:
                progress = {
                    "status": "training_comparison",
                    "arm": name,
                    "step": step,
                    "steps_per_arm": 6000,
                    "loss": float(loss.detach().cpu()),
                    "updated_at": timestamp(),
                    "elapsed_seconds": time.monotonic() - started,
                    "llm_calls": 0,
                    "external_api_calls": 0,
                }
                write_json(OUTPUT / "status.json", progress)
                print(json.dumps(progress), flush=True)
            if step not in (2000, 4000, 6000):
                continue
            synthetic = evaluate_model(model, validation, "mps")
            external = {}
            for source, values in inputs.items():
                prediction = infer(model, values)
                external[source] = {
                    "original": score_notes(
                        reference, clipped_decode(prediction, None), 0.05, False
                    ),
                    "onset_required": score_notes(
                        reference, clipped_decode(prediction, parameters), 0.05, False
                    ),
                }
            row = {
                "arm": name,
                "positive_weights": list(positive_weights),
                "seed": seed,
                "width": 24,
                "learning_rate": 0.001,
                "step": step,
                "synthetic": synthetic,
                "external_development": external,
                "completed_at": timestamp(),
            }
            rows.append(row)
            save_checkpoint(
                OUTPUT / f"{name}-{step}.pt", {"model": model.state_dict(), "audit": row}
            )
            write_json(OUTPUT / "training-comparison.json", rows)
            print(json.dumps({"evaluation": row}), flush=True)
        del model, optimizer
        torch.mps.empty_cache()
    write_json(
        OUTPUT / "status.json",
        {
            "status": "complete",
            "updated_at": timestamp(),
            "elapsed_seconds": time.monotonic() - started,
            "llm_calls": 0,
            "external_api_calls": 0,
        },
    )


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "checkpoint-audit.json").exists():
        raise FileExistsError("Preserve the existing audit before rerunning it")
    torch.set_num_threads(4)
    config = json.loads((ROOT / "config/continuous-research.json").read_text())
    bank = load_bank(ROOT / "data/continuous-v1/validation_p2.npz")
    shapes = chord_shapes(bank)
    rng = np.random.default_rng(config["validation_seed"])
    modes = ("clean", "drive", "delay", "octave", "drive_delay")
    validation = [
        make_example(bank, shapes, rng, modes[i % len(modes)])
        for i in range(config["validation_examples"])
    ]
    inputs, reference = external_inputs()
    parameters = inspect_checkpoint(validation, inputs, reference)
    print("Checkpoint diagnostics saved; starting controlled local training comparison", flush=True)
    training_comparison(validation, inputs, reference, parameters)


if __name__ == "__main__":
    main()
