"""Compare frozen synth-note candidates without changing the audio or its clock."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment, minimize
from scipy.signal import resample_poly
from scipy.special import expit

from acoustic.features import RATE, Audio
from acoustic.media import decode
from acoustic.note_model import BasicPitch, NoteSpan
from acoustic.synth_pitch import (
    SHIFTS,
    correct_onsets,
    hypothesis_features,
    select_hypotheses,
    spectral_features,
)
from research.score_loss_ground_truth import fidelity, read_midi
from research.synth_duration import measure, paired_interval, spans

Record = dict[str, Any]


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pitch_metrics(reference: list[NoteSpan], estimate: list[NoteSpan]) -> Record:
    """One-to-one onset matching, preferring exact then nearest pitch.

    Report register error conditional on matching pitch class, and all-pitch
    error on the onset-matched population. Unmatched notes are reported separately.
    """
    result = measure(reference, estimate)
    counts = {"exact": 0, "octave": 0, "fifth": 0, "semitone": 0, "other": 0}
    errors: list[int] = []
    register: list[int] = []
    used: set[int] = set()
    layer_extra = 0
    if reference and estimate:
        onset = np.abs(
            np.array([n.start for n in reference])[:, None] - [n.start for n in estimate]
        )
        pitch = np.abs(
            np.array([n.pitch for n in reference])[:, None] - [n.pitch for n in estimate]
        )
        valid = onset <= 0.05
        # Favor exact matches, then octave, then closest pitch. Maximum cardinality first.
        cost = np.where(pitch == 0, 0, np.where(pitch % 12 == 0, 1, 2 + pitch / 128))
        rows, cols = linear_sum_assignment(
            np.where(valid, cost + onset, 10 * (1 + min(pitch.shape)))
        )
        for i, j in zip(rows, cols):
            if not valid[i, j]:
                continue
            used.add(int(j))
            err = int(pitch[i, j])
            errors.append(err)
            if err % 12 == 0:
                register.append(err)
            kind = (
                "exact"
                if err == 0
                else "octave"
                if err % 12 == 0
                else "fifth"
                if err % 12 in (5, 7)
                else "semitone"
                if err % 12 in (1, 11)
                else "other"
            )
            counts[kind] += 1
    for j, note in enumerate(estimate):
        if j in used:
            continue
        if any(
            abs(note.pitch - r.pitch) in {12, 19, 24}
            and abs(note.start - r.start) <= 0.05
            and min(note.end, r.end) > max(note.start, r.start)
            for r in reference
        ):
            layer_extra += 1
    legacy = fidelity(reference, estimate)
    return {
        **result,
        **counts,
        "legacy_register_mae": legacy["matched_pitch_class_register_mae"],
        "legacy_register_n": legacy["matched_register_samples"],
        "layer_extra": layer_extra,
        "misses": len(reference) - len(errors),
        "extras": len(estimate) - len(errors),
        "register_mae": float(np.mean(register)) if register else None,
        "register_n": len(register),
        "pitch_mae": float(np.mean(errors)) if errors else None,
    }


def common_register(
    reference: list[NoteSpan], base: list[NoteSpan], candidate: list[NoteSpan]
) -> Record:
    """Register errors on the same reference notes matched by pitch class in both runs."""

    def match(estimate: list[NoteSpan]) -> dict[int, int]:
        if not reference or not estimate:
            return {}
        onset = np.abs(
            np.array([n.start for n in reference])[:, None] - [n.start for n in estimate]
        )
        pitch = np.abs(
            np.array([n.pitch for n in reference])[:, None] - [n.pitch for n in estimate]
        )
        valid = (onset <= 0.05) & (pitch % 12 == 0)
        cost = np.where(valid, pitch / 128 + onset, 10 * (1 + min(pitch.shape)))
        rows, cols = linear_sum_assignment(cost)
        return {int(i): int(pitch[i, j]) for i, j in zip(rows, cols) if valid[i, j]}

    a, b = match(base), match(candidate)
    common = sorted(a.keys() & b.keys())
    return {
        "n": len(common),
        "base_n": len(a),
        "candidate_n": len(b),
        "base": float(np.mean([a[i] for i in common])) if common else None,
        "candidate": float(np.mean([b[i] for i in common])) if common else None,
    }


def slakh_items(root: Path, split: str) -> list[Record]:
    path = root / "score-loss/round2/manifests" / f"{split}.json"
    return [
        {**d, "condition": "slakh", "family": "lead" if d["program"] <= 87 else "pad"}
        for d in json.loads(path.read_text())
        if 80 <= d["program"] <= 95
    ]


def minifreak_items(root: Path, split: str) -> list[Record]:
    data = root / "synth-tone/data-5.1.2"
    midi = data / "performance.mid"
    reference = [asdict(n) for n in read_midi(midi)]
    families = {"lead", "pad", "strings", "pluck", "brass"}
    rows: list[Record] = []
    for path in sorted(data.glob("*/item.json")):
        item = json.loads(path.read_text())
        if item["split"] != split or item["label"] not in families or "error" in item:
            continue
        for take in ("repeat", "complex"):
            record = item["takes"][take]
            if "error" in record:
                continue
            source = path.parent / f"{take}.wav"
            rows.append(
                {
                    "id": f"mf-{path.parent.name}-{take}",
                    "group": f"mf-{path.parent.name}",
                    "split": split,
                    "condition": "mf-clean",
                    "family": item["label"],
                    "source": str(source),
                    "source_sha256": record["wav_sha256"],
                    "label": str(midi),
                    "label_sha256": digest(midi),
                    "reference": reference,
                }
            )
    if split == "test":
        mix = root / "synth-tone/fresh-test-mixture"
        receipt = json.loads((mix / "mix.json").read_text())
        for row in receipt["segments"]:
            if row["label"] not in families:
                continue
            for condition, name in (
                ("mf-mixture", "mix.wav"),
                ("mf-separated", "separated/synth.wav"),
            ):
                source = mix / name
                rows.append(
                    {
                        "id": f"{condition}-{row['id']}-{row['kind']}",
                        "group": f"mf-{row['id']}",
                        "condition": condition,
                        "split": split,
                        "family": row["label"],
                        "source": str(source),
                        "source_sha256": digest(source),
                        "label": str(midi),
                        "label_sha256": digest(midi),
                        "reference": reference,
                        "offset": row["offset"] / 48000,
                        "duration": row["count"] / 48000,
                    }
                )
    return rows


def probe_items(root: Path, split: str, *, verified: bool = False) -> list[Record]:
    directory = "verified-probes" if verified else "probes"
    manifest = root / "synth-pitch" / directory / "manifest.json"
    if not manifest.is_file():
        return []
    return [
        {
            "id": f"probe-{d['id']}",
            "group": f"probe-{d['id']}",
            "condition": "mf-verified-probe" if verified else "mf-probe",
            "family": d["kind"],
            "split": split,
            "source": d["audio"],
            "source_sha256": d["wav_sha256"],
            "label": d["midi"],
            "label_sha256": d["midi_sha256"],
            "reference": [asdict(n) for n in read_midi(Path(d["midi"]))],
        }
        for d in json.loads(manifest.read_text())
        if d["split"] == split and "error" not in d
    ]


def round3_items(root: Path) -> list[Record]:
    """Independent source identities, one fixed complex take per lead/pad/pluck patch."""
    receipt = root / "synth-tone/round3/test/manifest.json"
    manifest = json.loads(receipt.read_text())
    data = Path(manifest["dataset"])
    midi = data / "performance.mid"
    label_hash = digest(midi)
    if label_hash != manifest["midi_sha256"]:
        raise ValueError("Round 3 MIDI identity mismatch")
    reference = [asdict(n) for n in read_midi(midi)]
    rows = []
    hashes: dict[Path, str] = {}
    for segment in manifest["segments"]:
        if segment["kind"] != "complex" or segment["label"] not in {"lead", "pad", "pluck"}:
            continue
        ident = segment["id"]
        batch = Path(segment["batch"])
        clean = data / ident / "complex.wav"
        if digest(clean) != segment["wav_sha256"]:
            raise ValueError(f"Round 3 render identity mismatch: {ident}")
        for condition, source in (
            ("mf-round3-clean", clean),
            ("mf-round3-mixture", batch / "mix.wav"),
            ("mf-round3-separated", batch / "separated/synth.wav"),
        ):
            if source not in hashes:
                hashes[source] = digest(source)
            row = {
                "id": f"{condition}-{ident}",
                "group": f"round3-{ident}",
                "condition": condition,
                "split": "test",
                "family": segment["label"],
                "source": str(source),
                "source_sha256": hashes[source],
                "label": str(midi),
                "label_sha256": label_hash,
                "reference": reference,
                "snr_db": segment["snr_db"],
            }
            if condition != "mf-round3-clean":
                row.update(offset=segment["offset"] / 48000, duration=segment["count"] / 48000)
            rows.append(row)
    if len(rows) != 42 * 3:
        raise ValueError("Unexpected Round 3 lead/pad/pluck cohort")
    return rows


def item_audio(item: Record) -> Audio:
    path = Path(item["source"])
    if not item["condition"].endswith(("-mixture", "-separated")):
        return decode(path)
    with sf.SoundFile(path) as handle:
        rate = handle.samplerate
        handle.seek(round(item["offset"] * rate))
        x = handle.read(round(item["duration"] * rate), dtype="float64", always_2d=True).mean(
            axis=1
        )
    from math import gcd

    divisor = gcd(rate, RATE)
    return np.asarray(resample_poly(x, RATE // divisor, rate // divisor), dtype=np.float64)


def verify_items(items: list[Record]) -> None:
    hashes: dict[Path, str] = {}
    for item in items:
        for kind in ("source", "label"):
            path = Path(item[kind])
            if path not in hashes:
                hashes[path] = digest(path)
            if hashes[path] != item[f"{kind}_sha256"]:
                raise ValueError(f"Identity mismatch: {item['id']} {kind}")


def build(
    root: Path, output: Path, split: str, *, round3: bool = False, verified: bool = False
) -> None:
    if (round3 or verified) and split != "test":
        raise ValueError("Supplemental probes and Round 3 are independent test only")
    if round3 and verified:
        raise ValueError("Select one supplemental cohort")
    if verified:
        items = probe_items(root, split, verified=True)
    elif round3:
        items = round3_items(root)
    else:
        items = slakh_items(root, split) + minifreak_items(root, split) + probe_items(root, split)
    verify_items(items)
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(json.dumps(items, indent=2) + "\n")
    model = BasicPitch()
    for item in items:
        x = item_audio(item)
        base = model.predict(x, family="synth")
        row = {"item": item, "notes": [asdict(n) for n in base]}
        (output / f"{item['id']}.json").write_text(json.dumps(row, indent=2) + "\n")
        print(item["id"], len(base), flush=True)


def cluster_interval(rows: list[Record], field: str) -> Record:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        a, b = row["base"][field], row["candidate"][field]
        if a is not None and b is not None:
            grouped.setdefault(row["item"]["group"], []).append(b - a)
    if not grouped:
        return {}
    groups = list(grouped.values())
    sizes = np.array([len(g) for g in groups])
    sums = np.array([sum(g) for g in groups])
    rng = np.random.default_rng(20261203)
    selected = rng.integers(0, len(groups), size=(10000, len(groups)))
    sampled = sums[selected].sum(axis=1) / sizes[selected].sum(axis=1)
    return {
        "groups": len(groups),
        "low": float(np.quantile(sampled, 0.025)),
        "high": float(np.quantile(sampled, 0.975)),
    }


def summarize(rows: list[Record]) -> Record:
    output: Record = {}
    for condition in sorted({r["item"]["condition"] for r in rows}):
        group = [r for r in rows if r["item"]["condition"] == condition]
        summary: Record = {"count": len(group)}
        for field in (
            "onset_f1",
            "offset_f1",
            "register_mae",
            "pitch_mae",
            "legacy_register_mae",
            "duration_mae",
            "sustain_iou",
        ):
            pairs = [
                (r["base"][field], r["candidate"][field])
                for r in group
                if r["base"][field] is not None and r["candidate"][field] is not None
            ]
            if not pairs:
                continue
            a, b = map(list, zip(*pairs))
            summary[field] = {
                "base": float(np.mean(a)),
                "candidate": float(np.mean(b)),
                "base_sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
                "candidate_sd": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
                "paired": paired_interval(a, b),
                "cluster": cluster_interval(group, field),
            }
        output[condition] = summary
    return output


def load_baseline(directory: Path) -> list[Record]:
    items = json.loads((directory / "manifest.json").read_text())
    rows = [json.loads((directory / f"{i['id']}.json").read_text()) for i in items]
    if any(row["item"] != item for row, item in zip(rows, items, strict=True)):
        raise ValueError("Baseline item does not match its manifest")
    return rows


def training_arrays(row: Record) -> tuple[list[NoteSpan], Audio, Audio]:
    """No reference reaches the acoustic feature extractor."""
    notes = spans(row["notes"])
    x = item_audio(row["item"])
    spectral = spectral_features(x, notes)
    corrected = correct_onsets(x, notes)
    features = hypothesis_features(corrected, spectral)
    ref = spans(row["item"]["reference"])
    target_pitch = np.array([n.pitch for n in ref])
    target_time = np.array([n.start for n in ref])
    labels = np.array(
        [
            [
                float(
                    np.any((np.abs(target_time - n.start) <= 0.05) & (target_pitch == n.pitch + k))
                )
                if 21 <= n.pitch + k <= 108
                else 0.0
                for k in SHIFTS
            ]
            for n in corrected
        ],
        dtype=np.float64,
    ).reshape(len(notes), len(SHIFTS))
    return corrected, features, labels


def fit_weights(arrays: list[tuple[list[NoteSpan], Audio, Audio]], l2: float = 0.05) -> Audio:
    """Fit an item-weighted regularized logistic ranker on tuning hypotheses."""
    x = np.concatenate([f.reshape(-1, f.shape[-1]) for _, f, _ in arrays])
    y = np.concatenate([labels.ravel() for _, _, labels in arrays])
    w = np.concatenate([np.ones(labels.size) / max(1, len(labels)) for _, _, labels in arrays])
    w *= len(arrays) / w.sum()

    def objective(coef: Audio) -> tuple[float, Audio]:
        z = x @ coef
        loss = float(np.sum(w * (np.logaddexp(0, z) - y * z)) + l2 * np.dot(coef[1:], coef[1:]))
        grad = x.T @ (w * (expit(z) - y))
        grad[1:] += 2 * l2 * coef[1:]
        return loss, grad

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Pitch ranker optimization failed: {result.message}")
    return np.asarray(result.x, dtype=np.float64)


def calibrate(directory: Path, output: Path) -> None:
    rows = sorted(load_baseline(directory), key=lambda r: r["item"]["id"])
    if not rows or any(r["item"]["split"] != "tune" for r in rows):
        raise ValueError("Calibration must use tuning items only")
    # Same-track Slakh stems and MiniFreak source-patch takes remain grouped.
    verify_items([r["item"] for r in rows])
    groups = sorted({r["item"]["group"] for r in rows})
    folds = {g: i % 5 for i, g in enumerate(groups)}
    arrays = [training_arrays(row) for row in rows]
    models = [
        fit_weights([a for r, a in zip(rows, arrays) if folds[r["item"]["group"]] != fold])
        for fold in range(5)
    ]
    results = []
    for row, (notes, features, _) in zip(rows, arrays):
        ref = spans(row["item"]["reference"])
        candidate = select_hypotheses(notes, features, models[folds[row["item"]["group"]]])
        results.append(
            {
                "item": row["item"],
                "base": pitch_metrics(ref, spans(row["notes"])),
                "candidate": pitch_metrics(ref, candidate),
            }
        )
    artifact = {
        "tune_manifest_sha256": digest(directory / "manifest.json"),
        "shifts": SHIFTS,
        "l2": 0.05,
        "threshold": -2.5,
        "merge_seconds": 0.075,
        "weights": fit_weights(arrays).tolist(),
        "cross_validation": summarize(results),
        "items": results,
    }
    with output.open("x") as handle:
        json.dump(artifact, handle, indent=2)
        handle.write("\n")


def evaluate(directory: Path, output: Path) -> None:
    rows = load_baseline(directory)
    verify_items([r["item"] for r in rows])
    model = BasicPitch(synth_pitch_ranker=True)
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for row in rows:
        item = row["item"]
        x = item_audio(item)
        ref = spans(item["reference"])
        baseline = spans(row["notes"])
        candidate = model.predict(x, family="synth")
        results.append(
            {
                "item": item,
                "base": pitch_metrics(ref, baseline),
                "candidate": pitch_metrics(ref, candidate),
                "common_register": common_register(ref, baseline, candidate),
            }
        )
        (output / f"{item['id']}.json").write_text(
            json.dumps(
                {
                    "notes": row["notes"],
                    "candidate_notes": [asdict(n) for n in candidate],
                    **results[-1],
                },
                indent=2,
            )
            + "\n"
        )
        print(item["id"], flush=True)
    (output / "summary.json").write_text(json.dumps(summarize(results), indent=2) + "\n")


class SavedPitchModel(BasicPitch):
    """Replay exact model spans on the prior frozen grid, not another inference run."""

    def __init__(self, notes: list[NoteSpan]):
        self.notes = notes

    def predict(
        self,
        x: Audio,
        *,
        family: str | None = None,
        guitar_baseline: list[NoteSpan] | None = None,
        guitar_from_mix: bool = False,
    ) -> list[NoteSpan]:
        if family == "guitar" and guitar_baseline is not None:
            guitar_baseline.extend(self.notes)
        return self.notes


def arranged(directory: Path, source_root: Path, output: Path) -> None:
    from research.synth_duration import analyze_frozen, stage_trace

    output.mkdir(parents=True, exist_ok=False)
    profiles = {
        name: json.loads((Path("profiles") / f"{name}.json").read_text())
        for name in ("band-live", "six-piece")
    }
    result = []
    paths = sorted(directory.glob("slakh-*.json"))
    if len(paths) != 32:
        raise ValueError("Expected the complete frozen 32-stem Slakh synth test cohort")
    for path in paths:
        row = json.loads(path.read_text())
        item = row["item"]
        ref = spans(item["reference"])
        verify_items([item])
        original = json.loads((source_root / item["id"] / "analysis/source.json").read_text())
        if original["mix_sha256"] != item["source_sha256"] or original["steps_per_beat"] != 4:
            raise ValueError(f"Frozen source clock mismatch: {item['id']}")
        out = output / item["id"]
        out.mkdir()
        docs = {
            mode: analyze_frozen(
                item,
                original,
                SavedPitchModel(spans(row["notes"] if mode == "base" else row["candidate_notes"])),
            )
            for mode in ("base", "candidate")
        }
        for name, profile in profiles.items():
            metrics = {}
            stages = {}
            for mode, doc in docs.items():
                guide = out / f"{name}-{mode}.mid"
                stages[mode] = stage_trace(doc, profile, ref, guide)
                metrics[mode] = pitch_metrics(ref, read_midi(guide))
            result.append({"item": {**item, "condition": name}, "stages": stages, **metrics})
        (out / "metrics.json").write_text(json.dumps(result[-2:], indent=2) + "\n")
        print(item["id"], flush=True)
    (output / "summary.json").write_text(json.dumps(summarize(result), indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("baseline")
    prepare.add_argument("root", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--split", required=True, choices=("tune", "test"))
    prepare.add_argument("--round3", action="store_true")
    prepare.add_argument("--verified-probes", action="store_true")
    fit = sub.add_parser("calibrate")
    fit.add_argument("baseline", type=Path)
    fit.add_argument("output", type=Path)
    verify = sub.add_parser("evaluate")
    verify.add_argument("baseline", type=Path)
    verify.add_argument("output", type=Path)
    replay = sub.add_parser("arranged")
    replay.add_argument("evaluation", type=Path)
    replay.add_argument("source_root", type=Path)
    replay.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "baseline":
        build(args.root, args.output, args.split, round3=args.round3, verified=args.verified_probes)
    elif args.command == "calibrate":
        calibrate(args.baseline, args.output)
    elif args.command == "evaluate":
        evaluate(args.baseline, args.output)
    else:
        arranged(args.evaluation, args.source_root, args.output)


if __name__ == "__main__":
    main()
