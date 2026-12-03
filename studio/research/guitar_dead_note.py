"""Pitch-free dead-note onset experiment; not a TAB note generator."""

import argparse
import hashlib
import itertools
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
from scipy.optimize import minimize
from scipy.special import expit

from acoustic.clock_features import HOP, RATE, _onsets, _rms
from acoustic.features import Audio
from acoustic.file_identity import file_sha256
from acoustic.transcription_media import decode
from research.guitar_technique import load, pairs, summarize

Record = dict[str, Any]


def transient_features(x: Audio) -> list[Record]:
    flux = _onsets(x)
    peak = float(np.max(flux))
    onsets = signal.find_peaks(
        flux, height=max(0.002, 0.035 * peak), prominence=max(0.001, 0.015 * peak), distance=5
    )[0]
    results = []
    for i in onsets:
        start = max(0.0, float(i * HOP / RATE))
        a = round(start * RATE)
        attack = x[a : min(len(x), a + round(0.055 * RATE))]
        tail = x[min(len(x), a + round(0.055 * RATE)) : min(len(x), a + round(0.105 * RATE))]
        if len(attack) < 1024 or _rms(attack) < 1e-5:
            continue
        segment = attack - np.mean(attack)
        corr = signal.correlate(segment, segment, mode="full", method="fft")[len(segment) - 1 :]
        lags = np.arange(16, 290)
        energy = np.r_[0, np.cumsum(segment**2)]
        denom = np.sqrt(energy[len(segment) - lags] * (energy[-1] - energy[lags]))
        q = float(np.max(corr[lags] / np.maximum(denom, 1e-10)))
        spectrum = abs(np.fft.rfft(segment * np.hanning(len(segment)))) ** 2
        hz = np.fft.rfftfreq(len(segment), 1 / RATE)
        band = spectrum[(hz >= 100) & (hz <= 6000)] + 1e-14
        flat = float(np.exp(np.mean(np.log(band))) / np.mean(band))
        bright = float(spectrum[hz >= 1800].sum() / max(spectrum.sum(), 1e-14))
        decay = float(
            np.clip(20 * np.log10(max(_rms(attack), 1e-8) / max(_rms(tail), 1e-8)), -70, 70)
        )
        crest = float(
            20 * np.log10(max(float(np.max(abs(attack))), 1e-8) / max(_rms(attack), 1e-8))
        )
        results.append(
            {
                "pitch": 0,
                "start": start,
                "end": start + 0.06,
                "features": [q, flat, bright, decay, crest, float(flux[i] / max(peak, 1e-8))],
            }
        )
    return results


def onset_refs(rows: list[Record]) -> list[Record]:
    groups: list[Record] = []
    for row in sorted(rows, key=lambda r: r["start"]):
        dead = "dead_note" in row["kinds"]
        if groups and row["start"] - groups[-1]["start"] <= 0.015:
            groups[-1]["dead"] |= dead
        else:
            groups.append({"pitch": 0, "start": row["start"], "end": row["end"], "dead": dead})
    return groups


def extract(items: list[Record]) -> list[Record]:
    rows = []
    for item in items:
        path = Path(item["audio"])
        x = decode(path)
        if "limit" in item:
            x = x[: round(item["limit"] * RATE)]
        rows.append(
            {
                "id": item["id"],
                "seconds": len(x) / RATE,
                "reference": onset_refs(item["reference"]),
                "candidates": transient_features(x),
            }
        )
    return rows


def counts(items: list[Record], scores: list[list[float]], threshold: float | None) -> Record:
    result = []
    for item, score in zip(items, scores):
        ref = [r for r in item["reference"] if r["dead"]]
        est = [
            c for c, s in zip(item["candidates"], score) if threshold is not None and s >= threshold
        ]
        tp = len(pairs(ref, est, 0.05))
        result.append(
            {"tp": tp, "fp": len(est) - tp, "fn": len(ref) - tp, "seconds": item["seconds"]}
        )
    return {**summarize(result), "per_item": result}


def fit(items: list[Record]) -> Record:
    features, labels = [], []
    for item in items:
        assignment = {
            j: item["reference"][i]["dead"]
            for i, j in pairs(item["reference"], item["candidates"], 0.05)
        }
        for j, c in enumerate(item["candidates"]):
            features.append(c["features"])
            labels.append(float(assignment.get(j, False)))
    x, y = np.array(features), np.array(labels)
    location = np.median(x, axis=0)
    scale = np.maximum(np.std(x, axis=0), 1e-4)
    z = np.column_stack((np.ones(len(x)), np.clip((x - location) / scale, -6, 6)))
    weights = np.where(y > 0, 0.5 / max(1, np.sum(y)), 0.5 / max(1, np.sum(1 - y)))

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        logits = z @ w
        reg = np.r_[0.0, w[1:]]
        return (
            float(np.sum(weights * (np.logaddexp(0, logits) - y * logits)) + 0.03 * np.sum(reg**2)),
            z.T @ (weights * (expit(logits) - y)) + 0.06 * reg,
        )

    model = minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    return {"location": location.tolist(), "scale": scale.tolist(), "weights": model.x.tolist()}


def rank(items: list[Record], method: str, policy: Record) -> list[list[float]]:
    output = []
    for item in items:
        scores = []
        for c in item["candidates"]:
            row = c["features"]
            if method == "physical":
                score = max(0.0, (1 - row[0]) * row[3]) * (0.1 + row[1])
            else:
                z = np.clip((np.array(row) - policy["location"]) / policy["scale"], -6, 6)
                score = float(expit(policy["weights"][0] + np.dot(z, policy["weights"][1:])))
            scores.append(score)
        output.append(scores)
    return output


def tune(items: list[Record]) -> Record:
    selected = {}
    for method, p in (("physical", {}), ("logistic", fit(items))):
        scores = rank(items, method, p)
        values = np.array([s for r in scores for s in r])
        best: Record = {"threshold": None, "metrics": counts(items, scores, None), "parameters": p}
        for threshold in sorted(set(np.quantile(values, np.linspace(0.5, 1, 201)))):
            if threshold <= 0:
                continue
            result = counts(items, scores, float(threshold))
            if (
                result["precision"] >= 0.9
                and result["fp_per_min"] <= 2
                and result["f1"] > best["metrics"]["f1"]
            ):
                best = {"threshold": float(threshold), "metrics": result, "parameters": p}
        selected[method] = best
    return selected


def prepare_controls(archive: Path, output: Path) -> None:
    """Independent players' documented dead-note count-in, with published onset CSVs."""
    output.mkdir(parents=True, exist_ok=True)
    records: list[Record] = []
    with zipfile.ZipFile(archive) as z:
        for guitar in ("Career SG", "Ibanez 2820"):
            prefix = f"IDMT-SMT-GUITAR_V2/dataset4/{guitar}/fast/classical/"
            files = sorted(
                n
                for n in z.namelist()
                if n.startswith(prefix + "annotation/onsets/") and n.endswith(".csv")
            )
            for name in files:
                stem = Path(name).stem
                chord_name = prefix + "annotation/chords/" + stem + ".csv"
                onset_data, chord_data = z.read(name), z.read(chord_name)
                chord_rows = chord_data.decode().strip().splitlines()
                first_music = float(chord_rows[0].split(",")[0])
                meter = int(chord_rows[-1].split(",")[0])
                match = re.search(r"_(\d+)BPM$", stem)
                if match is None:
                    raise ValueError(stem)
                beat = 60 / int(match.group(1))
                times = [
                    float(line.split(",")[0]) for line in onset_data.decode().strip().splitlines()
                ]
                control = [t for t in times if t < first_music - 0.2 * beat]
                if len(control) != 2 * meter or not all(
                    0.7 * beat <= b - a <= 1.3 * beat for a, b in itertools.pairwise(control)
                ):
                    records.append({"id": stem, "guitar": guitar, "status": "clock_mismatch"})
                    continue
                member = prefix + "audio/" + stem + ".wav"
                audio = Path(z.extract(member, output / "audio"))
                limit = (control[-1] + first_music) / 2
                item: Record = {
                    "id": guitar.replace(" ", "-") + "-" + stem,
                    "audio": str(audio),
                    "audio_sha256": file_sha256(audio),
                    "onset_member": name,
                    "onset_sha256": hashlib.sha256(onset_data).hexdigest(),
                    "chord_member": chord_name,
                    "chord_sha256": hashlib.sha256(chord_data).hexdigest(),
                    "reference": [
                        {"pitch": 0, "start": t, "end": t + 0.06, "kinds": ["dead_note"]}
                        for t in control
                    ],
                    "limit": limit,
                    "status": "ready",
                }
                records.append(item)
                (output / (item["id"] + ".json")).write_text(json.dumps(item, indent=2))
    (output / "control-manifest.txt").write_text(json.dumps(records, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policies", type=Path)
    parser.add_argument("--prepare-controls", action="store_true")
    args = parser.parse_args()
    if args.prepare_controls:
        prepare_controls(args.features, args.output)
        return
    items = extract(load(args.features))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "onset-features.json").write_text(json.dumps(items, indent=2))
    if args.policies is None:
        result = tune(items)
    else:
        policies = json.loads(args.policies.read_text())
        result = {
            method: counts(items, rank(items, method, p["parameters"]), p["threshold"])
            for method, p in policies.items()
        }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
