"""Prospective live release correction that preserves all admitted guitar attacks."""

from __future__ import annotations

import argparse
import importlib
import itertools
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.features import RATE, Audio
from acoustic.media import decode
from acoustic.note_model import BasicPitch, NoteSpan
from acoustic.note_release import match_release_candidates as release_correction
from research.chord_accuracy import digest, write
from research.live_transcription import (
    activations,
    filtered_waveform,
    noise_features,
    prediction_hash,
    predictions,
    spectral_components,
)
from research.live_transcription_data import guitar_record, render_item
from research.live_transcription_harmony import harmony_row
from research.live_transcription_summary import note_results
from research.transcription_gt.basic import Settings
from research.transcription_gt.metrics import score

Record = dict[str, Any]
CONDITIONS = ("clean", "crowd", "live", "room", "bleed")


def evaluated(row: Record, spans: list[NoteSpan]) -> Record:
    return score(
        [n for n in row["reference"] if n["start"] >= 0.10],
        [asdict(n) for n in spans if n.start >= 0.10],
    )


def tune_row(root: Path, row: Record, model: BasicPitch) -> Record:
    target = root / "release" / "tuning" / row["id"] / "result.json"
    if target.exists():
        return json.loads(target.read_text())
    x = decode(Path(row["audio"]))
    spec, power, local, stationary = spectral_components(x)
    features = noise_features(power, local, stationary)
    raw_activity, raw_attacks, baseline = activations(model, x, "guitar")
    base = evaluated(row, baseline)["offset"]["f1"]
    values = []
    for method in ("raw", "floor"):
        wave = filtered_waveform(x, spec, power, local, stationary, method)
        activity, attacks = raw_activity, raw_attacks
        if method != "raw":
            activity, attacks, _ = activations(model, wave, "guitar")
        for frame, weight in itertools.product((0.20, 0.35, 0.47, 0.60), (0.5, 1.0)):
            params = Settings(frame, 0.70, 4)
            alt = predictions(wave, activity, attacks, params, "guitar", True)
            corrected = release_correction(baseline, alt, weight, len(x) / RATE)
            result = evaluated(row, corrected)
            values.append(
                {
                    "method": method,
                    "settings": asdict(params),
                    "weight": weight,
                    "offset_gain": result["offset"]["f1"] - base,
                }
            )
    record = {
        **{k: row[k] for k in ("id", "song", "group", "dataset", "condition")},
        "features": features,
        "base_offset_f1": base,
        "values": values,
    }
    write(target, record)
    return record


def choose(rows: list[Record]) -> Record:
    clean = [r for r in rows if r["condition"] == "clean"]
    dirty = [r for r in rows if r["condition"] != "clean"]
    candidates = []
    for feature in ("broadband", "floor"):
        maximum = max(r["features"][feature] for r in clean)
        for multiplier in (1.01, 1.15, 1.35):
            cutoff = maximum * multiplier
            for index, candidate in enumerate(dirty[0]["values"]):
                gains = [
                    r["values"][index]["offset_gain"] if r["features"][feature] > cutoff else 0.0
                    for r in dirty
                ]
                candidates.append(
                    {
                        **{k: candidate[k] for k in ("method", "settings", "weight")},
                        "feature": feature,
                        "cutoff": cutoff,
                        "gain": float(np.mean(gains)),
                        "triggered": sum(r["features"][feature] > cutoff for r in dirty),
                    }
                )
    candidates.sort(key=lambda r: (r["gain"], -r["triggered"]), reverse=True)
    return {"selected": candidates[0], "candidates": candidates}


def prepare(root: Path) -> None:
    out = root / "release"
    out.mkdir(exist_ok=True)
    if not (out / "selection.json").exists():
        rows = [
            r
            for r in json.loads((root / "tune-manifest.json").read_text())
            if r["dataset"] == "guitarset"
            and r["group"].endswith("2")
            and r["condition"] in ("clean", "crowd", "live")
        ]
        model = BasicPitch()
        tuning = []
        for row in rows:
            tuning.append(tune_row(root, row, model))
            print("tune", row["id"], flush=True)
        write(out / "tuning-rows.json", tuning)
        write(out / "selection.json", choose(tuning))
    source = json.loads((root.parent / "chords/guitarset-manifest.json").read_text())
    used = {r["id"] for r in json.loads((root / "manifest.json").read_text())}
    used.update(r["id"] for r in json.loads((root / "confirmation/manifest.json").read_text()))
    records = []
    for row in source:
        player, song, role = row["id"].split("_")
        group = song.split("-")[0]
        if int(player) >= 3 and group.endswith("1") and role == "comp":
            if row["id"] in used:
                raise ValueError(f"Release test performance already used: {row['id']}")
            records.append(guitar_record({**row, "split": "test", "group": group}))
    if len(records) != 30:
        raise ValueError("Expected 30 prospective release test performances")
    write(out / "manifest.json", records)
    cases = []
    for record in records:
        cases.extend(render_item(root, record, CONDITIONS, output_root=out))
    write(out / "test-manifest.json", cases)
    write(
        out / "frozen.json",
        {
            "selection": digest(out / "selection.json"),
            "manifest": digest(out / "manifest.json"),
            "test-manifest": digest(out / "test-manifest.json"),
        },
    )


def predict_pair(
    model: BasicPitch, x: Audio, selected: Record
) -> tuple[list[NoteSpan], list[NoteSpan], dict[str, float], bool]:
    spec, power, local, stationary = spectral_components(x)
    features = noise_features(power, local, stationary)
    triggered = features[selected["feature"]] > selected["cutoff"] and selected["gain"] > 0
    if not triggered:
        notes = model.predict(x, family="guitar")
        return notes, notes, features, False
    method = selected["method"]
    wave = filtered_waveform(x, spec, power, local, stationary, method)
    activity, attacks, decoded = activations(model, wave, "guitar")
    baseline = decoded if method == "raw" else model.predict(x, family="guitar")
    alt = predictions(wave, activity, attacks, Settings(**selected["settings"]), "guitar", True)
    corrected = release_correction(baseline, alt, selected["weight"], len(x) / RATE)
    return baseline, corrected, features, True


def test(root: Path) -> None:
    out = root / "release"
    for key, expected in json.loads((out / "frozen.json").read_text()).items():
        if digest(out / (key + ".json")) != expected:
            raise ValueError(f"Changed release freeze: {key}")
    selected = json.loads((out / "selection.json").read_text())["selected"]
    model = BasicPitch()
    results = []
    for row in json.loads((out / "test-manifest.json").read_text()):
        target = out / "test" / row["id"] / "result.json"
        if target.exists():
            results.append(json.loads(target.read_text()))
            continue
        path = Path(row["audio"])
        if digest(path) != row["audio_sha256"]:
            raise ValueError(f"Changed source: {path}")
        baseline, candidate, features, triggered = predict_pair(model, decode(path), selected)
        if [(n.pitch, n.start) for n in candidate] != [(n.pitch, n.start) for n in baseline]:
            raise ValueError("Release correction changed admitted attacks")
        result = {
            **{k: row[k] for k in ("id", "song", "group", "dataset", "target", "condition")},
            "features": features,
            "triggered": triggered,
            "baseline": evaluated(row, baseline),
            "candidate": evaluated(row, candidate),
            "baseline_notes_sha256": prediction_hash(baseline),
            "candidate_notes_sha256": prediction_hash(candidate),
        }
        write(target, result)
        results.append(result)
        print(row["id"], flush=True)
    write(out / "test-rows.json", results)
    write(out / "summary.json", note_results(results))


def separated_diagnostic(root: Path) -> None:
    """Check the frozen release policy on actual cached, not proxy, stem estimates."""
    out = root / "release"
    selected = json.loads((out / "selection.json").read_text())["selected"]
    model = BasicPitch()
    results = []
    for item in json.loads((root / "manifest.json").read_text()):
        if item["dataset"] != "slakh" or item["split"] != "test":
            continue
        prior = root / "separated" / item["id"] / "guitar"
        receipt = json.loads((prior / "metrics.json").read_text())
        if receipt["audio_sha256"] != digest(Path(item["sw"]) / "guitar.wav"):
            raise ValueError("The cached SW raw output changed")
        path = prior / "delivered.wav"
        row = {"reference": item["notes"]["guitar"]}
        baseline, candidate, features, triggered = predict_pair(model, decode(path), selected)
        base_score = evaluated(row, baseline)
        if base_score != receipt["baseline"]:
            raise ValueError(f"Saved separated baseline mismatch: {item['id']}")
        results.append(
            {
                "id": item["id"],
                "group": item["group"],
                "dataset": "slakh",
                "target": "guitar",
                "condition": "live-separated",
                "features": features,
                "triggered": triggered,
                "baseline": base_score,
                "candidate": evaluated(row, candidate),
                "audio_sha256": digest(path),
            }
        )
        print(item["id"], flush=True)
    pm = importlib.import_module("pretty_midi")
    alignments = json.loads((root / "round1-alignments.json").read_text())
    for name in sorted({r["track"] for r in alignments}):
        matches = [r for r in alignments if r["track"] == name and r["class"] == "Guitar"]
        if any(not r["valid"] for r in matches):
            continue
        midi = pm.PrettyMIDI(
            str(
                root.parent
                / "arrangement-cover/Slakh2100_MIDIs/slakh2100_flac_redux/test"
                / name
                / "all_src.mid"
            )
        )
        from research.live_transcription_data import clip_notes

        reference = []
        for match in matches:
            if match["silent"]:
                continue
            instrument = midi.instruments[int(match["name"][1:])]
            reference.extend(
                clip_notes(
                    [{"start": n.start, "end": n.end, "pitch": n.pitch} for n in instrument.notes],
                    30.0,
                    match["offset"],
                )
            )
        if not reference:
            continue
        for condition in ("clean", "live"):
            path = (
                root.parent
                / "separation-sdr/runs/slakh-active"
                / condition
                / name
                / "guitar-bsroformer/guitar.flac"
            )
            baseline, candidate, features, triggered = predict_pair(model, decode(path), selected)
            results.append(
                {
                    "id": name,
                    "group": name,
                    "dataset": "slakh-round1",
                    "target": "guitar",
                    "condition": condition,
                    "features": features,
                    "triggered": triggered,
                    "baseline": evaluated({"reference": reference}, baseline),
                    "candidate": evaluated({"reference": reference}, candidate),
                    "audio_sha256": digest(path),
                }
            )
            print(name, condition, flush=True)
    write(out / "separated.json", results)
    write(out / "separated-summary.json", note_results(results))


def harmony_replay(root: Path, tag: str) -> None:
    """Use the real analyzer on paired clean/composite release confirmation recordings."""
    out = root / "release"
    items = {r["id"]: r for r in json.loads((out / "manifest.json").read_text())}
    results = []
    for row in json.loads((out / "test-manifest.json").read_text()):
        if row["condition"] not in ("clean", "live"):
            continue
        results.append(harmony_row(items[row["song"]], row, out / f"harmony-{tag}"))
        print(row["id"], flush=True)
    write(out / f"harmony-{tag}.json", results)


def product_transfer(root: Path) -> None:
    """Replay the adopted human release policy on the original Slakh proxy cohort."""
    out = root / "release"
    selected = json.loads((out / "selection.json").read_text())["selected"]
    model = BasicPitch()
    rows = []
    for item in json.loads((root / "test-manifest.json").read_text()):
        if item["dataset"] != "slakh" or item["target"] != "guitar":
            continue
        prior = json.loads((root / "test" / item["id"] / "result.json").read_text())
        path = Path(item["audio"])
        if digest(path) != item["audio_sha256"]:
            raise ValueError(f"Changed transfer audio: {path}")
        notes = model.predict(decode(path), family="guitar")
        actual = evaluated(item, notes)
        rows.append(
            {
                **prior,
                "candidate": actual,
                "candidate_notes_sha256": prediction_hash(notes),
                "triggered": prior["features"][selected["feature"]] > selected["cutoff"],
            }
        )
        print(item["id"], flush=True)
    write(out / "slakh-transfer.json", rows)
    write(out / "slakh-transfer-summary.json", note_results(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("prepare", "test", "separated", "harmony", "transfer"))
    parser.add_argument("--tag", default="master")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.root)
    elif args.stage == "test":
        test(args.root)
    elif args.stage == "separated":
        separated_diagnostic(args.root)
    elif args.stage == "harmony":
        harmony_replay(args.root, args.tag)
    else:
        product_transfer(args.root)


if __name__ == "__main__":
    main()
