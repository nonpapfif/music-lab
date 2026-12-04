"""Evaluate experimental harmony candidates through real Mantra preset readback."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mantra_presets import build_mantra
from neural_preset import load
from research.render_vocal_fx import hash_file
from vocal_fx import analyze, read_audio

DEFAULT = Path("/Library/Audio/Presets/Neural DSP/Mantra/Default.xml")
CALIBRATION_SHA = "11f8dc3db08d547f10294314140b879834a5d14d58b25749f67affe01053b44b"


def harmony_voice_fields(candidate: dict[str, Any]) -> dict[str, str]:
    """Map effective shifts to stored interval and centered octave coordinates."""
    diatonic = candidate["mode"] == "diatonic"
    scale = 2 if candidate["key"]["mode"] == "minor" else 1
    values = {
        "parameters.scale": str(scale if diatonic else 0),
        "midiMode": "false",
        "harmonizerWidth": "1",
        "harmonizerLevel": ".65",
        "diLevel": "0",
    }
    voices = candidate["voices"]
    if len(voices) > 4:
        raise ValueError("Mantra supports up to four voice pairs")
    values["harmonizerParameters.sectionActive"] = str(bool(voices)).lower()
    if diatonic:
        values["parameters.key"] = str((candidate["key"]["root"] + 3) % 12)
    for i in range(1, 5):
        prefix = f"voicePair{i}."
        values[prefix + "voice1Active"] = str(i <= len(voices)).lower()
        values[prefix + "voice2Active"] = "false"
        values[prefix + "voicePairLinked"] = "false"
        if i > len(voices):
            continue
        shift = int(voices[i - 1]["shift"])
        period = 7 if diatonic else 12
        octave = (abs(shift) - 1) // period * (1 if shift > 0 else -1) if shift else 0
        residual = shift - octave * period
        if not -1 <= octave <= 1:
            raise ValueError("Effective shift outside supported octave range")
        values.update(
            {
                prefix + "voice1Octave": str(octave + 1),
                prefix + "voice1Interval": str(residual if diatonic else 0),
                prefix + "voice1ChromaticInterval": str(0 if diatonic else residual),
                prefix + "voice1Level": "-9",
                prefix + "voice1Pan": "-0.5",
            }
        )
    return values


def readback(path: Path) -> dict[str, Any]:
    p = load(path, "mantra")

    def get(name: str) -> str:
        return p.field(name)[1]

    scale = int(get("parameters.scale"))
    key = (int(get("parameters.key")) - 3) % 12
    shifts = set()
    if get("harmonizerParameters.sectionActive") == "true":
        for i in range(1, 5):
            for j in (1, 2):
                prefix = f"voicePair{i}.voice{j}"
                if get(prefix + "Active") != "true":
                    continue
                octave = int(get(prefix + "Octave")) - 1
                interval = int(get(prefix + ("Interval" if scale else "ChromaticInterval")))
                shift = interval + octave * (7 if scale else 12)
                if shift:
                    shifts.add(shift)
    return {"scale": scale, "key": key, "shifts": sorted(shifts)}


def metric(actual: dict[str, Any], record: dict[str, Any]) -> dict[str, float]:
    expected = {(record["scale"], s) for s in record["shifts"]}
    pred = {(actual["scale"], s) for s in actual["shifts"]}
    correct = len(pred & expected)
    return {
        "preset_exact": float(expected == pred),
        "preset_f1": 2 * correct / max(1, len(expected) + len(pred)),
        "preset_precision": correct / max(1, len(pred)),
        "preset_recall": correct / max(1, len(expected)),
        "mode": float(actual["scale"] == record["scale"]),
        "key": float(actual["key"] == record["key"]["root"]) if record["scale"] else 1.0,
    }


def evaluate(
    truth: Path,
    predictions: Path,
    calibration: Path,
    output: Path,
    split: str,
    frozen: Path,
    fit: float,
) -> None:
    if hash_file(calibration) != CALIBRATION_SHA:
        raise ValueError("Calibration does not match schema-3 baseline")
    rows = {}
    truth_paths: dict[str, str] = {}
    declared = "tune" if split == "replay-tune" else split
    for path in json.loads(truth.read_text()):
        record = json.loads(Path(path).read_text())
        if record["split"] != declared:
            raise ValueError("Wrong split")
        if record["id"] in rows:
            raise ValueError("Duplicate truth ID")
        rows[record["id"]] = record
        truth_paths[record["id"]] = str(Path(path))
    if split != "tune":
        if not frozen.is_file():
            raise ValueError("Test requires frozen.json")
        fixed = json.loads(frozen.read_text())
        allowed = {r["id"]: r for r in fixed["items"] if r["split"] == declared}
        if set(rows) - set(allowed):
            raise ValueError("Unfrozen test IDs")
        if fit != fixed["mantra_fit"]:
            raise ValueError("Preset fit threshold changed after freeze")
        for name in rows:
            if truth_paths[name] not in allowed[name]["files"]:
                raise ValueError(f"Truth record not in freeze: {name}")
            for path, digest in allowed[name]["files"].items():
                if hash_file(Path(path)) != digest:
                    raise ValueError(f"Frozen file changed: {path}")
    elif frozen.exists():
        raise ValueError("Tuning closed after freeze")
    model = json.loads(calibration.read_text())
    output.mkdir(parents=True, exist_ok=False)
    predictions_by_id: dict[str, list[dict[str, Any]]] = {}
    for line in predictions.read_text().splitlines():
        pred = json.loads(line)
        if pred["id"] not in rows:
            raise ValueError("Prediction outside selected split")
        if split != "tune" and (
            pred.get("split") != declared or pred.get("frozen_sha256") != hash_file(frozen)
        ):
            raise ValueError("Prediction is not associated with this freeze")
        predictions_by_id.setdefault(pred["id"], []).append(pred)
    if split != "tune":
        if set(predictions_by_id) != set(rows):
            raise ValueError("Frozen preset truth/prediction item sets differ")
        for items in predictions_by_id.values():
            if {r["method"] for r in items} != set(fixed["selected"]) or len(items) != len(
                fixed["selected"]
            ):
                raise ValueError("Frozen preset prediction method set differs")
    with (output / "metrics.jsonl").open("x") as f:
        for name, items in predictions_by_id.items():
            record = rows[name]
            condition = items[0]["condition"]
            mix = record["paths"]["mix" if condition != "separated" else "sep_mix"]
            audio = read_audio(Path(mix), 0.0, record["length"])
            report = analyze(
                audio, model, key=record["key"]["root"], key_mode=record["key"]["mode"]
            )
            path = output / (name + "-B0.xml")
            build_mantra(DEFAULT, path, report["mantra_fields"])
            (output / (name + "-B0.json")).write_text(json.dumps(report, indent=2))
            actual = readback(path)
            info = {
                "id": name,
                "group": record["group"],
                "condition": condition,
                "voice_count": len(record["voices"]),
                "scale": record["scale"],
                "unison_double": record["unison_double"],
                "shifts": record["shifts"],
            }
            print(
                json.dumps(
                    {**info, "method": "B0", "actual": actual, "metrics": metric(actual, record)}
                ),
                file=f,
                flush=True,
            )
            for row in items:
                if row["method"] == "B0":
                    continue
                candidates = row["candidate"]
                for threshold, candidate in candidates.items():
                    if split != "tune" and float(threshold) != fit:
                        continue
                    method = f"{row['method']}-{threshold}"
                    path = output / (name + "-" + method + ".xml")
                    build_mantra(DEFAULT, path, harmony_voice_fields(candidate))
                    actual = readback(path)
                    print(
                        json.dumps(
                            {
                                **info,
                                "method": method,
                                "actual": actual,
                                "metrics": metric(actual, record),
                            }
                        ),
                        file=f,
                        flush=True,
                    )
            print(name, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("truth", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("split", choices=("tune", "replay-tune", "test", "holdout2"))
    p.add_argument("frozen", type=Path)
    p.add_argument("--fit", type=float, default=0.45)
    a = p.parse_args()
    evaluate(a.truth, a.predictions, a.calibration, a.output, a.split, a.frozen, a.fit)


if __name__ == "__main__":
    main()
