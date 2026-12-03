"""Public, fault-filtered held-out benchmark for Studio key candidates."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize

from acoustic.features import Audio, _key
from acoustic.key_estimation import (
    KEYS,
    NAMES,
    PROFILES,
    KeyEvidence,
    collect_evidence,
    estimate_key,
    key_frames,
    key_scores,
    likely_key,
    rotated_features,
)
from acoustic.media import decode
from acoustic.note_model import BasicPitch
from acoustic.rhythm import _grid, source_timeline
from acoustic.transcription import GridTranscriber

Record = dict[str, Any]
ERRORS = {1.0: "exact", 0.5: "fifth", 0.3: "relative", 0.2: "parallel", 0.0: "other"}
PLAYER_SPLITS = {"train": {"00", "01", "02"}, "tune": {"03"}, "test": {"04", "05"}}


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key_index(label: str) -> int:
    mir = importlib.import_module("mir_eval")
    pitch, mode = mir.key.split_key_string(label)
    return int(pitch + (12 if mode == "minor" else 0))


def score(reference: str, estimate: str | None) -> Record:
    mir = importlib.import_module("mir_eval")
    if estimate is None:
        return {"weighted": 0.0, "error": "unclassified"}
    value = float(mir.key.weighted_score(reference, estimate))
    return {"weighted": value, "error": ERRORS[value]}


def gt_items(root: Path, stage: str) -> list[Record]:
    split = {"train": "train", "tune": "valid", "test": "test"}[stage]
    split_path = next(
        root.glob(f"seungheondoh-gtzan-bind-*/dataset/split/sturm2013faults/{split}_filtered.txt")
    )
    keys = next(root.glob("audiocontentanalysis-dataset-gtzan-key-*/gtzan_key/genres"))
    result = []
    for line in split_path.read_text().splitlines():
        relative = Path(line.strip())
        path = root / "gtzan/Data/genres_original" / relative
        label_path = keys / relative.with_suffix(".lerch.txt")
        key = int(label_path.read_text().strip())
        if not 0 <= key < 24:
            continue
        name = NAMES[(key + 9) % 12] + (" major" if key < 12 else " minor")
        if not path.is_file():
            raise FileNotFoundError(path)
        result.append({"id": path.stem, "dataset": "gtzan", "audio": str(path), "key": name})
    return result


def guitar_items(root: Path, stage: str) -> list[Record]:
    result = []
    for path in sorted((root / "guitarset/annotation").glob("*.jams")):
        if path.name[:2] not in PLAYER_SPLITS[stage]:
            continue
        j = json.loads(path.read_text())
        key = next(a for a in j["annotations"] if a["namespace"] == "key_mode")
        result.append(
            {
                "id": path.stem,
                "dataset": "guitarset",
                "audio": str(root / "guitarset/audio" / (path.stem + "_mic.wav")),
                "key": key["data"][0]["value"].replace(":", " "),
            }
        )
    return result


def giantsteps_items(root: Path) -> list[Record]:
    records = json.loads((root / "giantsteps/sample.json").read_text())
    for item in records:
        audio = Path(item["audio"])
        with audio.open("rb") as handle:
            actual = hashlib.file_digest(handle, "md5").hexdigest()
        if actual != item["expected_md5"]:
            raise ValueError(f"Original audio checksum mismatch: {audio}")
    return records


def baseline_notes(x: Audio, instrument: str, model: BasicPitch | None) -> Audio:
    """Run the current analyzer's automatic clock and note estimator without export side effects."""
    tempo, beats, _, _, downbeat = _grid(x, None, 4, None)
    timeline = source_timeline(x, beats, tempo, 4, downbeat)
    transcriber = GridTranscriber(model)
    result = transcriber.transcribe(
        instrument,
        "user_supplied" if instrument == "guitar" else "unseparated_mix",
        x,
        timeline,
        4,
    )
    return np.asarray(result["hist"], dtype=np.float64)


def evidence_record(e: KeyEvidence) -> Record:
    return {
        "chroma": e.chroma.tolist(),
        "bass": e.bass.tolist(),
        "chords": e.chords.tolist(),
        "notes": e.notes.tolist(),
        "strength": e.strength,
        "duration": e.duration,
    }


def evidence_from_record(row: Record) -> KeyEvidence:
    return KeyEvidence(
        np.asarray(row["chroma"], dtype=np.float64),
        np.asarray(row["bass"], dtype=np.float64),
        np.asarray(row["chords"], dtype=np.float64),
        np.asarray(row["notes"], dtype=np.float64),
        row["strength"],
        row["duration"],
    )


def extract(items: list[Record], dest: Path, shard: int, shards: int, training: bool) -> None:
    model = None
    for i, item in enumerate(items):
        if i % shards != shard:
            continue
        path = dest / item["dataset"] / (item["id"] + ".json")
        if path.is_file():
            continue
        print(f"{i + 1}/{len(items)} {item['dataset']} {item['id']}", flush=True)
        audio = Path(item["audio"])
        x = decode(audio)
        # Training the spectral ranking model needs no transcription or tempo estimation.
        notes = None
        if not training:
            instrument = "guitar" if item["dataset"] == "guitarset" else "mix"
            if instrument == "guitar" and model is None:
                model = BasicPitch()
            notes = baseline_notes(x, instrument, model if instrument == "guitar" else None)
        frames = key_frames(x)
        e = collect_evidence(frames, notes)
        local = [
            evidence_record(
                collect_evidence(
                    frames, start=float(start), end=float(min(start + 12, frames.duration))
                )
            )
            for start in np.arange(0, frames.duration - 2, 12)
        ]
        write(
            path,
            {
                "item": item,
                "audio_sha256": digest(audio),
                "evidence": evidence_record(e),
                "local": local,
                "baseline": _key(notes) if notes is not None else None,
            },
        )


def fit_ranker(rows: list[Record], penalty: float) -> Audio:
    X = np.stack([rotated_features(evidence_from_record(r["evidence"])) for r in rows])
    y = np.array([key_index(r["item"]["key"]) for r in rows])
    i = np.arange(len(y))
    groups = [r["item"]["dataset"] for r in rows]
    factor = np.array([1.0 / groups.count(group) for group in groups])
    factor /= factor.sum()

    def objective(w: Audio) -> tuple[float, Audio]:
        logits = X @ w
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        loss = -(factor * np.log(np.maximum(probs[i, y], 1e-30))).sum()
        probs[i, y] -= 1
        grad = (X * (probs * factor[:, None])[:, :, None]).sum(axis=(0, 1))
        return float(loss + penalty * (w @ w) / 2), grad + penalty * w

    fitted = optimize.minimize(
        objective,
        np.zeros(X.shape[-1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 300},
    )
    if not fitted.success:
        raise RuntimeError(f"Ranker did not converge: {fitted.message}")
    return np.asarray(fitted.x, dtype=np.float64)


def predict(row: Record, config: Record) -> tuple[str | None, list[Record]]:
    e = evidence_from_record(row["evidence"])
    if config["kind"] == "learned":
        scores = rotated_features(e) @ np.array(config["weights"])
    else:
        scores = key_scores(
            e, config["profile"], config["bass"], config["chord"], config.get("notes", 0.0)
        )
    if config.get("local", False) and row["local"]:
        local_scores = []
        for local in row["local"]:
            f = evidence_from_record(local)
            if f.strength < 0.10:
                continue
            p = key_scores(f, config["profile"], config["bass"], config["chord"])
            local_scores.append(p / max(float(np.std(p)), 1e-12))
        if local_scores:
            scores += 0.35 * np.mean(local_scores, axis=0)
    order = np.argsort(scores)[::-1][:3]
    ranks = [{"key": KEYS[i], "score": float(scores[i])} for i in order]
    return likely_key(scores, e, config["margin"]), ranks


def read_rows(folder: Path) -> list[Record]:
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*/*.json"))]


def measure(rows: list[Record], predictions: list[str | None]) -> Record:
    groups = sorted({r["item"]["dataset"] for r in rows})
    result: Record = {}
    for group in groups:
        metrics = [
            score(r["item"]["key"], p)
            for r, p in zip(rows, predictions)
            if r["item"]["dataset"] == group
        ]
        weighted = [m["weighted"] for m in metrics]
        result[group] = {
            "n": len(metrics),
            "weighted": float(np.mean(weighted)),
            "std": float(np.std(weighted)),
            **{
                name: sum(m["error"] == name for m in metrics) / len(metrics)
                for name in (*ERRORS.values(), "unclassified")
            },
        }
    result["macro_weighted"] = float(np.mean([r["weighted"] for r in result.values()]))
    return result


def validate_split(root: Path, data: Path, stage: str) -> None:
    items = gt_items(data, stage) + guitar_items(data, stage)
    if stage == "test":
        items += giantsteps_items(data)
    expected = {(r["dataset"], r["id"]) for r in items}
    found = {(r["item"]["dataset"], r["item"]["id"]) for r in read_rows(root / stage)}
    if found != expected:
        raise ValueError(f"{stage} evidence incomplete: expected {len(expected)}, got {len(found)}")


def tune(root: Path) -> None:
    train = read_rows(root / "train")
    validation = read_rows(root / "tune")
    if not train or not validation:
        raise ValueError("Extract training and validation evidence first")
    candidates = [
        {
            "kind": "profile",
            "profile": profile,
            "bass": bass,
            "chord": chord,
            "notes": notes,
            "local": local,
            "margin": margin,
        }
        for profile in PROFILES
        for bass, chord, notes, local in (
            (0.0, 0.0, 0.0, False),
            (0.2, 0.0, 0.0, False),
            (0.4, 0.2, 0.0, False),
            (0.4, 0.4, 0.0, False),
            (0.2, 0.2, 0.2, False),
            (0.4, 0.2, 0.0, True),
        )
        for margin in (0.0, 0.03, 0.08)
    ]
    for penalty in (0.001, 0.01, 0.1):
        weights = fit_ranker(train, penalty).tolist()
        candidates += [
            {"kind": "learned", "weights": weights, "penalty": penalty, "margin": margin}
            for margin in (0.0, 0.05, 0.15)
        ]
    ranking = []
    for config in candidates:
        predictions = [predict(r, config)[0] for r in validation]
        ranking.append({"config": config, "score": measure(validation, predictions)})
    ranking.sort(key=lambda r: r["score"]["macro_weighted"], reverse=True)
    baseline = measure(validation, [r["baseline"] for r in validation])
    write(root / "tuning.json", {"baseline": baseline, "candidates": ranking})
    # Freeze one winner per substantial family and a single primary decision before test extraction.
    families = {
        "profile": lambda c: (
            c["kind"] == "profile" and not any([c["bass"], c["chord"], c["notes"], c["local"]])
        ),
        "chroma_bass": lambda c: c["kind"] == "profile" and c["bass"] and not c["chord"],
        "chord": lambda c: (
            c["kind"] == "profile" and c["chord"] and not c["notes"] and not c["local"]
        ),
        "notes": lambda c: c["kind"] == "profile" and c["notes"],
        "local": lambda c: c["kind"] == "profile" and c["local"],
        "learned": lambda c: c["kind"] == "learned",
    }
    locked = {"primary": ranking[0]["config"]}
    for name, predicate in families.items():
        locked[name] = next(r["config"] for r in ranking if predicate(r["config"]))
    write(root / "locked.json", locked)


def test(root: Path) -> None:
    rows = read_rows(root / "test")
    locked = json.loads((root / "locked.json").read_text())
    methods = {"baseline": [r["baseline"] for r in rows]}
    for name, config in locked.items():
        methods[name] = [predict(r, config)[0] for r in rows]
    write(root / "test-summary.json", {m: measure(rows, y) for m, y in methods.items()})
    write(
        root / "test-predictions.json",
        [
            {
                "item": r["item"],
                "predictions": {m: y[i] for m, y in methods.items()},
                "scores": {m: score(r["item"]["key"], y[i]) for m, y in methods.items()},
            }
            for i, r in enumerate(rows)
        ],
    )


def test_product(root: Path) -> None:
    """Re-score shipped key estimation on fresh audio without changing the historical lock."""
    rows = read_rows(root / "test")
    locked = json.loads((root / "locked.json").read_text())["primary"]
    results = []
    for row in rows:
        item = row["item"]
        audio = Path(item["audio"])
        if digest(audio) != row["audio_sha256"]:
            raise ValueError(f"Source changed since frozen evaluation: {audio}")
        old = predict(row, locked)[0]
        current = estimate_key(decode(audio))
        results.append(
            {
                "item": item,
                "predictions": {"baseline": row["baseline"], "primary": old, "product": current},
                "scores": {
                    name: score(item["key"], key)
                    for name, key in (
                        ("baseline", row["baseline"]),
                        ("primary", old),
                        ("product", current),
                    )
                },
            }
        )
    methods = ("baseline", "primary", "product")
    write(
        root / "product-guard-summary.json",
        {name: measure(rows, [r["predictions"][name] for r in results]) for name in methods},
    )
    write(root / "product-guard-predictions.json", results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "stage", choices=("train", "tune", "test", "select", "score", "score-product")
    )
    parser.add_argument(
        "--dataset", choices=("gtzan", "guitarset", "giantsteps", "all"), default="all"
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    output = args.root / "key-only"
    if args.stage == "select":
        for stage in ("train", "tune"):
            validate_split(output, args.root / "datasets", stage)
        tune(output)
    elif args.stage == "score":
        validate_split(output, args.root / "datasets", "test")
        test(output)
    elif args.stage == "score-product":
        validate_split(output, args.root / "datasets", "test")
        test_product(output)
    else:
        if args.stage == "test" and not (output / "locked.json").is_file():
            raise ValueError("Freeze model selection before extracting test data")
        data = args.root / "datasets"
        items = []
        if args.dataset in ("all", "gtzan"):
            items += gt_items(data, args.stage)
        if args.dataset in ("all", "guitarset"):
            items += guitar_items(data, args.stage)
        if args.dataset in ("all", "giantsteps") and args.stage == "test":
            items += giantsteps_items(data)
        extract(items, output / args.stage, args.shard, args.shards, args.stage == "train")


if __name__ == "__main__":
    main()
