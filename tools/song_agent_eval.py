"""Check integration parity on the 2026-12-03 frozen held-out datasets.

No separator is invoked: isolated benchmark recordings are explicitly supplied as stems.
This isolates orchestration loss from end-to-end source-separation error.
"""

import argparse
import importlib
import json
import shutil
import subprocess
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import song_agent as agent

Record = dict[str, Any]


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def benchmark_items(root: Path, vocal_root: Path | None = None) -> list[Record]:
    """Use fixed selections before inspecting any new predictions."""
    key = load(root / "tempo-key/key-only/test-predictions.json")
    result = [
        {
            "id": f"key-{row['item']['id']}",
            "type": "key",
            "path": row["item"]["audio"],
            "truth": row["item"]["key"],
            "original_prediction": row["predictions"]["learned"],
        }
        for row in key[:4]
    ]
    notes = load(root / "transcription-gt/guitarset-manifest.json")
    result += [
        {
            "id": row["id"],
            "type": "notes",
            "stem": "guitar",
            "path": row["source"],
            "truth": row["reference"],
            "source_sha256": row["source_sha256"],
            "label": row["label"],
            "label_sha256": row["label_sha256"],
        }
        for row in [row for row in notes if row["split"] == "test"][:3]
    ]
    synth = load(root / "transcription-gt/slakh-synth-manifest.json")
    result += [
        {
            "id": row["id"],
            "type": "notes",
            "stem": "synth",
            "path": row["source"],
            "truth": row["reference"],
            "source_sha256": row["source_sha256"],
            "label": row["label"],
            "label_sha256": row["label_sha256"],
        }
        for row in [
            row for row in synth if row["split"] == "test" and row["reference"]
        ][:2]
    ]
    guitar = load(root / "guitar-fx/agy_scores.json")
    fields = list(guitar["scores"]["agy"]["fields"])
    result += [
        {
            "id": f"guitar-{row['id']}",
            "type": "guitar_fx",
            "stem": "guitar",
            "path": str(root / f"guitar-fx/robustness/reference-{row['id']}.wav"),
            "truth": {key: row["truth"][key] for key in fields},
            "agy": row["agy"],
            "original_prediction": row["trained"],
        }
        for row in guitar["items"]
    ]
    vocal_root = vocal_root or root / "vocal-fx"
    vocal = load(vocal_root / "agy-scored.json")
    fields = list(vocal["items"][0]["agy"])
    result += [
        {
            "id": f"vocal-{row['id']}",
            "type": "vocal_fx",
            "stem": "vocals",
            "path": str(vocal_root / f"agy-sample/{row['id']}.wav"),
            "calibration": str(vocal_root / "calibration.json"),
            "truth": {key: bool(row["truth"][key]) for key in fields},
            "agy": row["agy"],
            "original_prediction": row["calibrated"],
            "label": row["label"],
        }
        for row in vocal["items"]
    ]
    return result


def configuration(item: Record, root: Path, assets: Path) -> Record:
    audio = agent.file_record(Path(item["path"]))
    if item.get("source_sha256") and audio["sha256"] != item["source_sha256"]:
        raise ValueError(f"Benchmark source changed: {item['id']}")
    return {
        "schema_version": 1,
        "title": item["id"],
        "artist_song": "heldout-benchmark",
        "version": "test",
        "kind": "studio",
        "audio": audio,
        "assets": str(assets),
        "studio_python": str(assets / ".venv/bin/python"),
        "tone_python": str(assets.parent / "tone/.venv/bin/python"),
        "start": None,
        "end": None,
        "bpm": None,
        "source_url": None,
        "recording_bundle": None,
        "stem_bundle": None,
        "separation_model": "provided-isolated-benchmark",
        "targets": [item.get("stem")],
        "checkpoint": agent.file_record(assets / "models/basic-pitch/nmp.onnx"),
        "guitar_calibration": agent.file_record(
            root / "guitar-fx/guitar_fx_model.json"
        ),
        "vocal_calibration": agent.file_record(
            Path(item.get("calibration", root / "vocal-fx/calibration.json"))
        ),
        "synth_factory_list": None,
    }


def isolated_bundle(folder: Path, recording: Record, stem: str) -> Path:
    """Describe supplied isolated audio on the exact prepared clock, without a model claim."""
    folder.mkdir()
    source = Path(recording["audio_path"])
    target = folder / f"{stem}.flac"
    shutil.copyfile(source, target)
    audio = recording["audio"]
    identity = {
        "recording_id": recording["recording_id"],
        "timeline_revision": recording["timeline_revision"],
        "source_audio_sha256": audio["sha256"],
    }
    layer_file = folder / "instrument-map.json"
    agent.save(
        layer_file,
        {
            **identity,
            "coordinate_system": "prepared-audio-seconds",
            "layers": [
                {
                    "layer_id": stem,
                    "presence": "supplied_isolated_benchmark",
                    "regions": [],
                }
            ],
        },
    )
    manifest = folder / "manifest.json"
    agent.save(
        manifest,
        {
            **identity,
            "schema_version": 1,
            **{key: audio[key] for key in ("sample_rate", "channels", "frames")},
            "model": {"id": "provided-isolated-benchmark", "runner": "none"},
            "stems": {
                stem: {
                    "path": target.name,
                    "sha256": agent.digest(target),
                    "model_output": "provided",
                    "listening_gain": 1.0,
                }
            },
            "layer_map": {"path": layer_file.name, "sha256": agent.digest(layer_file)},
        },
    )
    return manifest


def direct(command: Record, target: Path, substitutions: dict[str, str]) -> Path:
    argv = [substitutions.get(value, value) for value in command["argv"]]
    with target.open("x") as stdout:
        subprocess.run(argv, cwd=command["cwd"], stdout=stdout, check=True)
    return target


def note_metrics(reference: list[Record], estimate: list[Record]) -> Record:
    """mir_eval matching settings used by the transcription worker."""
    np = importlib.import_module("numpy")
    mir = importlib.import_module("mir_eval.transcription")
    converted = [
        {"start": n["start_seconds"], "end": n["end_seconds"], "pitch": n["pitch"]}
        for n in estimate
    ]

    def intervals(notes: list[Record]) -> Any:
        return np.array([[n["start"], n["end"]] for n in notes]).reshape(-1, 2)

    def frequencies(notes: list[Record]) -> Any:
        return np.array([440 * 2 ** ((n["pitch"] - 69) / 12) for n in notes])

    result = {}
    for name, ratio in (("onset", None), ("onset_offset", 0.2)):
        matches = (
            mir.match_notes(
                intervals(reference),
                frequencies(reference),
                intervals(converted),
                frequencies(converted),
                onset_tolerance=0.05,
                pitch_tolerance=50.0,
                offset_ratio=ratio,
                offset_min_tolerance=0.05,
                strict=False,
            )
            if reference and converted
            else []
        )
        n, m, k = len(reference), len(converted), len(matches)
        result[name] = {
            "precision": k / m if m else 0,
            "recall": k / n if n else 0,
            "f1": 2 * k / (n + m) if n + m else 0,
        }
    return result


def canonical_key(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    parts = value.strip().replace("♭", "b").replace("♯", "#").split()
    if len(parts) != 2 or parts[1].lower() not in ("major", "minor"):
        return None
    name = parts[0][0].upper() + parts[0][1:]
    flats = {
        "Db": "C#",
        "Eb": "D#",
        "Gb": "F#",
        "Ab": "G#",
        "Bb": "A#",
        "Cb": "B",
        "Fb": "E",
        "E#": "F",
        "B#": "C",
    }
    return f"{flats.get(name, name)} {parts[1].lower()}"


def evaluate_item(item: Record, root: Path, output: Path, assets: Path) -> Record:
    folder = output / item["id"]
    folder.mkdir()
    config = configuration(item, root, assets)
    pipeline = agent.Pipeline(folder, config, None)
    pipeline.stage(
        "recording", (), "recording_timeline", ["benchmark"], pipeline.recording
    )
    if pipeline.results["recording"]["status"] != "complete":
        return {
            "id": item["id"],
            "status": "recording failed",
            "evidence": pipeline.results["recording"],
        }
    kind = item["type"]
    if kind == "key":
        pipeline.stage("key", ("recording",), "song_key", ["benchmark"], pipeline.key)
    else:
        stem_manifest = isolated_bundle(
            folder / "supplied", pipeline.data("recording"), item["stem"]
        )
        config["stem_bundle"] = agent.file_record(stem_manifest)
        pipeline.stage(
            "separation",
            ("recording",),
            "inspect-stems",
            ["provided isolated audio"],
            pipeline.separation,
        )
        if kind == "notes":
            pipeline.stage(
                "notes",
                ("recording", "separation"),
                "audio_transcription",
                ["benchmark"],
                lambda work: pipeline.transcribe(work, "basic-pitch"),
            )
        else:
            effect = kind.split("_")[0]
            pipeline.stage(
                kind,
                ("separation",),
                kind,
                ["benchmark"],
                lambda work: pipeline.fx(work, effect),
            )
    record = pipeline.results[kind]
    agent.save(folder / "run.json", config)
    agent.draft(folder, config, agent.claims(pipeline.results), None, None)
    result = {
        "id": item["id"],
        "type": kind,
        "status": record["status"],
        "source": config["audio"],
        "truth": item["truth"],
        "evidence_id": record["id"],
    }
    if record["status"] != "complete":
        return {**result, "reason": record.get("reason")}
    data = record["data"]
    if kind == "notes":
        original = Path(data["manifest_path"]).parent
        direct_dir = folder / "direct-notes"
        direct(
            record["commands"][0],
            folder / "direct.stdout",
            {str(original): str(direct_dir)},
        )
        integrated = data["layers"][0]["notes"]["data"]
        standalone = agent.read(direct_dir / f"{item['stem']}.notes.json")["notes"]
        result["equal"] = integrated == standalone
        result["integrated"] = note_metrics(item["truth"], integrated)
        result["standalone"] = note_metrics(item["truth"], standalone)
        result["expected_note_count"] = len(item["truth"])
    elif kind == "key":
        standalone = agent.read(
            direct(record["commands"][0], folder / "direct.json", {})
        )
        prediction = data["key_candidate"]
        result.update(
            equal=standalone == data,
            integrated=prediction,
            standalone=standalone["key_candidate"],
            accuracy=float(canonical_key(prediction) == canonical_key(item["truth"])),
            original_prediction=item["original_prediction"],
        )
    else:
        # Same actual source, model and requested window; no use of label in the tool.
        prediction = data["windows"][0]["report"]
        if kind == "guitar_fx":
            standalone = agent.read(
                direct(record["commands"][0], folder / "direct.json", {})
            )
            head = "estimates"
        else:
            direct_report = folder / "direct.json"
            direct(
                record["commands"][0],
                folder / "direct.stdout",
                {data["windows"][0]["report_path"]: str(direct_report)},
            )
            standalone = agent.read(direct_report)
            head = "presence"
        integrated = {field: prediction[head].get(field) for field in item["truth"]}
        baseline = {field: standalone[head].get(field) for field in item["truth"]}
        result.update(
            equal=prediction == standalone,
            integrated=integrated,
            standalone=baseline,
            accuracy=mean(float(integrated[k] == v) for k, v in item["truth"].items()),
            original_prediction=item["original_prediction"],
        )
    return result


def summarize(rows: list[Record]) -> Record:
    report = {}
    for kind in ("key", "notes", "guitar_fx", "vocal_fx"):
        subset = [
            row for row in rows if row["type"] == kind and row["status"] == "complete"
        ]
        summary: Record = {
            "n": len(subset),
            "exact_parity": sum(r["equal"] for r in subset),
        }
        if subset:
            if kind == "notes":
                values = [row["integrated"]["onset"]["f1"] for row in subset]
            else:
                values = [row["accuracy"] for row in subset]
            summary.update(mean=mean(values), population_sd=pstdev(values))
            if kind == "vocal_fx":
                f1 = []
                for field in subset[0]["truth"]:
                    tp = sum(
                        r["truth"][field] and r["integrated"][field] is True
                        for r in subset
                    )
                    fp = sum(
                        not r["truth"][field] and r["integrated"][field] is True
                        for r in subset
                    )
                    fn = sum(
                        r["truth"][field] and r["integrated"][field] is not True
                        for r in subset
                    )
                    f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
                summary["presence_macro_f1"] = mean(f1)
        report[kind] = summary
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument(
        "--vocal-benchmark-root",
        type=Path,
        help="Explicit matching vocal render labels and calibration revision",
    )
    parser.add_argument(
        "--types", nargs="+", choices=("key", "notes", "guitar_fx", "vocal_fx")
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    items = benchmark_items(args.round_root, args.vocal_benchmark_root)
    if args.types:
        items = [row for row in items if row["type"] in args.types]
    agent.save(args.output / "frozen-selection.json", items)
    rows = []
    for item in items:
        print(item["id"], flush=True)
        row = evaluate_item(item, args.round_root, args.output, args.assets_root)
        rows.append(row)
        agent.save(args.output / item["id"] / "comparison.json", row)
    agent.save(args.output / "summary.json", summarize(rows))


if __name__ == "__main__":
    main()
