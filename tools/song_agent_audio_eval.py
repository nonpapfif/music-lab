"""Evaluate optional listening models on frozen, anonymized audio questions."""

import argparse
import importlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import song_agent as agent
from song_agent_eval import benchmark_items, canonical_key, load

Record = dict[str, Any]
KEY_PROMPT = (
    "What is the major or minor key of this audio? Respond with a JSON object "
    'like {"answer":"C# minor"} using only the key name and mode, or {"answer":null}.'
)
INSTRUMENT_PROMPT = (
    "Identify the isolated instrument/sound family by listening. Return JSON "
    '{"answer":"guitar"} or one of bass, piano, synth, or null. '
    "Do not infer from the filename."
)


def prepare(root: Path, output: Path) -> None:
    output.mkdir(parents=True)
    clips = output / "clips"
    clips.mkdir()
    items = [row for row in benchmark_items(root) if row["type"] != "notes"]
    transcription = root / "transcription-gt"
    candidates = [
        ("guitar", "guitarset-manifest.json", lambda row: row["part"] == "guitar"),
        ("bass", "slakh-manifest.json", lambda row: row["part"] == "bass"),
        ("piano", "slakh-keys-manifest.json", lambda row: row["program"] < 8),
        ("synth", "slakh-synth-manifest.json", lambda row: 80 <= row["program"] < 104),
    ]
    for truth, filename, accepts in candidates:
        row = next(
            row
            for row in load(transcription / filename)
            if row["split"] == "test" and accepts(row) and row["reference"]
        )
        items.append(
            {
                "id": row["id"],
                "type": "instrument",
                "path": row["source"],
                "truth": truth,
                "label": row["label"],
                "source_sha256": row["source_sha256"],
            }
        )
    # Fresh anonymous factory renders from the synth worker's fixed category batch.
    synth = root / "synth-tone/agy-listening-5.1.2"
    for filename, row in load(synth / "truth.json").items():
        items.append(
            {
                "id": f"synth-{filename}",
                "type": "sound_type",
                "path": str(synth / filename),
                "truth": row["label"],
                "attack_truth": row["attack"],
                "source_sha256": row["source_sha256"],
                "label": str(synth / "truth.json"),
            }
        )
    model = load(root / "guitar-fx/guitar_fx_model.json")
    prepared = []
    for index, item in enumerate(items):
        name = f"clip-{index:02d}"
        target = clips / f"{name}.wav"
        source = agent.file_record(Path(item["path"]))
        if item.get("source_sha256") and source["sha256"] != item["source_sha256"]:
            raise ValueError(f"Changed source: {item['id']}")
        # PCM conversion preserves stereo; no labels or truth appear in the anonymous paths.
        kind = item["type"]
        if kind == "sound_type":
            shutil.copyfile(source["path"], target)
        else:
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-n",
                    "-i",
                    source["path"],
                    "-vn",
                    "-map_metadata",
                    "-1",
                    "-c:a",
                    "pcm_s16le",
                    str(target),
                ],
                check=True,
            )
        if kind == "guitar_fx":
            choices = {
                field: model["heads"][field]["classes"] for field in item["truth"]
            }
            prompt = (
                "Listen to this guitar clip. Identify effect categories. Return only a JSON "
                "object with each specified field and one category or null per field. "
                f"Choices: {json.dumps(choices)}"
            )
        elif kind == "vocal_fx":
            prompt = (
                "Listen to this isolated vocal. Detect added effects. Return only a JSON object "
                "with a true, false or null value (uncertain) for each of these fields: "
                f"{', '.join(item['truth'])}."
            )
        elif kind == "sound_type":
            prompt = (
                "Listen to this rendered synth. Return only JSON, for example "
                '{"answer":"bass","attack":"fast"}. Choose a sound class from bass, brass, '
                "ep, lead, organ, pad, pluck, strings, or null. Classify the attack as "
                "fast, gradual, or null."
            )
        else:
            prompt = KEY_PROMPT if kind == "key" else INSTRUMENT_PROMPT
        prepared.append(
            {
                **item,
                "source": source,
                "clip_id": name,
                "clip": agent.file_record(target),
                "prompt": prompt,
            }
        )
    agent.save(output / "manifest.json", prepared)
    for kind in ("key", "instrument"):
        rows = [row for row in prepared if row["type"] == kind]
        prompt = (
            "Use only your read_file tool to listen to each absolute WAV path below. "
            "No other tools. Do not look up its source or infer from path names. "
            f"{rows[0]['prompt']} Return a JSON array with one object per clip, "
            "containing id (the clip ID) and answer (the key or instrument, or null).\n"
            + "\n".join(f"{row['clip_id']}: {row['clip']['path']}" for row in rows)
        )
        agent.publish(output / f"agy-{kind}-prompt.txt", prompt)


def parse(text: str) -> Any:
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        body = text[3:-3]
        text = (
            body.split("\n", 1)[1] if "\n" in body else re.sub(r"^[\w+./-]*", "", body)
        ).strip()
    try:
        return json.loads(text)
    except ValueError:
        return None


def score_rows(rows: list[Record], predictions: dict[str, Any]) -> Record:
    summary: Record = {}
    for kind in ("key", "instrument", "sound_type", "guitar_fx", "vocal_fx"):
        actual = [
            row for row in rows if row["type"] == kind and row["clip_id"] in predictions
        ]
        items = []
        for row in actual:
            prediction = predictions[row["clip_id"]]
            if kind == "key":
                answer = (
                    prediction.get("answer") if isinstance(prediction, dict) else None
                )
                correct = float(canonical_key(answer) == canonical_key(row["truth"]))
            elif kind in ("instrument", "sound_type"):
                answer = (
                    prediction.get("answer") if isinstance(prediction, dict) else None
                )
                if isinstance(answer, str):
                    answer = answer.strip().lower()
                correct = float(answer == row["truth"])
            else:
                answer = {
                    key: prediction.get(key) if isinstance(prediction, dict) else None
                    for key in row["truth"]
                }
                if kind == "guitar_fx":
                    answer = {
                        key: value.strip().lower() if isinstance(value, str) else value
                        for key, value in answer.items()
                    }
                correct = mean(
                    float(type(answer[k]) is type(v) and answer[k] == v)
                    for k, v in row["truth"].items()
                )
            items.append(
                {
                    "id": row["clip_id"],
                    "truth": row["truth"],
                    "prediction": answer,
                    "accuracy": correct,
                }
            )
            if kind == "sound_type":
                attack = (
                    prediction.get("attack") if isinstance(prediction, dict) else None
                )
                if isinstance(attack, str):
                    attack = attack.strip().lower()
                items[-1].update(
                    attack_truth=row["attack_truth"],
                    attack_prediction=attack,
                    attack_correct=attack == row["attack_truth"],
                )
        if not items:
            continue
        values = [row["accuracy"] for row in items]
        result: Record = {
            "n": len(items),
            "mean": mean(values),
            "sd": pstdev(values),
            "items": items,
        }
        if kind == "vocal_fx":
            f1 = []
            for field in items[0]["truth"]:
                tp = sum(
                    row["truth"][field] and row["prediction"][field] is True
                    for row in items
                )
                fp = sum(
                    not row["truth"][field] and row["prediction"][field] is True
                    for row in items
                )
                fn = sum(
                    row["truth"][field] and row["prediction"][field] is not True
                    for row in items
                )
                f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0)
            result["macro_f1"] = mean(f1)
        if kind == "sound_type":
            result["attack_accuracy"] = mean(
                float(row["attack_correct"]) for row in items
            )
        summary[kind] = result
    return summary


def moss(
    output: Path,
    model_path: Path,
    lock: Path,
    owner: str,
    device: str = "mps",
    max_seconds: float = 3000,
    attempt: str | None = None,
) -> None:
    if owner not in (lock / "owner").read_text():
        raise RuntimeError("Acquire the shared model lock before loading MOSS")
    np = importlib.import_module("numpy")
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    dynamic = importlib.import_module("transformers.dynamic_module_utils")
    rows = load(output / "manifest.json")
    evidence = (
        output / f"moss-{device}" / attempt if attempt else output / f"moss-{device}"
    )
    evidence.mkdir(parents=True)
    batch_started = time.monotonic()
    agent.save(
        evidence / "model.json",
        {
            "model": str(model_path),
            "assets": [
                agent.file_record(path)
                for path in sorted(model_path.iterdir())
                if path.is_file()
            ],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": device,
            "dtype": "bfloat16",
            "mono_sample_rate": 16000,
            "max_new_tokens": 128,
            "do_sample": False,
            "audio_config_adapter": "WhisperConfig from shipped audio_config mapping",
        },
    )
    print("Loading MOSS", flush=True)
    processor_class = dynamic.get_class_from_dynamic_module(
        "processing_moss_music.MossMusicProcessor",
        str(model_path),
        local_files_only=True,
    )
    model_class = dynamic.get_class_from_dynamic_module(
        "modeling_moss_music.MossMusicModel", str(model_path), local_files_only=True
    )
    processor = processor_class.from_pretrained(str(model_path), local_files_only=True)
    config = model_class.config_class.from_pretrained(
        str(model_path), local_files_only=True
    )
    # The installed HuggingFace configuration stores this field as a dict,
    # while its shipped Torch model and Whisper layers require config attributes.
    # Adapt the in-memory object only, leaving every installed file unchanged.
    if isinstance(config.audio_config, dict):
        config.audio_config = transformers.WhisperConfig(**config.audio_config)
    config.audio_config._attn_implementation = "eager"
    model = model_class.from_pretrained(
        str(model_path),
        config=config,
        dtype=torch.bfloat16,
        local_files_only=True,
        device_map={"": device},
        attn_implementation="eager",
    ).eval()
    predictions = {}
    for row in rows:
        if owner not in (lock / "owner").read_text():
            raise RuntimeError("Shared model window no longer owned")
        if time.monotonic() - batch_started >= max_seconds:
            print("No next clip: batch time limit reached", flush=True)
            break
        started = time.monotonic()
        with torch.inference_mode():
            pcm = subprocess.check_output(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    row["clip"]["path"],
                    "-f",
                    "f32le",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "pipe:1",
                ]
            )
            audio = np.frombuffer(pcm, dtype="<f4").copy()
            inputs = processor(text=row["prompt"], audio=[audio], return_tensors="pt")
            inputs["audio_input_mask"] = inputs["input_ids"].eq(
                processor.audio_token_id
            )
            inputs = inputs.to(device)
            generated = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                eos_token_id=151645,
                pad_token_id=151643,
            )
            text = processor.decode(
                generated[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
        answer = parse(text)
        predictions[row["clip_id"]] = answer
        agent.save(
            evidence / f"{row['clip_id']}.json",
            {
                "input": row["clip"],
                "prompt": row["prompt"],
                "raw": text,
                "parsed": answer,
                "elapsed_seconds": time.monotonic() - started,
            },
        )
        print(row["clip_id"], repr(text), flush=True)
        # Preserve running results even if a later clip exposes a runtime failure.
        agent.save(
            evidence / f"scores-through-{row['clip_id']}.json",
            score_rows(rows, predictions),
        )
    agent.save(evidence / "scores.json", score_rows(rows, predictions))
    agent.save(
        evidence / "coverage.json",
        {
            "selected": len(rows),
            "attempted": len(predictions),
            "elapsed_seconds": time.monotonic() - batch_started,
        },
    )


def agy_score(output: Path, log: Path, kind: str) -> None:
    rows = [row for row in load(output / "manifest.json") if row["type"] == kind]
    events = [
        json.loads(line)
        for line in log.read_text().splitlines()
        if line.startswith("{")
    ]
    tools = [
        row["step_update"]
        for row in events
        if row.get("step_update", {}).get("tool_name")
    ]
    if {tool["tool_name"] for tool in tools} != {"read_file"}:
        raise ValueError(
            "agy used a tool other than read_file, or made no read_file call"
        )
    paths = {
        Path(tool["tool_info"]["parameters"]["Path"]).resolve()
        for tool in tools
        if tool["state"] == "DONE"
    }
    if paths != {Path(row["clip"]["path"]).resolve() for row in rows}:
        raise ValueError("agy read paths differ from the blinded sample")
    result = next(row["result"] for row in events if row["event"] == "result")
    if result["status"] != "SUCCESS":
        raise ValueError(f"agy did not finish: {result['status']}")
    data = parse(result["response"])
    if (
        not isinstance(data, list)
        or len(data) != len(rows)
        or ({item["id"] for item in data} != {row["clip_id"] for row in rows})
    ):
        raise ValueError("agy did not return every unique sample")
    predictions = {item["id"]: item for item in data}
    agent.save(output / f"agy-{kind}-scores.json", score_rows(rows, predictions))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    setup = sub.add_parser("prepare")
    setup.add_argument("round_root", type=Path)
    setup.add_argument("output", type=Path)
    model = sub.add_parser("moss")
    model.add_argument("output", type=Path)
    model.add_argument("model_path", type=Path)
    model.add_argument("lock", type=Path)
    model.add_argument("owner")
    model.add_argument("--device", choices=("mps", "cpu"), default="mps")
    model.add_argument("--max-seconds", type=float, default=3000)
    model.add_argument("--attempt", type=agent.validate_slug)
    agy = sub.add_parser("agy-score")
    agy.add_argument("output", type=Path)
    agy.add_argument("log", type=Path)
    agy.add_argument("kind", choices=("key", "instrument"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.round_root, args.output)
    elif args.action == "moss":
        moss(
            args.output,
            args.model_path,
            args.lock,
            args.owner,
            args.device,
            args.max_seconds,
            args.attempt,
        )
    else:
        agy_score(args.output, args.log, args.kind)


if __name__ == "__main__":
    main()
