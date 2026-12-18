"""Re-run the new opt-in song evidence routes against their normal standalone CLIs."""

import argparse
import os
import subprocess
from functools import partial
from pathlib import Path
from typing import Any

import song_agent as agent
from accuracy.core import moved, remapped
from song_agent_arrangement_eval import normalized_source
from song_agent_eval import configuration, direct, isolated_bundle, note_metrics

Record = dict[str, Any]


def prepare(
    root: Path, assets: Path, folder: Path, audio: Path, stem: str | None
) -> agent.Pipeline:
    folder.mkdir()
    config = configuration({"id": folder.name, "path": str(audio)}, root, assets)
    runner = agent.Pipeline(folder, config, None)
    runner.stage("recording", (), "recording_timeline", [], runner.recording)
    if stem:
        config["stem_bundle"] = agent.file_record(
            isolated_bundle(folder / "supplied", runner.data("recording"), stem)
        )
        runner.stage(
            "separation", ("recording",), "inspect-stems", [], runner.separation
        )
    return runner


def completed(runner: agent.Pipeline, name: str) -> Record:
    value = runner.results[name]
    if value["status"] != "complete":
        raise ValueError(f"{name}: {value.get('reason')}")
    return value


def finish(runner: agent.Pipeline) -> None:
    agent.save(runner.output / "run.json", runner.config)
    agent.draft(runner.output, runner.config, agent.claims(runner.results), None, None)


def sections(root: Path, assets: Path, output: Path) -> Record:
    rows = agent.json.loads((root / "structure/frozen-strict.json").read_text())
    item = remapped(next(row for row in rows if row["split"] == "test"))
    runner = prepare(root, assets, output / "sections", Path(item["audio"]), None)
    runner.stage("sections", ("recording",), "section candidates", [], runner.sections)
    record = completed(runner, "recording")
    data = completed(runner, "sections")["data"]
    folder = runner.output / "direct-timeline"
    direct(
        record["commands"][0],
        runner.output / "direct.stdout",
        {
            str(Path(record["data"]["manifest_path"]).parent): str(folder),
        },
    )
    standalone = agent.read(folder / "manifest.json")["timeline"]
    equal = standalone["sections"] == data["sections"] and standalone.get(
        "key_sections"
    ) == data.get("key_sections")

    def score(values: list[Record], name: str) -> Record:
        path = runner.output / f"{name}-score-input.json"
        agent.save(path, {"row": item, "sections": values})
        command = [
            runner.config["studio_python"],
            "-c",
            (
                "import json,sys; from research.structure_accuracy import score; "
                "x=json.load(open(sys.argv[1])); print(json.dumps(score(x['row'], x['sections'])))"
            ),
            str(path),
        ]
        with (runner.output / f"{name}-score.json").open("x") as log:
            subprocess.run(
                command,
                cwd=agent.STUDIO,
                stdout=log,
                check=True,
                env={
                    **os.environ,
                    "PYTHONPATH": str(
                        root
                        / "transcription-gt/metric-env/lib/python3.12/site-packages"
                    ),
                },
            )
        return agent.read(runner.output / f"{name}-score.json")

    measured = score(data["sections"], "integrated")
    direct_score = score(standalone["sections"], "direct")
    finish(runner)
    return {
        "step": "sections",
        "id": item["id"],
        "equal": equal and measured == direct_score,
        "integrated": measured,
        "standalone": direct_score,
        "source": agent.file_record(Path(item["audio"])),
        "labels": [agent.file_record(Path(item[key])) for key in ("upper", "function")],
    }


def raw_notes(runner: agent.Pipeline, truth: list[Record] | None = None) -> Record:
    runner.stage(
        "notes",
        ("recording", "separation"),
        "Basic Pitch",
        [],
        lambda work: runner.transcribe(work, "basic-pitch"),
    )
    record = completed(runner, "notes")
    target = runner.output / "direct-notes"
    data = record["data"]
    direct(
        record["commands"][0],
        runner.output / "direct-notes.stdout",
        {str(Path(data["manifest_path"]).parent): str(target)},
    )
    manifest = agent.read(target / "manifest.json")
    layers = []
    for layer, other in zip(data["layers"], manifest["layers"], strict=True):
        estimate = layer["notes"]["data"]
        separate = agent.read(target / other["notes"]["path"])["notes"]
        layers.append(
            {
                "id": layer["layer_id"],
                "equal": (
                    layer["layer_id"] == other["layer_id"]
                    and estimate == separate
                    and layer.get("guitar_from_mix") == other.get("guitar_from_mix")
                ),
                "guitar_from_mix": layer.get("guitar_from_mix"),
                "count": len(estimate),
                **(
                    {
                        "integrated": note_metrics(truth, estimate),
                        "standalone": note_metrics(truth, separate),
                    }
                    if truth is not None
                    else {}
                ),
            }
        )
    return {
        "equal": all(row["equal"] for row in layers)
        and data["transcription"] == manifest["transcription"],
        "transcription": manifest["transcription"],
        "layers": layers,
    }


def synth_pitch(root: Path, assets: Path, output: Path, case: str) -> Record:
    option = "ranker" if case == "ranker-slakh" else case
    if case == "ranker":
        rows = agent.json.loads(
            (root / "synth-pitch/test-base/manifest.json").read_text()
        )
        item = remapped(
            next(
                row
                for row in rows
                if row["split"] == "test" and row.get("condition") == "mf-clean"
            )
        )
    else:
        rows = agent.json.loads((root / "synth-pitch-2/fresh-test.json").read_text())
        item = remapped(
            next(row for row in rows if row["split"] == "test" and row["family"] == "pad")
        )
    for key in ("source", "label"):
        if agent.digest(Path(item[key])) != item[f"{key}_sha256"]:
            raise ValueError(f"Changed frozen {key}: {item['id']}")
    runner = prepare(
        root, assets, output / f"synth-{case}", Path(item["source"]), "synthesizer"
    )
    runner.config["synth_pitch"] = option
    comparison = raw_notes(runner, item["reference"])
    finish(runner)
    return {
        "step": f"synth-{case}",
        "id": item["id"],
        "label": agent.file_record(Path(item["label"])),
        **comparison,
    }


def vocal_tune(root: Path, assets: Path, output: Path) -> list[Record]:
    batch = root / "vocal-fx-2/separation/test/batch-0"
    rows = remapped(agent.read(batch / "batch.json")["items"])
    selected = [
        next(row for row in rows if Path(row["label"]).stem == "dry"),
        next(row for row in rows if Path(row["label"]).stem == "tune-0"),
    ]
    result = []
    for row in selected:
        source = batch / f"separated-{row['id']}.wav"
        runner = prepare(root, assets, output / f"tune-{row['id']}", source, "vocals")
        runner.config["vocal_tune_calibration"] = agent.file_record(
            root / "vocal-fx-2/calibration-tune-separated-v4.json"
        )
        runner.stage(
            "vocal_fx",
            ("separation",),
            "vocal_fx",
            [],
            partial(runner.fx, kind="vocal"),
        )
        record = completed(runner, "vocal_fx")
        window = record["data"]["windows"][0]
        target = runner.output / "direct.json"
        direct(
            record["commands"][0],
            runner.output / "direct.stdout",
            {window["report_path"]: str(target)},
        )
        standalone = agent.read(target)
        truth = agent.read(Path(row["label"]))["truth"]
        result.append(
            {
                "step": "vocal-tune",
                "id": row["id"],
                "equal": standalone == window["report"],
                "schema": standalone["schema"],
                "truth": truth["tune"],
                "integrated": window["report"]["presence"]["tune"],
                "standalone": standalone["presence"]["tune"],
                "source": agent.file_record(source),
                "label": agent.file_record(Path(row["label"])),
            }
        )
        finish(runner)
    return result


def guitar_tone(root: Path, assets: Path, output: Path) -> Record:
    fixture = root / "guitar-tone-match/revision2/test/gs-04_Rock1-130-A_comp-0"
    runner = prepare(
        root, assets, output / "guitar-tone", fixture / "reference.wav", "lead-guitar"
    )
    library = root / "guitar-tone-match/cli-probe-library.json"
    runner.config.update(
        guitar_probe_library=agent.file_record(library),
        guitar_probe_files=agent.probe_files(library),
        guitar_calibration=agent.file_record(
            root / "guitar-fx/round2/models/selected-model.json"
        ),
    )
    runner.stage(
        "guitar_tone",
        ("recording", "separation"),
        "guitar_tone_match",
        [],
        runner.guitar_tone,
    )
    record = completed(runner, "guitar_tone")
    part = record["data"]["parts"][0]
    target = runner.output / "direct-match"
    direct(
        record["commands"][0],
        runner.output / "direct.stdout",
        {str(Path(part["report_path"]).parent): str(target)},
    )
    other = agent.read(target / "match.json")
    report = part["report"]
    finish(runner)
    fields = {
        key: report[key] == other[key]
        for key in (
            "source_sha256",
            "di_sha256",
            "start_s",
            "duration_s",
            "model_sha256",
            "renderer_binary_sha256",
            "initial",
            "matched",
            "qc",
            "initial_loss",
            "matched_reload_loss",
            "trace",
        )
    }
    return {
        "step": "guitar-tone",
        "id": fixture.name,
        "equal": all(fields.values()),
        "fields": fields,
        "integrated_loss": [report["initial_loss"], report["matched_reload_loss"]],
        "standalone_loss": [other["initial_loss"], other["matched_reload_loss"]],
        "label": agent.file_record(fixture / "truth-readback.json"),
    }


def live(root: Path, assets: Path, output: Path) -> Record:
    """Requires a supervisor-owned exclusive separation window."""
    source = root / "separation-sdr/round2c/rendered/test/Track01880/mixture.wav"
    runner = prepare(root, assets, output / "live", source, None)
    runner.config.update(
        kind="live", separation_model=agent.LIVE_MODEL, targets=agent.LIVE_TARGETS
    )
    runner.stage(
        "separation", ("recording",), "stem_analysis separate", [], runner.separation
    )
    record = completed(runner, "separation")
    target = runner.output / "direct-bundle"
    direct(
        record["commands"][0],
        runner.output / "direct-separation.stdout",
        {str(Path(record["data"]["manifest_path"]).parent): str(target)},
    )
    other = agent.read(target / "manifest.json")
    actual = record["data"]
    fields = {
        key: actual[key] == other[key]
        for key in (
            "model",
            "stems",
            "layer_map",
            "source_audio_sha256",
            "recording_id",
            "timeline_revision",
            "frames",
        )
    }
    score_inputs = {
        name: {
            "reference": str(source.with_name(f"{name}.wav")),
            "integrated": actual["stem_paths"][name],
            "standalone": str(target / other["stems"][name]["path"]),
        }
        for name in actual["stem_paths"]
        if source.with_name(f"{name}.wav").is_file()
    }
    score_path = runner.output / "separation-score-input.json"
    agent.save(score_path, {"frames": actual["frames"], "paths": score_inputs})
    score_code = (
        "import json,sys,math; from pathlib import Path; "
        "from research.separation_benchmark import read_audio,si_sdr; "
        "x=json.load(open(sys.argv[1])); "
        "def_sdr=lambda p,q: si_sdr(read_audio(Path(p),x['frames']),"
        "read_audio(Path(q),x['frames'])); "
        "out={name:{k:def_sdr(row['reference'],row[k]) for k in "
        "('integrated','standalone')} for name,row in x['paths'].items()}; "
        "print(json.dumps({name:{k:v if math.isfinite(v) else None for k,v in values.items()} "
        "for name,values in out.items()}))"
    )
    score_output = runner.output / "separation-score.json"
    with score_output.open("x") as log:
        subprocess.run(
            [runner.config["studio_python"], "-c", score_code, str(score_path)],
            cwd=agent.STUDIO,
            stdout=log,
            check=True,
        )
    scores = agent.read(score_output)
    runner.config["synth_pitch"] = "combined"
    notes = raw_notes(runner)
    runner.stage(
        "arrangement", ("recording", "separation"), "studio run", [], runner.arrangement
    )
    arrangement = completed(runner, "arrangement")
    data = arrangement["data"]
    library = Path(data["review_path"]).parents[2]
    receipt = agent.read(
        direct(
            arrangement["commands"][0],
            runner.output / "direct-arrangement.stdout",
            {str(library): str(runner.output / "direct-library")},
        )
    )
    direct_source = Path(receipt["source"])
    direct_review = agent.read(Path(receipt["arrangement"]) / "review.json")
    equal_source = normalized_source(
        Path(data["analysis_source_path"])
    ) == normalized_source(direct_source)
    other_source = agent.read(direct_source)
    technique = [
        {
            "instrument": p["instrument"],
            "bar": p["bar"],
            "marks": p["guitar_technique_evidence"],
        }
        for p in other_source["phrases"]
        if p.get("guitar_technique_evidence")
    ]
    finish(runner)
    return {
        "step": "live-profile-notes-arrangement",
        "equal": all(fields.values())
        and notes["equal"]
        and equal_source
        and data["decisions"] == direct_review["decisions"]
        and data["guitar_technique_candidates"] == technique,
        "separation_fields": fields,
        "separation_si_sdr_db": scores,
        "raw_notes": notes,
        "arrangement_source_equal": equal_source,
        "arrangement_decisions_equal": data["decisions"] == direct_review["decisions"],
        "guitar_decoder_parts": data["separated_guitar_decoder_parts"],
        "guitar_technique_candidates": technique,
        "synth_pitch_combined": data["synth_pitch_combined"],
    }


def replay_saved(
    run: Path, output: Path, *, refined_only: bool = False
) -> list[Record]:
    """Independent direct section refinement and synth matching on saved song inputs."""
    config = agent.read(run / "run.json")
    result = []
    path = next((run / "refined_sections").glob("*/evidence.json"))
    record = agent.load_evidence(path, config)
    if record["status"] != "complete":
        raise ValueError("Expected a complete refined section receipt")
    target = output / "direct-refined"
    direct(
        record["commands"][0],
        output / "direct-refined.stdout",
        {
            str(path.parent / "section-bundle"): str(target),
        },
    )
    timeline = agent.read(target / "manifest.json")["timeline"]
    data = record["data"]
    result.append(
        {
            "step": "refined-sections",
            "equal": (
                timeline["sections"] == data["sections"]
                and timeline.get("key_sections") == data.get("key_sections")
                and timeline["section_basis"] == data["basis"]
            ),
            "section_count": len(timeline["sections"]),
            "evidence": record["id"],
        }
    )
    if refined_only:
        return result
    path = next((run / "synth_tone").glob("*/evidence.json"))
    record = agent.load_evidence(path, config)
    if record["status"] not in ("complete", "partial"):
        raise ValueError("Expected a synth matcher receipt")
    data = record["data"]
    aligned = output / "direct-aligned"
    excerpt = agent.read(
        direct(
            record["commands"][0],
            output / "direct-aligned.stdout",
            {
                str(path.parent / "aligned"): str(aligned),
            },
        )
    )
    expected = {
        key: value for key, value in data["excerpt"].items() if key != "selection"
    }
    target = output / "direct-match"
    direct(
        record["commands"][1],
        output / "direct-match.stdout",
        {
            str(path.parent / "aligned/reference.wav"): str(aligned / "reference.wav"),
            str(path.parent / "aligned/performance.mid"): str(
                aligned / "performance.mid"
            ),
            str(path.parent / "match"): str(target),
            str(path.parent / "cache"): str(output / "direct-cache"),
        },
    )
    other = agent.read(target / "manifest.json")
    selected = data.get("selected_source") or {}
    direct_selected = other.get("selected_source") or {}
    stable_selected = {
        key: value
        for key, value in selected.items()
        if key not in ("render_seconds", "cache_hit")
    }
    stable_direct_selected = {
        key: value
        for key, value in direct_selected.items()
        if key not in ("render_seconds", "cache_hit")
    }
    fields = {
        "aligned_receipt": expected == excerpt,
        **{
            name: agent.digest(aligned / name)
            == agent.digest(path.parent / "aligned" / name)
            for name in ("reference.wav", "performance.mid")
        },
        **{
            key: data.get(key) == other.get(key)
            for key in ("status", "plugin_identity", "comparison")
        },
        "selected_source_excluding_runtime": stable_selected == stable_direct_selected,
    }
    result.append(
        {
            "step": "synth-tone",
            "equal": all(fields.values()),
            "fields": fields,
            "integrated_comparison": data.get("comparison"),
            "standalone_comparison": other.get("comparison"),
            "integrated_source": data.get("selected_source"),
            "standalone_source": other.get("selected_source"),
            "source_identity_equal": all(
                selected.get(key) == direct_selected.get(key)
                for key in ("source", "source_sha256", "name")
            ),
        }
    )
    return result


def replay_dsp_harmony(run: Path, output: Path) -> Record:
    """Re-run saved DSP and compare its exact notes, artifacts and harmony projection."""
    config = agent.read(run / "run.json")
    index = agent.read(max((run / "drafts").glob("*/evidence-index.json")))
    dsp = agent.load_evidence(moved(index["dsp"]), config)
    harmony = agent.load_evidence(moved(index["harmony"]), config)
    if dsp["status"] != "complete" or harmony["status"] != "complete":
        raise ValueError("Expected complete DSP and harmony receipts")
    if harmony["dependencies"] != [dsp["id"]]:
        raise ValueError("Harmony receipt does not reference the selected DSP step")
    folder = Path(dsp["data"]["manifest_path"]).parent
    target = output / "direct-dsp"
    direct(dsp["commands"][0], output / "direct-dsp.stdout", {str(folder): str(target)})
    manifest = agent.read(target / "manifest.json")
    layers = dsp["data"]["layers"]
    direct_layers = manifest["layers"]
    same_layers = [layer["layer_id"] for layer in layers] == [
        layer["layer_id"] for layer in direct_layers
    ]
    notes_equal = same_layers and all(
        layer["notes"]["data"] == agent.read(target / other["notes"]["path"])["notes"]
        for layer, other in zip(layers, direct_layers, strict=True)
    )
    midi_equal = same_layers and all(
        agent.digest(folder / layer["midi"]["path"])
        == agent.digest(target / other["midi"]["path"])
        for layer, other in zip(layers, direct_layers, strict=True)
    )
    source = folder / "source.json"
    separate = target / "source.json"
    source_equal = normalized_source(source) == normalized_source(separate)
    data = agent.read(separate)
    fields = {
        key: data.get(key, []) == harmony["data"][key]
        for key in (
            "local_key_candidates",
            "chord_candidates",
            "ensemble_chord_candidates",
        )
    }
    fields["key_candidate"] = (
        data.get("key_candidate") == harmony["data"]["key_candidate"]
    )
    return {
        "step": "dsp-harmony",
        "kind": config["kind"],
        "input": str(run),
        "evidence": [dsp["id"], harmony["id"]],
        "notes_equal": notes_equal,
        "midi_equal": midi_equal,
        "source_equal": source_equal,
        "source_bytes_equal": agent.digest(source) == agent.digest(separate),
        "harmony_fields": fields,
        "equal": notes_equal and midi_equal and source_equal and all(fields.values()),
    }


def synth_tone_case(root: Path, assets: Path, output: Path) -> list[Record]:
    """Use a frozen held-out MiniFreak clip and the worker's small factory list."""
    rows = agent.json.loads((root / "synth-pitch/test-base/manifest.json").read_text())
    item = remapped(
        next(
            row
            for row in rows
            if row["split"] == "test" and row.get("condition") == "mf-clean"
        )
    )
    runner = prepare(root, assets, output / "synth-tone", Path(item["source"]), "synth")
    runner.config.update(
        synth_pitch="ranker",
        synth_factory_list=agent.file_record(
            root / "synth-tone/round2/product-preview-input/factory-list.json"
        ),
    )
    runner.stage(
        "notes",
        ("recording", "separation"),
        "Basic Pitch",
        [],
        lambda work: runner.transcribe(work, "basic-pitch"),
    )
    runner.stage(
        "dsp",
        ("recording", "separation"),
        "DSP",
        [],
        lambda work: runner.transcribe(work, "dsp"),
    )
    runner.stage(
        "refined_sections",
        ("recording", "dsp"),
        "section refinement",
        [],
        runner.refined_sections,
    )
    runner.stage(
        "synth_tone", ("separation", "notes"), "MiniFreak matcher", [], runner.synth
    )
    finish(runner)
    return replay_saved(runner.output, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-root", type=Path, required=True)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--groups",
        nargs="+",
        required=True,
        choices=(
            "sections",
            "ranker",
            "ranker-slakh",
            "combined",
            "vocal",
            "guitar",
            "live",
            "replay",
            "refined",
            "dsp-harmony",
            "synth-tone",
        ),
    )
    parser.add_argument("--replay-run", type=Path)
    args = parser.parse_args()
    for name in args.groups:
        if name in ("refined", "replay", "dsp-harmony") and args.replay_run is None:
            parser.error(f"--groups {name} requires --replay-run")
    args.output.mkdir(parents=True)
    results = []
    for name in args.groups:
        print(name, flush=True)
        inputs = (args.round_root, args.assets_root, args.output)
        if name == "vocal":
            rows = vocal_tune(*inputs)
        elif name in ("refined", "replay", "dsp-harmony"):
            if name == "dsp-harmony":
                rows = [replay_dsp_harmony(args.replay_run, args.output)]
            else:
                rows = replay_saved(
                    args.replay_run, args.output, refined_only=name == "refined"
                )
        elif name == "synth-tone":
            rows = synth_tone_case(*inputs)
        else:
            value = (
                synth_pitch(*inputs, name)
                if name in ("ranker", "ranker-slakh", "combined")
                else {"sections": sections, "guitar": guitar_tone, "live": live}[name](
                    *inputs
                )
            )
            rows = [value]
        for index, row in enumerate(rows):
            agent.save(args.output / f"{name}-{index}.json", row)
        results.extend(rows)
    agent.save(args.output / "summary.json", {"items": results})


if __name__ == "__main__":
    main()
