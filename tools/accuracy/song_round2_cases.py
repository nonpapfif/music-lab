"""PR64 parity on deterministic CLI routes and sealed saved artifacts.

The plugin and separator render stages are deliberately not called.
"""

import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch

from .core import digest, load, moved, remap


def sealed(path, config):
    import song_agent as agent

    try:
        agent.load_evidence(path, config)
    except (OSError, ValueError):
        return 0.0
    return 1.0


def freeze_evidence(ctx, run, steps=None):
    config = ctx.read(run / "run.json")
    paths = sorted(run.glob("*/*/evidence.json"))
    if steps:
        paths = [p for p in paths if p.parent.parent.name in steps]
    if not paths:
        raise ValueError(f"No saved evidence: {run}")
    for path in paths:
        record = ctx.read(path)
        ctx.file(path.with_suffix(".sha256"))
        if digest(path) != path.with_suffix(".sha256").read_text().strip():
            raise ValueError("Saved evidence seal differs")
        for artifact in record["artifacts"]:
            ctx.file(artifact["path"], artifact["sha256"])
    return config, paths


def run_sealed(run):
    config = load(run / "run.json")
    return float(all(sealed(p, config) for p in run.glob("*/*/evidence.json")))


def damage_one_artifact(path, config, output):
    import song_agent as agent

    doc = load(path)
    artifact = next(r for r in doc["artifacts"] if moved(r["path"]).suffix == ".json")
    output.mkdir(parents=True)
    copied = output / "artifact.json"
    shutil.copyfile(artifact["path"], copied)
    artifact["path"] = str(copied)
    receipt = output / path.parent.parent.name / path.parent.name / "evidence.json"
    receipt.parent.mkdir(parents=True)
    agent.save_evidence(receipt, doc)
    with copied.open("ab") as stream:
        stream.write(b" ")
    return sealed(receipt, config)


def current_direct(command, target, substitutions, *, inject=False):
    import song_agent as agent
    from song_agent_eval import direct

    # Saved commands name the predecessor checkout. Execute the working tree with
    # the installed environments and models, the old argv otherwise unchanged, and
    # only the documented output substitutions.
    cwd = Path(command["cwd"])
    if cwd.name not in ("studio", "tone"):
        raise ValueError(f"Unsupported saved producer working directory: {cwd}")
    lock = load(Path(__file__).with_name("20261203.json"))
    olds = [
        f"{cwd.parent}/",
        *(f"{k}/" for k, v in lock.get("moved_from", {}).items() if v.endswith("/music-lab")),
    ]
    installed = Path(os.environ.get("MCOPY_ASSETS_ROOT", agent.STUDIO)).parent

    def moved(value):
        old = next((o for o in olds if value.startswith(o)), None)
        if old is None:
            return str(remap(value))
        rest = value[len(old) :]
        return str(agent.ROOT / rest if (agent.ROOT / rest).exists() else installed / rest)

    command = {
        **command,
        "argv": [moved(v) for v in command["argv"]],
        "cwd": str(agent.STUDIO if cwd.name == "studio" else agent.TONE),
    }
    real = {os.path.realpath(remap(k)): v for k, v in substitutions.items()}
    result = direct(
        command,
        target,
        {a: real[os.path.realpath(a)] for a in command["argv"] if os.path.realpath(a) in real},
    )
    if inject:
        for value in substitutions.values():
            folder = Path(value)
            if folder.name == "direct-timeline":
                manifest = folder / "manifest.json"
                row = load(manifest)
                row["timeline"]["key_sections"] = []
                manifest.write_text(json.dumps(row))
    return result


def fresh_metrics(row, seal):
    result = {"parity": float(row["equal"]), "evidence_sealed": seal}
    if row["step"] == "sections":
        result.update(
            {
                k: row["integrated"][k]
                for k in (
                    "boundary_0.5_f",
                    "boundary_3.0_f",
                    "pairwise_f",
                    "functional_accuracy",
                    "functional_coverage",
                )
                if k in row["integrated"]
            }
        )
    elif row["step"].startswith("synth-"):
        for layer in row["layers"]:
            if "integrated" in layer:
                result.update(
                    {layer["id"] + "/" + k + "_f1": v["f1"] for k, v in layer["integrated"].items()}
                )
    elif row["step"] == "vocal-tune":
        result["tune_presence_accuracy"] = float(bool(row["truth"]) == row["integrated"])
        result["schema_equal"] = float(row["schema"] == 4)
    return result


def replay_bundle(assets, output, previous, expected_counts):
    import song_agent as agent
    import song_agent_round2_eval as harness
    from song_agent_arrangement_eval import normalized_source

    config = load(previous / "run.json")
    record = agent.load_evidence(next((previous / "recording").glob("*/evidence.json")), config)
    sep = agent.load_evidence(next((previous / "separation").glob("*/evidence.json")), config)
    checkpoint = Path(config["checkpoint"]["path"]).relative_to(config["assets"])
    config.update(
        checkpoint={**config["checkpoint"], "path": str(assets / checkpoint)},
        recording_bundle=agent.file_record(Path(record["data"]["manifest_path"])),
        stem_bundle=agent.file_record(Path(sep["data"]["manifest_path"])),
        assets=str(assets),
        studio_python=str(assets / ".venv/bin/python"),
        tone_python=str(assets.parent / "tone/.venv/bin/python"),
    )
    output.mkdir()
    runner = agent.Pipeline(output, config, None)
    runner.stage("recording", (), "recording_timeline", [], runner.recording)
    runner.stage("separation", ("recording",), "saved stem bundle", [], runner.separation)
    actual = harness.completed(runner, "separation")["data"]
    fields = {
        k: actual[k] == sep["data"][k]
        for k in (
            "model",
            "stems",
            "layer_map",
            "source_audio_sha256",
            "recording_id",
            "timeline_revision",
            "frames",
        )
    }
    notes = harness.raw_notes(runner)
    runner.stage("arrangement", ("recording", "separation"), "studio run", [], runner.arrangement)
    record = harness.completed(runner, "arrangement")
    data = record["data"]
    library = Path(data["review_path"]).parents[2]
    receipt = load(
        harness.direct(
            record["commands"][0],
            output / "direct-arrangement.stdout",
            {str(library): str(output / "direct-library")},
        )
    )
    direct_source = Path(receipt["source"])
    direct_review = load(Path(receipt["arrangement"]) / "review.json")
    equal_source = normalized_source(Path(data["analysis_source_path"])) == normalized_source(
        direct_source
    )
    equal_decisions = data["decisions"] == direct_review["decisions"]
    harness.finish(runner)
    return {
        "parity": float(
            all(fields.values()) and notes["equal"] and equal_source and equal_decisions
        ),
        "bundle_reused": float(actual["reused_bundle"]),
        "evidence_sealed": run_sealed(output),
        "guitar_decoder_route": float(data["separated_guitar_decoder_parts"] == ["guitar"]),
        "synth_combined_route": float(data["synth_pitch_combined"] is True),
        **{
            f"note_count_equal/{r['id']}": float(r["count"] == expected_counts[r["id"]])
            for r in notes["layers"]
        },
    }


def reviewed_bundle_counts(ctx, run, prior_path, old):
    counts = {layer["id"]: layer["count"] for layer in old["raw_notes"]["layers"]}
    path = ctx.root / "accuracy-suite/revision4/master71/bundle-bass-pr71.json"
    receipt = ctx.read(path)
    original_notes = ctx.read(next((run / "notes").glob("*/evidence.json")))["data"]["layers"]
    original_bass = next(
        layer["notes"]["data"] for layer in original_notes if layer["layer_id"] == "bass"
    )
    sep = ctx.read(next((run / "separation").glob("*/evidence.json")))["data"]
    if (
        receipt["previous_sha256"] != ctx.hashes[str(prior_path)]
        or receipt["selected"] != "basic-collapse/frame=0.47,onset=0.7,min=10"
        or receipt["source"] != sep["stem_paths"]["bass"]
        or receipt["source_sha256"] != sep["stems"]["bass"]["sha256"]
        or receipt["previous_notes"] != original_bass
        or len(original_bass) != counts["bass"]
        or receipt["previous_count"] != counts["bass"]
        or len(receipt["successor_notes"]) != receipt["successor_count"]
    ):
        raise ValueError("PR 71 bundle bass successor differs from its frozen source")
    ctx.file(receipt["source"], receipt["source_sha256"])
    change = {
        "id": "Track01880/bass",
        "changes": {
            "note_count": {"previous": counts["bass"], "successor": receipt["successor_count"]}
        },
    }
    ctx.record_successor(
        prior_path, path, [change], "PR 71 (51edd53): bass threshold and octave collapse"
    )
    counts["bass"] = receipt["successor_count"]
    return counts


def resume_replay(run, output, config, paths):
    import song_agent as agent

    output.mkdir()
    for path in paths:
        target = output / path.relative_to(run)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        shutil.copyfile(path.with_suffix(".sha256"), target.with_suffix(".sha256"))
    before = {p.relative_to(output) for p in output.glob("*/*/evidence.json")}
    runner = agent.Pipeline(output, config, None)
    # No expensive action may run in a resume check, including one accidentally
    # triggered by corrupt/stale/missing receipts.
    with patch.object(
        agent.Pipeline, "command", side_effect=RuntimeError("Unexpected resume command")
    ) as command:
        results = runner.run()
    after = {p.relative_to(output) for p in output.glob("*/*/evidence.json")}
    latest = {
        p.parent.parent.name: load(p)["id"]
        for p in sorted(paths)
        if load(p)["status"] == "complete"
    }
    return {
        "resume_identical": float(
            before == after
            and command.call_count == 0
            and {k: r["id"] for k, r in results.items()} == latest
        )
    }


def song_round2(ctx):
    import song_agent_round2_eval as harness

    root = ctx.root / "song-agent"
    original = {
        (r["step"], r["id"]): r
        for r in ctx.read(root / "round2-new-parity-v2/summary.json")["items"]
    }
    ranker = ctx.read(root / "round2-ranker-domain-parity/summary.json")["items"][0]
    ranker_slakh = ctx.read(root / "round2-review-ranker-slakh-8683001/summary.json")["items"][0]
    ctx.file(ctx.root / "synth-pitch/test-base/manifest.json")
    ctx.file(ctx.root / "synth-pitch-2/fresh-test.json")
    ctx.file(ctx.root / "structure/frozen-strict.json")
    ctx.file(ctx.root / "vocal-fx-2/separation/test/batch-0/batch.json")
    ctx.file(ctx.root / "vocal-fx-2/calibration-tune-separated-v4.json")
    for path in (
        ctx.root / "guitar-fx/guitar_fx_model.json",
        ctx.root / "vocal-fx/calibration.json",
    ):
        ctx.file(path)

    for name, prior in (
        ("sections", original["sections", "1047"]),
        ("ranker", ranker),
        ("ranker-slakh", ranker_slakh),
        ("combined", original["synth-combined", "slakh-Track01960-S00"]),
    ):
        inputs = []
        if "source" in prior:
            inputs.append((prior["source"]["path"], prior["source"]["sha256"]))
        if "labels" in prior:
            inputs.extend((r["path"], r["sha256"]) for r in prior["labels"])
        elif "label" in prior:
            inputs.append((prior["label"]["path"], prior["label"]["sha256"]))
        if name != "sections":
            manifest = ctx.root / (
                "synth-pitch/test-base/manifest.json"
                if name == "ranker"
                else "synth-pitch-2/fresh-test.json"
            )
            item = next(r for r in load(manifest) if r["id"] == prior["id"])
            inputs.append((item["source"], item["source_sha256"]))

        def evaluate(n=name, old=prior):
            dest = ctx.output / "round2" / n
            dest.mkdir(parents=True)
            with patch.object(
                harness,
                "direct",
                side_effect=lambda *a, **k: current_direct(
                    *a, **k, inject=ctx.inject and n == "sections"
                ),
            ):
                actual = (
                    harness.sections(ctx.root, ctx.assets, dest)
                    if n == "sections"
                    else harness.synth_pitch(ctx.root, ctx.assets, dest, n)
                )
            if actual["id"] != old["id"]:
                raise ValueError("Song round2 selected different frozen source")
            run = dest / ("sections" if n == "sections" else "synth-" + n)
            return fresh_metrics(actual, run_sealed(run))

        ctx.add(
            "round2/" + name,
            prior["id"],
            fresh_metrics(prior, 1.0),
            evaluate,
            inputs,
            quick=name == "sections",
        )

    vocal_results = {}
    for ident in ("00", "03"):
        old = original["vocal-tune", ident]

        def evaluate(i=ident):
            if not vocal_results:
                dest = ctx.output / "round2/vocal"
                dest.mkdir(parents=True)
                with patch.object(harness, "direct", side_effect=current_direct):
                    rows = harness.vocal_tune(ctx.root, ctx.assets, dest)
                vocal_results.update(
                    {
                        r["id"]: fresh_metrics(r, run_sealed(dest / ("tune-" + r["id"])))
                        for r in rows
                    }
                )
            return vocal_results[i]

        ctx.add(
            "round2/vocal",
            ident,
            fresh_metrics(old, 1.0),
            evaluate,
            [(old[k]["path"], old[k]["sha256"]) for k in ("source", "label")],
        )

    for kind in ("studio", "live"):
        run = root / f"round2-{kind}-full"
        ref_config, refined_paths = freeze_evidence(ctx, run, {"refined_sections"})
        old = ctx.read(root / f"round2-{kind}-refined-parity/summary.json")["items"][0]

        def refined(r=run, k=kind, o=old, c=ref_config, p=refined_paths):
            dest = ctx.output / "round2" / ("refined-" + k)
            dest.mkdir(parents=True)
            with patch.object(harness, "direct", side_effect=current_direct):
                actual = harness.replay_saved(r, dest, refined_only=True)[0]
            return {
                "parity": float(actual["equal"]),
                "section_count_equal": float(actual["section_count"] == o["section_count"]),
                "evidence_sealed": float(all(sealed(x, c) for x in p)),
            }

        ctx.add(
            "round2/refined",
            kind,
            {"parity": 1.0, "section_count_equal": 1.0, "evidence_sealed": 1.0},
            refined,
            quick=False,
        )
        harm_config, paths = freeze_evidence(ctx, run, {"dsp", "harmony"})
        ctx.file(root / f"round2-review-{kind}-dsp-harmony-8683001/summary.json")

        def harmony(r=run, k=kind, c=harm_config, p=paths):
            dest = ctx.output / "round2" / ("harmony-" + k)
            dest.mkdir(parents=True)
            with patch.object(harness, "direct", side_effect=current_direct):
                actual = harness.replay_dsp_harmony(r, dest)
            return {
                "parity": float(actual["equal"]),
                "evidence_sealed": float(all(sealed(x, c) for x in p)),
            }

        ctx.add(
            "round2/dsp-harmony",
            kind,
            {"parity": 1.0, "evidence_sealed": 1.0},
            harmony,
            quick=False,
        )

    bundle_run = root / "round2-live-parity/live"
    freeze_evidence(ctx, bundle_run, {"recording", "separation", "notes", "arrangement"})
    prior_path = root / "round2-live-parity/summary.json"
    old = ctx.read(prior_path)["items"][0]
    counts = reviewed_bundle_counts(ctx, bundle_run, prior_path, old)
    expected = {
        "parity": 1.0,
        "bundle_reused": 1.0,
        "evidence_sealed": 1.0,
        "guitar_decoder_route": 1.0,
        "synth_combined_route": 1.0,
        **{f"note_count_equal/{r['id']}": 1.0 for r in old["raw_notes"]["layers"]},
    }

    def saved_bundle():
        dest = ctx.output / "round2/live-bundle"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with patch.object(harness, "direct", side_effect=current_direct):
            return replay_bundle(ctx.assets, dest, bundle_run, counts)

    ctx.add("round2/saved-live-bundle", "Track01880", expected, saved_bundle, quick=False)

    for name, run, step in (
        ("guitar", root / "round2-new-parity-v2/guitar-tone", "guitar_tone"),
        ("synth", root / "round2-synth-tone-parity/synth-tone", "synth_tone"),
    ):
        config, paths = freeze_evidence(ctx, run, {step, "recording"})

        def evaluate(ps=paths, c=config, n=name):
            if ctx.inject:
                record = next(p for p in ps if p.parent.parent.name == "recording")
                return {
                    "evidence_sealed": damage_one_artifact(record, c, ctx.output / "seal-probe" / n)
                }
            return {"evidence_sealed": float(all(sealed(p, c) for p in ps))}

        ctx.add("round2/saved-tone-seal", name, {"evidence_sealed": 1.0}, evaluate)

    resume = root / "round2-review-resume-round2-live-8683001"
    config, paths = freeze_evidence(ctx, resume)
    ctx.add(
        "round2/resume",
        "live",
        {"resume_identical": 1.0},
        lambda: resume_replay(resume, ctx.output / "resume", config, paths),
        quick=False,
    )
