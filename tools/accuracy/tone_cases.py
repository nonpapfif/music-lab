"""Tone adapters: analyze existing renders and replay frozen measured reload pools."""

import csv
from itertools import combinations
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from .core import moved, remap, remapped, write


def vocal_fx(ctx):
    from vocal_fx import EFFECTS, RATE, calibrated_estimates, features, read_audio

    root = ctx.root / "vocal-fx/revision-2"
    calibration = ctx.read(root / "calibration.json")
    ctx.fast_limit = 8

    def compact(truth, pred):
        result = {}
        for key in EFFECTS:
            if key in truth:
                hit = pred.get(key, -1) >= calibration["thresholds"].get(key, 0.5)
                actual = bool(truth[key])
                result[f"{'positive' if actual else 'negative'}/{key}"] = float(hit == actual)
        if truth.get("harmony") and "harmony_interval" in truth:
            mode = int(pred.get("harmony_scale", -1) >= 0.5)
            result["joint_harmony"] = float(
                mode == int(truth["harmony_scale"])
                and pred.get("harmony_interval") == truth["harmony_interval"]
            )
        for k in ("delay_ms", "reverb_pre_ms", "delay_feedback", "chorus_width", "comp_amount"):
            if k in truth:
                result[f"negative_mae/{k}"] = -abs(pred[k] - truth[k]) if k in pred else None
        return result

    def evaluate(row, active):
        x = read_audio(moved(row["audio"]), 0, 30)
        if active:
            x = x[:, round(0.4 * RATE) : -round(3.7 * RATE)]
        pred = calibrated_estimates(features(x), calibration)
        if ctx.inject:
            pred = {**pred, **{k: 0.0 for k in EFFECTS}, "harmony_interval": 0}
        return compact(row["truth"], pred)

    for tag, split, folder in (
        ("test", "test", "features-v3"),
        ("test-active", "test", "active-features-v3"),
        ("phrases", "phrases", "features-v3"),
        ("phrases-active", "phrases", "active-features-v3"),
        ("test-separated", "test", "separated-features-v3"),
        ("test-paired-clean", "test", "features-v3"),
    ):
        active = folder.startswith("active")
        prior = {}
        with ctx.file(root / f"{tag}-per-item.csv").open() as stream:
            for r in csv.DictReader(stream):
                by_target = prior.setdefault(r["label"], {})
                if r["calibrated"]:
                    by_target[r["target"]] = float(r["calibrated"])
        for path in sorted((root / folder).glob("*/*/[0-9][0-9].json")):
            row = ctx.read(path)
            if row["split"] != split or row["label"] not in prior:
                continue
            pred = prior[row["label"]]
            expected = compact(row["truth"], pred)
            if "joint_harmony" in expected:
                expected["joint_harmony"] = pred["harmony_mode_interval_joint"]
            ctx.add(
                tag,
                str(path.relative_to(root)),
                expected,
                lambda r=row, a=active: evaluate(r, a),
                [(row["audio"], row["audio_sha256"]), (row["label"], row["label_sha256"])],
            )

    # Independent singer-disjoint challenge, including all separated audio.
    prior = {}
    with ctx.file(root / "harmony-before-after.csv").open() as stream:
        for r in csv.DictReader(stream):
            prior[r["set"], r["label"]] = r
    challenge = root / "harmony-challenge"
    for tag, folder in (
        ("fresh-full", "features-v3"),
        ("fresh-separated", "separated-features-v3"),
    ):
        for path in sorted((challenge / folder).glob("*/*/[0-9][0-9].json")):
            row = ctx.read(path)
            if row["split"] != "test" or (tag, row["label"]) not in prior:
                continue
            old = prior[tag, row["label"]]
            expected = float(
                old["actual_mode"] == old["after_mode"]
                and old["actual_interval"] == old["after_interval"]
            )

            def replay(r=row):
                return {"joint_harmony": evaluate(r, False)["joint_harmony"]}

            ctx.add(
                tag,
                str(path.relative_to(challenge)),
                {"joint_harmony": expected},
                replay,
                [(row["audio"], row["audio_sha256"]), (row["label"], row["label_sha256"])],
            )

    from .vocal_tune_cases import vocal_tune

    vocal_tune(ctx)


def guitar_numeric_metrics(truth, pred, tolerances, numeric):
    """Match the published comparable prediction and applicable-label denominators."""
    result = {}
    for k, tolerance in tolerances.items():
        if k not in truth:
            continue
        error = abs(pred[k] - truth[k]) if k in pred else None
        within = error is not None and error <= tolerance
        family = numeric[k][0]
        family_key = family if family in truth else f"presence_{family}"
        result[f"within/{k}"] = float(within)
        result[f"negative_mae/{k}"] = -error if error is not None else None
        result[f"joint/{k}"] = float(within and pred.get(family_key) == truth.get(family_key))
        result[f"predicted/{k}"] = float(error is not None)
    return result


def guitar_fx(ctx):
    from guitar_fx import CLASSES, NUMERIC, features, predict, read_audio
    from research.guitar_fx_evaluate import TOLERANCE
    from research.guitar_fx_round2_data import read_au
    from research.guitar_fx_round2_fit import DURATION, FAMILIES, PRESENCE, baseline

    root = ctx.root / "guitar-fx"
    data = root / "round2"
    model = ctx.read(data / "models/selected-model.json")
    prior = {r["id"]: r for r in ctx.read(data / "models/sep_rbf-items.json")}
    for path in sorted((data / "au").glob("*.json")):
        ctx.file(path)
    rows = (
        ctx.read(data / "synthetic_features.json")
        + read_au(root)
        + ctx.read(data / "separated_features.json")
    )
    ctx.fast_limit = 12

    def compact(truth, pred):
        result = {}
        for k in PRESENCE:
            if k in truth:
                result[f"{'negative' if truth[k] == 'none' else 'positive'}/{k}"] = float(
                    pred.get(k) == truth[k]
                )
        for k in CLASSES:
            if k in truth:
                result[f"class/{k}/{truth[k]}"] = float(pred.get(k) == truth[k])
        result.update(guitar_numeric_metrics(truth, pred, TOLERANCE, NUMERIC))
        return result

    for row in rows:
        if row["split"] != "test":
            continue
        old = prior[row["id"]]

        def evaluate(r=row):
            try:
                vector, measurements = features(
                    read_audio(moved(r["path"]), r.get("start_s", 0), DURATION)
                )
            except ValueError:
                if "error" not in r:
                    raise
                pred = {}
            else:
                if ctx.inject:
                    pred = baseline(dict(r, measurements=measurements))
                else:
                    pred, _ = predict(vector, model, measurements)
                    pred.update(
                        {f"presence_{k}": "none" if pred[k] == "none" else "on" for k in FAMILIES}
                    )
            return compact(r["truth"], pred)

        ctx.add(
            row["domain"],
            row["id"],
            compact(row["truth"], old["trained"]),
            evaluate,
            [(row["path"], None)],
        )

    from .guitar_detail_cases import guitar_detail

    guitar_detail(ctx)


def minifreak(ctx):
    from minifreak_lab.matcher import reload_rms_metrics
    from scripts.evaluate_minifreak_reload import baseline_rms, partition_rates

    root = ctx.root / "minifreak-match"
    items = ctx.read(root / "test-metrics.json")
    selection = ctx.read(root / "test-6db/selection.json")["presets"]
    ctx.fast_limit = (
        96  # All partitions are cheap; rare false failures would be missed by sampling.
    )

    def rule(a, b):
        if ctx.inject:
            return baseline_rms(a, b)
        return reload_rms_metrics(a, b, True)["reload_rms_validation_passed"]

    for index, (row, selected) in enumerate(zip(items, selection, strict=True)):
        candidates = [
            root / name / f"{index:03}/receipt.json"
            for name in ("test-6db", "test-6db-resumed", "test-6db-resumed2")
        ]
        receipts = [p for p in candidates if p.is_file()]
        if len(receipts) != 1:
            raise ValueError(f"Expected one complete reload receipt: {index}")
        receipt = ctx.read(receipts[0])
        if receipt["source_sha256"] != selected["sha256"] or row["source"] != receipt["source"]:
            raise ValueError("Reload split changed")
        # Both explicitly silent presets have no eligible levels. Keep them as counted exclusions.
        expected = {"eligible": float("rms_pass" in row.get("same", {}))}
        if expected["eligible"]:
            expected.update(
                ordered_same=float(row["same"]["rms_pass"]["proposed"]),
                ordered_volume=float(not row["volume"]["rms_pass"]["proposed"]),
                negative_false_failure=-row["same"]["partitions"]["proposed"]["false_failure"],
                negative_miss_3db=-row["same"]["partitions"]["proposed"]["miss_3db"],
                negative_miss_6db=-row["same"]["partitions"]["proposed"]["miss_6db"],
                negative_miss_one_6db=-row["same"]["partitions"]["proposed"]["miss_one_6db"],
                negative_volume_miss=-row["volume"]["alternative_real_baselines"]["proposed"],
            )

        def replay(r=receipt):
            groups = r["groups"]
            if not all(
                len(groups.get(k, [])) == 5 and all(t.get("usable") for t in groups[k])
                for k in ("before", "same", "volume")
            ):
                return {"eligible": 0.0}
            before, same, volume = (
                [t["rms_db"] for t in groups[k]] for k in ("before", "same", "volume")
            )
            pool = before + same
            scores = partition_rates(pool, rule)
            return {
                "eligible": 1.0,
                "ordered_same": float(rule(before, same)),
                "ordered_volume": float(not rule(before, volume)),
                "negative_false_failure": -scores["false_failure"],
                "negative_miss_3db": -scores["miss_3db"],
                "negative_miss_6db": -scores["miss_6db"],
                "negative_miss_one_6db": -scores["miss_one_6db"],
                "negative_volume_miss": -mean(rule(list(a), volume) for a in combinations(pool, 5)),
            }

        ctx.add("real-reload-partitions", f"{index:03}", expected, replay)


def synth_tone(ctx):
    import numpy as np
    from minifreak_lab.match_stem_features import PAIR_COLUMNS
    from minifreak_lab.match_stem_ranker import rank_scores
    from research.synth_fresh_rank import evaluate
    from research.synth_rank_eval import run, summary
    from research.synth_refinement_eval import evaluate as refine
    from research.synth_stem_rank import build_matrix, load_matrix, summarize

    root = ctx.root / "synth-tone"

    def compact(result, methods):
        return {
            f"{method}/{key}": (v if key in ("n", "top1", "top5") or v is None else -v)
            for method in methods
            for key, v in result[method].items()
            if key
            in (
                "top1",
                "top5",
                "n",
                "mean_rank",
                "parameter_mae",
                "mae",
                "seed_mae",
                "refined_mae",
                "baseline_distance",
                "clean_mfcc_l1",
                "clean_spectral_distance",
                "spectral",
                "mfcc",
            )
        }

    def verify_queries(actual, expected, identity_fields):
        def keys(rows):
            return sorted(
                tuple(str(r[k]) for k in identity_fields)
                for r in rows
                if r["method"] in ("baseline", "shared")
            )

        if keys(actual) != keys(expected):
            raise ValueError("Synth retrieval query identities changed")

    fresh = root / "data-5.1.2"
    mixture = root / "fresh-test-mixture"
    # The fresh harness verifies all saved take hashes before feature extraction.
    for stage in ("mix", "clean", "separated"):
        prior = ctx.read(fresh / f"test-{stage}-results.json")
        expected = prior["summary"]
        inputs = [(fresh / "dataset.json", None), (fresh / "performance.mid", None)]
        for p in sorted(fresh.glob("*/item.json")) + sorted(fresh.glob("*/modulation.json")):
            inputs.append((p, None))
        if stage != "clean":
            inputs.extend(
                [
                    (mixture / "mix.json", None),
                    (mixture / ("mix.wav" if stage == "mix" else "separated/synth.wav"), None),
                ]
            )

        def replay(s=stage, old=prior):
            view = ctx.view(mixture) if s != "clean" else mixture
            if ctx.inject:
                with patch(
                    "research.synth_fresh_rank.factory_ranking_score",
                    side_effect=lambda _a, _b, baseline: baseline,
                ):
                    result = evaluate(fresh, "test", s, view)
            else:
                result = evaluate(fresh, "test", s, view)
            verify_queries(result["records"], old["records"], ("target", "group", "method"))
            if result["candidate_count"] != old["candidate_count"]:
                raise ValueError("Synth factory candidate count changed")
            return compact(result["summary"], ("baseline", "shared"))

        ctx.add(
            "fresh",
            stage,
            compact(expected, ("baseline", "shared")),
            replay,
            inputs,
            quick=stage == "mix",
        )

    # History includes clean and separated conditions. This is replay, not new plugin rendering.
    cached = root / "cached"
    groups = ctx.read(cached / "groups.json")
    historic = [(g["midi"], None) for g in groups if g["split"] == "test"]
    for g in groups:
        if g["split"] == "test":
            for row in g["factory"] + g["edits"]:
                historic.append((Path(row["entry"]["entry"]).parent / "raw.wav", None))
    for stage in ("clean", "mix", "separated"):
        prior = ctx.read(cached / f"test-{stage}-results.json")
        old = prior["summary"]
        inputs = list(historic)
        if stage != "clean":
            inputs += [
                (cached / "test-mix.json", None),
                (cached / ("test-mix.wav" if stage == "mix" else "test-separated/synth.wav"), None),
            ]

        def replay(s=stage, old_rows=prior["records"]):
            rows = run(ctx.view(cached), "test", s)
            verify_queries(rows, old_rows, ("key", "group", "method"))
            return compact(summary(rows), ("baseline", "shared"))

        ctx.add(
            "historical", stage, compact(old, ("baseline", "shared")), replay, inputs, quick=False
        )

    refinement = ctx.read(cached / "test-refinement-shared-fine-baseline.json")

    def replay_refinement():
        result = refine(ctx.view(cached), "test", "shared", fine_baseline=True)
        verify_queries(result["records"], refinement["records"], ("query", "group", "method"))
        return compact(result["summary"], ("baseline", "shared"))

    ctx.add(
        "historical-refinement",
        "clean",
        compact(refinement["summary"], ("baseline", "shared")),
        replay_refinement,
        historic,
        quick=False,
    )

    # Round 3 kept the source ranker opt-in. Replay the runtime ranker on the exact
    # frozen feature matrix, and in full mode also recompute acoustic pair features.
    for round_name in ("round2", "round3"):
        folder = root / round_name / "test"
        old = ctx.read(folder / "results.json")["metrics"]
        receipt = ctx.read(folder / "feature-receipt.json")
        methods = tuple(old)
        inputs = [
            (folder / "manifest.json", receipt["manifest_sha256"]),
            (folder / "features.npz", receipt["features_sha256"]),
        ]
        manifest = ctx.read(folder / "manifest.json")
        dataset = Path(remap(manifest["dataset"]))
        audio_inputs = [
            (dataset / "dataset.json", None),
            (dataset / "performance.mid", manifest["midi_sha256"]),
        ]
        for name in ("item.json", "modulation.json"):
            found = (d / name for d in sorted(dataset.iterdir()))
            audio_inputs.extend((p, None) for p in found if moved(p).is_file())
        for path in manifest["jobs"]:
            job = ctx.read(path)
            audio_inputs.append((Path(job["output"]) / "raw-manifest.json", None))

        def score_matrix(path, names, original):
            found, matrix = load_matrix(path)
            if found["candidates"] != original["candidates"]:
                raise ValueError("Synth matrix candidate identities changed")
            keys = (
                "id",
                "source",
                "kind",
                "batch",
                "offset",
                "count",
                "target_index",
                "wav_sha256",
            )
            if [tuple(remapped(r[k]) for k in keys) for r in found["query_rows"]] != [
                tuple(remapped(r[k]) for k in keys) for r in original["query_rows"]
            ]:
                raise ValueError("Synth matrix query identities changed")
            pair = matrix["pair"]
            predictions = {
                "baseline": pair[:, :, PAIR_COLUMNS.index("synth")],
                "route": pair[:, :, PAIR_COLUMNS.index("routed")],
            }
            if "ranker" in names:
                predictions["ranker"] = (
                    predictions["baseline"]
                    if ctx.inject
                    else np.stack([rank_scores(r) for r in pair])
                )
            return compact({k: summarize(predictions[k], matrix, k) for k in names}, names)

        ctx.add(
            round_name,
            "frozen-features",
            compact(old, methods),
            lambda p=folder, m=methods, original=receipt: score_matrix(p, m, original),
            inputs,
        )

        def rebuild(p=folder, names=methods, name=round_name, original=receipt):
            dest = ctx.output / name
            dest.mkdir()
            frozen = ctx.read(p / "manifest.json")
            view = str(ctx.view(moved(frozen["dataset"])))
            jobs = []
            for i, job in enumerate(frozen["jobs"]):
                jobs.append(str(dest / f"job-{i}.json"))
                write(dest / f"job-{i}.json", remapped(ctx.read(job)))
            write(dest / "manifest.json", {**remapped(frozen), "dataset": view, "jobs": jobs})
            build_matrix(dest)
            return score_matrix(dest, names, original)

        ctx.add(
            round_name + "-audio",
            "rebuild-features",
            compact(old, methods),
            rebuild,
            [*inputs, *audio_inputs, *receipt["stem_hashes"].items()],
            quick=False,
        )

    from .synth_route_cases import synth_route

    synth_route(ctx)
