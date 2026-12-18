"""Studio accuracy adapters using the published test splits, never fitting on them."""

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

from .core import load, moved, remapped


def note_inputs(item):
    return [(item["source"], item["source_sha256"]), (item["label"], item["label_sha256"])]


def indexed(rows):
    return {row["id"]: row for row in rows}


def raw_metrics(row):
    return {
        f"{stage}_{name}": row[stage][name]
        for stage in ("onset", "offset")
        for name in ("precision", "recall", "f1")
    }


def folded_raw_metrics(reference, prediction):
    from research.transcription_gt.metrics import score

    from .tsumugi_cases import octave_fold

    return {
        f"folded_{key}": value
        for key, value in raw_metrics(
            score(octave_fold(reference), octave_fold(prediction))
        ).items()
    }


def bass_folded_receipts(ctx):
    root = ctx.root / "transcription-gt"
    pr71 = ctx.root / "bass-tab"
    receipt = ctx.read(ctx.root / "accuracy-suite/revision4/master71/bass-pr71-folded.json")
    if receipt["selected"] != "basic-collapse/frame=0.47,onset=0.7,min=10":
        raise ValueError("Incorrect frozen PR 71 bass decoder")
    ctx.file(root / "slakh-manifest.json", receipt["manifest_sha256"])
    ctx.file(root / "runs/slakh/basic/per-item.json", receipt["prior_sha256"])
    ctx.file(pr71 / "transcription-test-basic.json", receipt["pr71_scores_sha256"])
    ctx.file(pr71 / "datasets/slakh-bass/manifest.json", receipt["pr71_manifest_sha256"])
    rows = indexed(receipt["rows"])
    expected_ids = {
        i["id"]
        for i in ctx.read(root / "slakh-manifest.json")
        if i["split"] == "test" and i["part"] == "bass"
    }
    if rows.keys() != expected_ids or len(rows) != 49:
        raise ValueError("Folded bass receipt does not cover the frozen held-out cohort")
    return rows


@lru_cache(maxsize=1)
def basic_model():
    from acoustic.note_model import BasicPitch

    return BasicPitch()


def transcription(ctx):
    from acoustic.media import decode
    from research.transcription_gt.metrics import score

    root = ctx.root / "transcription-gt"
    model = ctx.assets / "models/basic-pitch/nmp.onnx"
    folded = bass_folded_receipts(ctx)
    for ds in ("guitarset", "slakh", "slakh-keys", "slakh-synth"):
        items = ctx.read(root / f"{ds}-manifest.json")
        guitar = indexed(
            [
                r
                for r in ctx.read(root / "common-guitar-per-item.json")
                if r["setting"] == "frame=0.47,onset=0.7,min=7"
            ]
        )
        keys = indexed(
            [
                r
                for r in ctx.read(root / "keyboard-families-per-item.json")
                if r["family"] == "keys" and r["setting"] == "frame=0.29,onset=0.52,min=7"
            ]
        )
        bass = indexed(
            [
                r
                for r in ctx.read(root / "runs/slakh/basic/per-item.json")
                if r["part"] == "bass"
                and r["setting"] == "frame=0.29,onset=0.52,min=7"
                and r["split"] == "test"
            ]
        )
        for item in items:
            if item["split"] != "test":
                continue
            family = item["part"]
            if family == "keyboard" and 80 <= item["program"] <= 95:
                # PR #47 superseded the synth decoder; the duration adapter covers those clips.
                continue
            prior = {"guitar": guitar, "keyboard": keys, "bass": bass}[family][item["id"]]
            expected = raw_metrics(prior)
            inputs = [*note_inputs(item), (model, None)]
            if family == "bass":
                row = folded[item["id"]]
                if (
                    row["raw_before"] != expected
                    or row["source_sha256"] != item["source_sha256"]
                    or row["label_sha256"] != item["label_sha256"]
                ):
                    raise ValueError("Folded bass receipt does not match historical truth")
                expected.update({f"folded_{k}": v for k, v in row["folded_after"].items()})
                inputs.extend(
                    (e["path"], e["sha256"])
                    for e in (row["old_activations"], row["pr71_activations"])
                    if e is not None
                )

            def evaluate(i=item, f=family):
                # Legacy threshold regression: force the instrument-agnostic decoder.
                notes = basic_model().predict(
                    decode(moved(i["source"])), family=None if ctx.inject else f
                )
                pred = [
                    dict(asdict(n), end=min(n.end, i["duration"]))
                    for n in notes
                    if 0 <= n.start < min(n.end, i["duration"])
                ]
                result = raw_metrics(score(i["reference"], pred))
                if f == "bass":
                    result.update(folded_raw_metrics(i["reference"], pred))
                return result

            ctx.add(f"{ds}/{family}", item["id"], expected, evaluate, inputs)


def arrangement(ctx):
    from arrangement.allocation import arrange
    from research.arrangement_cover.evaluate import metrics, playability_violations

    root = ctx.root / "score-loss/round2"
    prior = ctx.read(root / "review-fix/mixed-final/summary.json")
    profile = load("profiles/band-live.json")

    def compact(row):
        values = {"physical_violations": -len(row["violations"])}
        for group in ("core", "nonband"):
            r = row[group]
            for key in ("50ms_matches", "grid_matches"):
                values[f"{group}/{key}"] = r.get(key, 0)
            values[f"{group}/exact_f1"] = (
                2 * r.get("50ms_matches", 0) / (r["reference"] + r.get("estimated", 0))
            )
        values["nonband/transitions"] = row["nonband"].get("matched_transitions", 0)
        return values

    for track, baseline in sorted(prior.items()):
        path = root / "coverage-base" / f"{track}.json"
        midi = (
            ctx.root
            / "arrangement-cover/Slakh2100_MIDIs/slakh2100_flac_redux/test"
            / track
            / "all_src.mid"
        )

        def evaluate(p=path):
            source = load(p)["source"]
            for phrase in source["phrases"]:
                phrase["difficulty_evidence"] = phrase["difficulty"]
            rows = arrange(source, profile)
            if ctx.inject:
                # Simulate a coverage-loss bug at the allocation output boundary.
                rows = [r for r in rows if r["status"] != "assigned"]
            return compact(
                dict(
                    metrics(source, rows, profile),
                    violations=playability_violations(source, profile, rows),
                )
            )

        ctx.add("band-live", track, compact(baseline), evaluate, [(path, None), (midi, None)])


def invalid_string_shape(notes, pairs, tuning, cap):
    return (
        len(pairs) != len(notes)
        or len({s for s, _ in pairs}) != len(notes)
        or any(
            not 1 <= s <= len(tuning) or not 0 <= f <= cap or tuning[s - 1] + f != pitch
            for pitch, (s, f) in zip(notes, pairs)
        )
    )


def invalid_keyboard_span(notes, setup_record):
    named_minifreak = any(
        isinstance(setup_record.get(key), str)
        and setup_record[key].strip().casefold() in {"minifreak", "arturia minifreak"}
        for key in ("model", "equipment")
    )
    # The 37-key MiniFreak starts on C and shifts only in whole octaves.
    return bool(notes and named_minifreak and max(notes) > min(notes) // 12 * 12 + 36)


def score_physical_violations(rows, profile):
    from itertools import pairwise

    from arrangement.domain import Performer, performing_parts
    from arrangement.percussion_parts import performed_bars

    records = {r["id"]: r for r in performing_parts(profile)}
    players = {key: Performer.from_record(r) for key, r in records.items()}
    fail = 0
    for row in performed_bars(rows).values():
        choices = [
            s
            for s in players[row["player"]].setups
            if s.instrument == row["instrument"] and s.equipment == row["equipment"]
        ]
        if len(choices) != 1:
            raise ValueError("Ambiguous stock-profile setup in performed score")
        setup = choices[0]
        raw = records[row["player"]]
        setup_record = {**raw, **([{}, *raw.get("alternates", [])][setup.index])}
        for notes, shape in zip(row["cells"], row["technique"], strict=True):
            if not notes:
                continue
            invalid = len(notes) > setup.polyphony or any(
                not setup.low <= pitch <= setup.high for pitch in notes
            )
            if setup.instrument in ("keys", "synth"):
                hands = shape["hands"]
                invalid |= invalid_keyboard_span(notes, setup_record)
                invalid |= sorted(n for hand in hands for n in hand) != sorted(notes)
                invalid |= any(
                    len(h) > 5 or (h and max(h) - min(h) > (9 if setup.level < 3 else 12))
                    for h in hands
                )
            elif setup.instrument in ("guitar", "bass"):
                tuning = (
                    (64, 59, 55, 50, 45, 40) if setup.instrument == "guitar" else (43, 38, 33, 28)
                )
                pairs = shape["string_fret"]
                cap = (
                    21
                    if setup.instrument == "guitar"
                    and setup_record.get("model") == "Fender Miyavi Telecaster"
                    else 24
                )
                invalid |= invalid_string_shape(notes, pairs, tuning, cap)
                frets = [f for _, f in pairs if f > 0]
                invalid |= bool(frets and max(frets) - min(frets) > (3 if setup.level < 3 else 5))
                if setup.instrument == "guitar" and (cap == 21 or profile.get("cover_non_band")):
                    fingers = 0
                    for fret in set(frets):
                        strings = sorted(s for s, f in pairs if f == fret)
                        fingers += 1 + sum(
                            any(left < s < right and f < fret for s, f in pairs)
                            for left, right in pairwise(strings)
                        )
                    invalid |= fingers > 4
            fail += int(invalid)
    return fail


def score_loss(ctx):
    from research.score_loss_ground_truth import evaluate

    root = ctx.root / "score-loss"
    round2 = root / "round2"
    groups = [
        (
            round2 / "manifests/test.json",
            round2 / "test-source",
            round2 / "review-fix/test-midi-final",
            4,
        ),
        (
            root / "ground-truth/manifests/guitarset.json",
            root / "review/recheck-1d71cd4/master-eval/guitarset",
            root / "re-review-final/final2/guitarset",
            2,
        ),
    ]
    for cohort in ("guitarset", "slakh-diagnostic"):
        groups.append(
            (
                root / f"ground-truth/manifests/{cohort}.json",
                root / f"review/recheck-1d71cd4/merged-eval/{cohort}",
                round2 / f"review-fix/nonregression/{cohort}",
                4,
            )
        )

    def compact(row):
        data = {}
        for profile, values in row["profiles"].items():
            for stage in (
                "pitch_onset",
                "pitch_onset_offset",
                "pitch_class_onset",
                "attack_group_onset",
            ):
                data[f"{profile}/{stage}"] = values[stage]["f1"]
            data[f"{profile}/chord_jaccard"] = values["matched_chord_pitch_class_jaccard"]
            data[f"{profile}/physical_violations"] = 0
        return data

    for manifest, sources, prior, steps in groups:
        for item in ctx.read(manifest):
            if item["split"] != "test":
                continue
            old = ctx.read(prior / item["id"] / "metrics.json")
            source = sources / item["id"] / "analysis/source.json"
            cohort = item["part"]
            if cohort == "keyboard":
                cohort = "synth" if 80 <= item["program"] <= 95 else "keys"
            if item["dataset"] == "guitarset":
                cohort = "guitarset"
            elif item["part"] == "guitar":
                cohort = "slakh-guitar"
            if steps == 2:
                cohort = "grid2/" + cohort

            def replay(i=item, s=sources, grid=steps):
                dest = ctx.output / "scores" / f"grid{grid}" / i["id"]
                if ctx.inject and i["part"] != "bass":
                    with patch("research.score_loss_ground_truth.arrange", return_value=[]):
                        result = evaluate(remapped(i), dest, grid, ctx.mirror(s, i["id"]))
                else:
                    result = evaluate(remapped(i), dest, grid, ctx.mirror(s, i["id"]))
                values = compact(result)
                for p in result["profiles"]:
                    doc = load(Path("profiles") / f"{p}.json")
                    rows = load(dest / f"{p}-decisions.json")
                    if ctx.inject and i["part"] == "bass":
                        for row in rows:
                            if row.get("status") == "assigned" and row.get("instrument") == "bass":
                                for shape in row["technique"]:
                                    for pair in shape.get("string_fret", []):
                                        pair[1] = 99
                    values[f"{p}/physical_violations"] = -score_physical_violations(rows, doc)
                return values

            ctx.add(cohort, item["id"], compact(old), replay, [*note_inputs(item), (source, None)])


def key(ctx):
    from statistics import mean

    from acoustic.key_estimation import estimate_key
    from acoustic.media import decode
    from research.key_accuracy import predict, score
    from research.key_region_accuracy import evaluate as evaluate_regions

    root = ctx.root / "tempo-key/key-only"
    rows = ctx.read(root / "product-guard-predictions.json")

    def compact(value):
        return {"weighted": value["weighted"], "exact": float(value["error"] == "exact")}

    for row in rows:
        item = row["item"]
        # These files preserve the original input hashes (the scored receipt itself does not).
        receipt = ctx.read(root / "test" / item["dataset"] / f"{item['id']}.json")

        def evaluate(i=item):
            pred = None if ctx.inject else estimate_key(decode(moved(i["audio"])))
            return compact(score(i["key"], pred))

        ctx.add(
            item["dataset"],
            item["id"],
            compact(row["scores"]["product"]),
            evaluate,
            [(item["audio"], receipt["audio_sha256"])],
        )

    # Secondary research sets use their already-frozen settings and prepared evidence.
    locked = ctx.read(root / "locked.json")
    stem = ctx.read(root / "stems/test-summary.json")
    primary = ctx.read(root / "stems/primary-descriptive.json")["test"]
    for method in stem["predictions"]:
        for config_name, expected in (
            ("chord", stem["metrics"][method]),
            ("primary", primary[method]),
        ):
            config = locked[config_name]

            def replay(m=method, cfg=config):
                values = [
                    score(
                        r["item"]["key"],
                        predict({"evidence": r["methods"][m], "local": []}, cfg)[0],
                    )
                    for r in stem["items"]
                ]
                return {
                    "weighted": mean(v["weighted"] for v in values),
                    "exact": mean(v["error"] == "exact" for v in values),
                }

            inputs = [(r["item"]["audio"], None) for r in stem["items"]]
            ctx.add(
                "research-stem-key",
                f"{config_name}/{method}",
                {k: expected["gtzan"][k] for k in ("weighted", "exact")},
                replay,
                inputs,
                quick=False,
            )

    margin = ctx.read(root / "region/locked.json")
    config = {**locked["primary"], "local": False}
    if config["kind"] == "profile":
        config["notes"] = 0.0
    region_root = root / "region/test"
    for path in sorted(region_root.glob("*.json")):
        prior = ctx.read(path)
        item = prior["item"]
        source = region_root / "source" / item["id"] / "source.json"

        def compact_regions(row):
            return {
                f"{m}/{k}": v
                for m in ("global", f"regions_{margin}")
                for k, v in row["scores"][m].items()
            }

        def replay(i=item):
            return compact_regions(evaluate_regions(i, region_root, config, [margin]))

        ctx.add(
            f"research-regional/{item['dataset']}",
            item["id"],
            compact_regions(prior),
            replay,
            [(item["audio"], None), (source, None)],
            quick=False,
        )


def chords(ctx):
    import numpy as np
    from acoustic.analyzer import AudioAnalyzer
    from acoustic.harmony_map import apply_harmony_map
    from research.chord_accuracy import adjusted_reference, markings, metrics
    from research.chord_tuning import evaluate as evaluate_fold
    from research.chord_tuning import load_items

    root = ctx.root / "chords"

    def compact(value):
        return {k: value[k] for k in ("root", "majmin", "sevenths", "seg")}

    for name, manifest, backend, steps in (
        ("guitar-auto4", "guitarset-supplied-test-manifest.json", "auto", 4),
        ("guitar-dsp4", "guitarset-manifest.json", "dsp", 4),
        ("slakh-dsp2", "slakh-full-test-manifest.json", "dsp", 2),
        ("slakh-dsp4", "slakh-full-test-manifest.json", "dsp", 4),
        ("slakh-auto4", "slakh-full-test-manifest.json", "auto", 4),
    ):
        prior = indexed(ctx.read(root / "review-fixes/final" / name / "rows.json"))
        items = [i for i in ctx.read(root / manifest) if i["split"] == "test"]

        for item in items:
            source = root / "review-fixes/final" / name / item["id"] / "source.json"
            inputs = [
                (item["audio"], item["audio_sha256"]),
                (item["annotation"], item["annotation_sha256"]),
                (source, None),
            ]
            inputs.extend(
                (path, item.get("stem_sha256", {}).get(stem))
                for stem, path in item.get("stems", {}).items()
            )

            def evaluate(i=item, b=backend, s=steps, n=name):
                doc = AudioAnalyzer().analyze(
                    moved(i["audio"]),
                    ctx.output / n / i["id"],
                    backend=b,
                    steps_per_beat=s,
                    stems={k: moved(v) for k, v in i.get("stems", {}).items()} or None,
                )
                if (
                    doc["mix_sha256"] != i["audio_sha256"]
                    or doc["steps_per_beat"] != s
                    or doc["requested_backend"] != b
                ):
                    raise ValueError("Raw chord replay changed input identity or clock")
                if ctx.inject:
                    apply_harmony_map(doc)
                if b == "auto" and doc["note_model_status"] != "ready":
                    raise ValueError("Auto benchmark lost model readiness")
                ref = adjusted_reference(i["reference"], doc["duration_seconds"])
                return compact(metrics(ref, markings(doc)))

            ctx.add(name, item["id"], compact(prior[item["id"]]["candidate"]), evaluate, inputs)

    # The independent-review composition-disjoint folds validate the frozen
    # refitting procedure, not the distributed product coefficients. Do not refit.
    for group in (1, 2, 3):
        fold = root / "review" / f"unseen-progression-{group}"
        selected = ctx.read(fold / "selection.json")
        weights = np.asarray(ctx.read(fold / "weights.json"))
        for backend, manifest, cache in (
            ("auto", "auto.json", "guitar-supplied-cache"),
            ("dsp", "fold.json", "guitar-cache-final"),
        ):
            manifest_path = fold / manifest
            rows = [i for i in ctx.read(manifest_path) if i["split"] == "test"]
            prior = indexed(
                ctx.read(root / "review-fixes/final" / fold.name / f"{backend}-rows.json")
            )
            inputs = []
            for row in rows:
                inputs.extend(
                    [
                        (row["audio"], row["audio_sha256"]),
                        (row["annotation"], row["annotation_sha256"]),
                        (root / cache / row["id"] / "cached.json", None),
                        (root / cache / row["id"] / "features.npz", None),
                    ]
                )

            @lru_cache(maxsize=1)
            def replay(
                path=manifest_path,
                folder=root / cache,
                config=selected,
                w=weights,
                files=tuple(inputs),
            ):
                for path_, expected in files:
                    ctx.file(path_, expected)
                return indexed(evaluate_fold(load_items(path, folder, "test"), config, w))

            for row in rows:
                ctx.add(
                    f"progression-{group}/{backend}",
                    row["id"],
                    compact(prior[row["id"]]["candidate"]),
                    lambda i=row["id"], r=replay: compact(r()[i]["candidate"]),
                    inputs=(),
                    quick=False,
                )

            # Inventory must contain all fold data even though runtime checks it once per fold.
            for path, expected in inputs:
                ctx.file(path, expected)


def tab_strings(ctx):
    from acoustic.analyzer import AudioAnalyzer
    from research.tab_strings import Weights, studio_result

    root = ctx.root / "tab-strings"
    items = ctx.read(root / "independent/manifest.json")
    mic_manifest = root / "independent/manifest-micamp.json"
    ctx.file(mic_manifest, "4ba2b8d472a0960df8bd3de38555f5ccdaa50410d0b02ec5e6e55210d9a9edb0")
    microphone = ctx.read(mic_manifest)
    raw_probes = {
        min(
            (i for i in items if i["cohort"] == cohort),
            key=lambda i: (max(n["end"] for n in i["reference"]), i["id"]),
        )["id"]
        for cohort in ("techs-music", "techs-mirror")
    }
    for steps, folder, cohort_items in (
        (4, "grid4", items),
        (2, "eg-grid2", items),
        (4, "micamp-grid4", microphone),
    ):
        prior = indexed(ctx.read(root / "independent" / folder / "per-item.json"))
        for i in cohort_items:
            if steps == 2 and i["cohort"] != "egset12":
                continue
            source = (
                root / "review/eg-run" / f"grid{steps}" / i["piece"] / "source.json"
                if i["cohort"] == "egset12"
                else root / "independent" / folder / "sources" / i["id"] / "source.json"
            )

            def compact(row):
                result = {}
                for profile, s in row.items():
                    for k in ("conditional_exact", "tab_f1", "tab_interval_f1", "pitch_f1"):
                        result[f"{profile}/{k}"] = s[k]
                    for k in ("fret_mae",):
                        result[f"{profile}/negative_{k}"] = -s[k] if s[k] is not None else None
                    p = s["physical"]
                    result[f"{profile}/violations"] = -sum(
                        p[k]
                        for k in (
                            "collisions",
                            "stretch",
                            "fingers",
                            "fret_limit",
                            "held_violations",
                        )
                    )
                return result

            def evaluate(item=i, path=source, raw=False):
                if raw:
                    audio = moved(item["source"])
                    doc = AudioAnalyzer().analyze(
                        audio,
                        ctx.output / "sources" / item["id"],
                        steps_per_beat=4,
                        stems={"guitar": audio},
                    )
                    if not any("guitar_string_evidence" in p for p in doc["phrases"]):
                        raise ValueError("TAB model evidence unavailable")
                else:
                    doc = load(path)
                if doc["mix_sha256"] != item["source_sha256"]:
                    raise ValueError("Frozen TAB source does not match audio")
                rows = {}
                for name in ("band-live", "six-piece"):
                    profile = load(Path("profiles") / f"{name}.json")
                    score, _ = studio_result(
                        doc, item["reference"], profile, None if ctx.inject else Weights()
                    )
                    rows[name] = score
                return compact(rows)

            expected = compact({p: prior[i["id"]][p]["final"] for p in ("band-live", "six-piece")})
            inputs = [
                *note_inputs(i),
                (source, None),
                (ctx.assets / "models/basic-pitch/nmp.onnx", None),
                (ctx.assets / "models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx", None),
            ]
            ctx.add(
                f"{folder}/{i['cohort']}",
                i["id"],
                expected,
                evaluate,
                inputs,
            )
            if steps == 4 and i["id"] in raw_probes:
                ctx.add(
                    f"raw/{i['cohort']}", i["id"], expected, lambda f=evaluate: f(raw=True), inputs
                )


def synth_duration(ctx):
    from research.synth_duration import analyze_frozen, spans, stage_trace

    root = ctx.root / "score-loss/round2"
    items = ctx.read(root / "manifests/test.json")
    for i in items:
        if not 80 <= i["program"] <= 95:
            continue
        path = root / "test-source" / i["id"] / "analysis/source.json"
        prior = ctx.read(ctx.root / "synth-duration/product-test" / i["id"] / "metrics.json")

        def compact(rows):
            result = {}
            for name, stages in rows.items():
                for stage in ("raw", "guide_midi"):
                    for key in ("onset_f1", "offset_f1", "sustain_iou", "duration_mae"):
                        v = stages[stage][key]
                        result[f"{name}/{stage}/{key}"] = (
                            -v if key == "duration_mae" and v is not None else v
                        )
            return result

        def evaluate(item=i, p=path):
            original = load(moved(p))
            doc = (
                original
                if ctx.inject
                else analyze_frozen(remapped(item), original, basic_model())
            )
            dest = ctx.output / item["id"]
            dest.mkdir()
            rows = {}
            for name in ("band-live", "six-piece"):
                profile = load(Path("profiles") / f"{name}.json")
                rows[name] = stage_trace(
                    doc, profile, spans(item["reference"]), dest / f"{name}.mid"
                )
            return compact(rows)

        expected = compact({p: r["candidate"] for p, r in prior["profiles"].items()})
        family = "lead" if i["program"] < 88 else "pad"
        ctx.add(
            family,
            i["id"],
            expected,
            evaluate,
            [*note_inputs(i), (path, None), (ctx.assets / "models/basic-pitch/nmp.onnx", None)],
        )
