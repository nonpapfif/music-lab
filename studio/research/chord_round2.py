"""Tune note-aware chord decoding on fixed groups; evaluate only frozen settings."""

import argparse
import copy
import hashlib
import json
import warnings
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from acoustic.chord_estimation import ChordSettings
from acoustic.chord_refinement import (
    NoteSettings,
    apply_refined_path,
    decode_with_notes,
    learned_scores,
)
from acoustic.features import Audio
from research.chord_accuracy import METRICS, Record, markings, metrics, mir_eval, write
from research.chord_tuning import Item, evaluate, fit_model, frame_votes, load_items, tune

PRIMARY = ("majmin", "sevenths")


def settings(record: Record) -> NoteSettings:
    values = dict(record)
    values["base"] = ChordSettings(**values["base"])
    values["extensions"] = tuple(values.get("extensions", []))
    return NoteSettings(**values)


def prepare(items: list[Item], weights: Audio, note_weights: Audio) -> list[tuple[Audio, Audio]]:
    return [learned_scores(item.features, weights, note_weights) for item in items]


def estimate(item: Item, config: NoteSettings, scores: tuple[Audio, Audio]) -> list[list]:
    source = copy.deepcopy(item.cache["source"])
    if not item.features["note_chroma"].any():
        source["ensemble_chord_candidates"] = item.cache["product"]["marks"]
        return markings(source)
    path = decode_with_notes(source, item.features, config, *scores)
    apply_refined_path(source, path, item.features, config)
    return markings(source)


def exact_rows(
    items: list[Item], config: NoteSettings, scores: list[tuple[Audio, Audio]]
) -> list[Record]:
    rows = []
    for item, logits in zip(items, scores):
        prediction = estimate(item, config, logits)
        rows.append(
            {
                "id": item.record["id"],
                "group": item.record["group"],
                "role": item.record["role"],
                "candidate": metrics(item.cache["reference"], prediction),
                "master": item.cache["product"]["metrics"],
                "legacy": item.cache["master"],
                "estimate": prediction,
            }
        )
    return rows


def objective(rows: list[Record], keys: tuple[str, ...] = PRIMARY) -> float:
    return float(
        np.mean(
            [
                np.mean([r["candidate"][key] for r in rows if r["candidate"][key] is not None])
                for key in keys
            ]
        )
    )


def dataset_group(record: Record) -> str:
    if record["id"].startswith("aam-"):
        return "aam"
    return "guitar" if record["role"] in ("comp", "solo") else "slakh"


def dataset_weight(group: str) -> float:
    # Single/mix selection emphasizes human guitar labels while retaining
    # independent symbolic band evidence. Multi-only selection is 50/50.
    return 2.0 if group == "guitar" else 1.0


def compare(rows: list[Record], baseline: str = "master") -> Record:
    rng = np.random.default_rng(20261203)
    result = {}
    keys: tuple[str, ...] = METRICS
    if rows and all(r["id"].startswith("aam-") for r in rows):
        keys = ("root", "majmin", "seg", "overseg", "underseg")
    elif rows and all(r["id"].startswith("Track") for r in rows):
        keys = tuple(k for k in METRICS if k not in ("majmin_inv", "sevenths_inv"))
    for key in keys:
        valid = [
            r for r in rows if r[baseline][key] is not None and r["candidate"][key] is not None
        ]
        if not valid:
            continue
        base = np.array([r[baseline][key] for r in valid])
        candidate = np.array([r["candidate"][key] for r in valid])
        delta = candidate - base
        groups = sorted({r["group"] for r in valid})
        blocks = [delta[[r["group"] == group for r in valid]] for group in groups]
        samples = rng.integers(len(blocks), size=(5000, len(blocks)))
        sums = np.array([b.sum() for b in blocks])
        counts = np.array([len(b) for b in blocks])
        draws = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
        result[key] = {
            "n": len(valid),
            "groups": len(groups),
            "master_mean": float(base.mean()),
            "master_sd": float(base.std()),
            "candidate_mean": float(candidate.mean()),
            "candidate_sd": float(candidate.std()),
            "delta": float(delta.mean()),
            "paired_group_ci": np.quantile(draws, [0.025, 0.975]).tolist(),
            "wins": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()),
        }
    return result


def quick(
    items: list[Item], config: NoteSettings, scores: list[tuple[Audio, Audio]], *, multi: bool
) -> float:
    votes = np.array(
        [
            frame_votes(i, decode_with_notes(i.cache["source"], i.features, config, *logits))
            for i, logits in zip(items, scores)
        ]
    )
    if multi:
        groups = np.array([dataset_group(i.record) for i in items])
        values, weights = [], []
        for group in sorted(set(groups)):
            subset = votes[groups == group]
            values.append(
                np.nanmean(subset[:, 0]) if group == "aam" else np.nanmean(subset, axis=0).mean()
            )
            weights.append(dataset_weight(group))
        return float(np.average(values, weights=weights))
    return float(np.nanmean(votes, axis=0).mean())


EXTENSIONS = {"6": 9, "m6": 9, "9": 2, "m9": 2, "maj9": 2, "add9": 2, "7sus4": 10}
EXT_LABELS = {
    "maj6": "6",
    "min6": "m6",
    "9": "9",
    "min9": "m9",
    "maj9": "maj9",
    "maj(9)": "add9",
    "sus4(b7)": "7sus4",
}


def extension_precision(items: list[Item], rows: list[Record]) -> Record:
    durations = dict.fromkeys(EXTENSIONS, 0.0)
    correct = dict.fromkeys(EXTENSIONS, 0.0)
    for item, row in zip(items, rows):
        for a, b, label in row["estimate"]:
            name = EXT_LABELS.get(label.partition(":")[2].split("/")[0])
            if name is None:
                continue
            root, _, _ = mir_eval.chord.encode(label, False)
            extension = (root + EXTENSIONS[name]) % 12
            durations[name] += b - a
            for start, end, ref in item.cache["reference"]:
                overlap = max(0, min(b, end) - max(a, start))
                if not overlap:
                    continue
                r, pcs, _ = mir_eval.chord.encode(ref, True)
                if r == root and pcs[(extension - r) % 12] == 1:
                    correct[name] += overlap
    return {
        k: {
            "seconds": durations[k],
            "correct_seconds": correct[k],
            "precision": correct[k] / durations[k] if durations[k] else None,
            "eligible": durations[k] >= 30 and correct[k] >= 0.7 * durations[k],
        }
        for k in EXTENSIONS
    }


def search_extensions(
    items: list[Item], config: NoteSettings, weights: Audio, note_weights: Audio
) -> tuple[NoteSettings, Record]:
    """Tune extension support independently of the seventh downgrade threshold."""
    logits = prepare(items, weights, note_weights)
    labeled = [(i, s) for i, s in zip(items, logits) if dataset_group(i.record) != "aam"]
    labels, label_logits = [i for i, _ in labeled], [s for _, s in labeled]

    def precision(candidate: NoteSettings) -> Record:
        rows = [{"estimate": estimate(i, candidate, s)} for i, s in zip(labels, label_logits)]
        return extension_precision(labels, rows)

    def score(rows: list[Record]) -> float:
        groups = sorted({dataset_group(r) for r in rows})
        return float(
            np.average(
                [
                    objective(
                        [r for r in rows if dataset_group(r) == g],
                        ("majmin",) if g == "aam" else PRIMARY,
                    )
                    for g in groups
                ],
                weights=[dataset_weight(g) for g in groups],
            )
        )

    selected = config
    original_rows = exact_rows(items, config, logits)
    original = best = score(original_rows)
    comp = [r for r in original_rows if r["role"] == "comp"]
    history = []
    for mass in (0.10, 0.14, 0.18):
        for cells in (0.65, 0.85):
            broad = replace(
                config, extensions=tuple(EXTENSIONS), extension_mass=mass, extension_cells=cells
            )
            measured = precision(broad)
            eligible = tuple(name for name, row in measured.items() if row["eligible"])
            trial: Record = {
                "mass": mass,
                "cells": cells,
                "precision": measured,
                "eligible": eligible,
            }
            if eligible:
                candidate = replace(broad, extensions=eligible)
                actual = precision(candidate)
                trial["selected_precision"] = actual
                if all(actual[k]["eligible"] for k in eligible):
                    rows = exact_rows(items, candidate, logits)
                    current_score = score(rows)
                    trial["score"] = current_score
                    new_comp = [r for r in rows if r["role"] == "comp"]
                    if current_score > best + 1e-6 and (
                        not comp or objective(new_comp) >= objective(comp) - 0.001
                    ):
                        selected, best = candidate, current_score
            history.append(trial)
    return selected, {
        "initial_score": original,
        "selected_score": best,
        "trials": history,
        "selection": asdict(selected),
    }


def select(
    items: list[Item],
    initial: NoteSettings,
    weights: Audio,
    note_weights: Audio,
    guard: list[Item],
    *,
    multi: bool = False,
) -> tuple[NoteSettings, Record]:
    """Sequential stage searches; retain settings only on tune improvements."""
    logits = prepare(items, weights, note_weights)
    guard_logits = prepare(guard, weights, note_weights)
    current = initial
    history: Record = {}
    keys = PRIMARY
    # Full ScoreMarkings scoring, not frame votes, selects each stage finalist.
    current_rows = exact_rows(items, current, logits)

    def score_rows(rows: list[Record]) -> float:
        if multi:
            # AAM has only triad labels. Weight the human guitar cohort
            # separately so more performances do not silently change priorities.
            groups = sorted({dataset_group(r) for r in rows})
            values = [
                objective(
                    [r for r in rows if dataset_group(r) == group],
                    ("majmin",) if group == "aam" else PRIMARY,
                )
                for group in groups
            ]
            return float(np.average(values, weights=[dataset_weight(group) for group in groups]))
        return objective(rows, keys)

    def stage(name: str, configs: list[NoteSettings], *, fast: bool = True) -> None:
        nonlocal current, current_rows
        candidates = configs
        if fast:
            candidates = sorted(
                configs, key=lambda c: quick(items, c, logits, multi=multi), reverse=True
            )[:12]
        trial_rows = []
        starting_score = score_rows(current_rows)
        best = starting_score
        for config in candidates:
            rows = exact_rows(items, config, logits)
            score = score_rows(rows)
            comp = [r for r in rows if r["role"] == "comp"]
            old_comp = [r for r in current_rows if r["role"] == "comp"]
            eligible = not comp or objective(comp) >= objective(old_comp) - 0.001
            if config.recurrence and guard:
                with_repeat = exact_rows(guard, config, guard_logits)
                without = exact_rows(guard, replace(config, recurrence=0), guard_logits)
                for subset in (False, True):
                    a = [r for r in with_repeat if r["id"].startswith("aam-") == subset]
                    b = [r for r in without if r["id"].startswith("aam-") == subset]
                    if a and any(
                        objective(a, (metric,)) < objective(b, (metric,))
                        for metric in (("majmin",) if subset else PRIMARY)
                    ):
                        eligible = False
            elif config.recurrence:
                # Independent tune-condition transfer has not been established.
                eligible = False
            trial_rows.append({"settings": asdict(config), "score": score, "eligible": eligible})
            if eligible and score > best + 1e-6:
                best, current, current_rows = score, config, rows
        history[name] = {
            "initial_score": starting_score,
            "selected_score": best,
            "settings": asdict(current),
            "trials": trial_rows,
        }
        print(name, starting_score, best, asdict(current), flush=True)

    stage(
        "A_notes",
        [
            replace(
                current,
                note_blend=blend,
                bass_blend=low,
                note_model=model,
                model_weight=weight,
                base=replace(current.base, bass_weight=bass_weight),
            )
            for blend in (0.0, 0.35, 0.8, 1.5)
            for low in (0.0, 0.7)
            for model in (False, True)
            for weight in (0.01, 0.05, 0.12)
            for bass_weight in (current.base.bass_weight, 0.12)
        ],
    )
    stage(
        "B_clock",
        [
            replace(
                current,
                base=replace(current.base, switch_cost=switch),
                bar_discount=bar,
                beat_discount=beat,
                bar_pool=pool,
                regional_key=regional,
            )
            for switch in (0.08, 0.16, 0.28, 0.48, 0.8)
            for bar, beat in ((1.0, 1.0), (0.3, 0.65), (0.6, 0.8))
            for pool in (0.0, 0.4, 1.0)
            for regional in (False, True)
        ],
    )
    stage("B_recurrence", [replace(current, recurrence=x) for x in (0.25, 0.5, 1.0)], fast=False)
    if all(
        history[k]["selected_score"] <= history[k]["initial_score"] + 1e-6
        for k in ("A_notes", "B_clock", "B_recurrence")
    ):
        history["stopped"] = "Neither stage A nor stage B improved tuning scores."
        return current, history
    stage(
        "C_seventh",
        [
            replace(current, seventh_mass=mass, seventh_cells=cells)
            for mass in (0.07, 0.11, 0.16, 0.21)
            for cells in (0.45, 0.65, 0.85)
        ],
        fast=False,
    )
    # Extension precision is a separate predeclared eligibility gate, not an
    # optimization objective. Require enough actual printed material.
    broad = replace(
        current, seventh_mass=current.seventh_mass or 0.11, extensions=tuple(EXTENSIONS)
    )
    labeled = [(i, scores) for i, scores in zip(items, logits) if dataset_group(i.record) != "aam"]
    extension_items = [i for i, _ in labeled]
    extension_logits = [scores for _, scores in labeled]
    precision = extension_precision(
        extension_items, exact_rows(extension_items, broad, extension_logits)
    )
    eligible = tuple(k for k, r in precision.items() if r["eligible"])
    history["extension_precision"] = precision
    if eligible:
        chosen = replace(broad, extensions=eligible)
        actual = extension_precision(
            extension_items, exact_rows(extension_items, chosen, extension_logits)
        )
        history["selected_extension_precision"] = actual
        if all(actual[k]["eligible"] for k in eligible):
            stage("C_extensions", [chosen], fast=False)
    # Only GuitarSet has inversion annotations in these tuning datasets.
    guitar = [
        (i, scores) for i, scores in zip(items, logits) if dataset_group(i.record) == "guitar"
    ]
    if guitar:
        slash = replace(current, slash=True)
        slash_rows = exact_rows([i for i, _ in guitar], slash, [s for _, s in guitar])
        baseline = [r for r in current_rows if dataset_group(r) == "guitar"]
        before, after = objective(baseline, ("majmin_inv",)), objective(slash_rows, ("majmin_inv",))
        if after > before and all(
            a["candidate"]["majmin"] == b["candidate"]["majmin"]
            for a, b in zip(slash_rows, baseline)
        ):
            current = slash
        history["slash"] = {"before": before, "after": after, "selected": current.slash}
    else:
        history["slash"] = {"selected": False, "reason": "No inversion labels in the tune groups"}
    return current, history


def read_items(manifest: Path, cache: Path, split: str) -> list[Item]:
    return load_items(manifest, cache, split)


def guitar_fold(items: list[Item], group: str, *, test: bool) -> list[Item]:
    return [i for i in items if i.record["group"].endswith(group) == test]


def fit_fold(
    train_dsp: list[Item],
    tune_dsp: list[Item],
    train_auto: list[Item],
    output: Path,
) -> tuple[Record, Audio, Audio, Audio]:
    # Round one's refit used DSP training/tuning even for the supplied-auto test.
    receipt = {
        "baseline_train": [i.record["id"] for i in train_dsp],
        "baseline_tune": [i.record["id"] for i in tune_dsp],
        "candidate_train": [i.record["id"] for i in train_auto],
        "baseline_tune_steps": tune_dsp[0].cache["source"]["steps_per_beat"],
    }
    receipt_file = output / "fit-receipt.json"
    if receipt_file.is_file():
        if json.loads(receipt_file.read_text()) != receipt:
            raise ValueError("Existing fold fit uses different recordings or grid")
        return (
            json.loads((output / "baseline.json").read_text()),
            np.asarray(json.loads((output / "baseline-weights.json").read_text())),
            np.asarray(json.loads((output / "weights.json").read_text())),
            np.asarray(json.loads((output / "note-weights.json").read_text())),
        )
    baseline_weights = fit_model(train_dsp)
    baseline = tune(tune_dsp, baseline_weights)[0]
    write(output / "baseline-weights.json", baseline_weights.tolist())
    write(output / "baseline.json", baseline)
    weights = fit_model(train_auto)
    note_weights = fit_model(train_auto, notes=True)
    write(output / "weights.json", weights.tolist())
    write(output / "note-weights.json", note_weights.tolist())
    write(receipt_file, receipt)
    return baseline, baseline_weights, weights, note_weights


def train_fold(
    train_dsp: list[Item],
    tune_dsp: list[Item],
    train_auto: list[Item],
    tune_auto: list[Item],
    guard: list[Item],
    output: Path,
    product_groups: list[Item] | None = None,
) -> None:
    baseline, baseline_weights, weights, note_weights = fit_fold(
        train_dsp, tune_dsp, train_auto, output
    )
    config, history = select(
        tune_auto + (product_groups or []),
        NoteSettings(
            base=ChordSettings(**baseline["settings"]), model_weight=baseline["model_weight"]
        ),
        weights,
        note_weights,
        guard,
        multi=bool(product_groups),
    )
    write(output / "selection.json", asdict(config))
    tuned = exact_rows(tune_auto, config, prepare(tune_auto, weights, note_weights))
    for row, baseline_row in zip(tuned, evaluate(tune_auto, baseline, baseline_weights)):
        row["round1"] = baseline_row["candidate"]
    history["paired_tune"] = compare(tuned, "round1")
    report_rows(output / "tune-results", tuned, ("round1", "master"))
    write(output / "tuning.json", history)


def load_selection(folder: Path) -> tuple[NoteSettings, Audio, Audio]:
    return (
        settings(json.loads((folder / "selection.json").read_text())),
        np.asarray(json.loads((folder / "weights.json").read_text())),
        np.asarray(json.loads((folder / "note-weights.json").read_text())),
    )


def report_rows(folder: Path, rows: list[Record], baselines: tuple[str, ...]) -> None:
    write(folder / "rows.json", rows)
    for baseline in baselines:
        for role in ("all", *sorted({r["role"] for r in rows})):
            subset = rows if role == "all" else [r for r in rows if r["role"] == role]
            write(folder / f"{baseline}-{role}.json", compare(subset, baseline))


def verify_frozen(experiment: Path) -> None:
    for line in (experiment / "FROZEN.sha256").read_text().splitlines():
        expected, filename = line.split("  ", 1)
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen hash mismatch: {filename}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--action", choices=("fit", "tune", "extensions", "test"), required=True)
    parser.add_argument("--fold", choices=("1", "2", "3", "product", "multi", "all"), default="all")
    parser.add_argument(
        "--results", type=Path, help="Separate result directory for an audit replay"
    )
    args = parser.parse_args()
    e = args.experiment
    cache = e / "rebuilt-cache"
    output = e / "round2-selection"
    auto = e / "guitarset-auto-manifest.json"
    dsp = e.parent / "chords/guitarset-manifest.json"
    folds = (
        ("1", "2", "3", "product")
        if args.fold == "all"
        else (() if args.fold == "multi" else (args.fold,))
    )
    result_root = args.results or e / "round2-test"
    multi_requested = args.fold in ("multi", "all")
    warnings.filterwarnings("ignore", message="No reference chords were comparable")
    if args.action == "extensions":
        if (e / "FROZEN.sha256").exists():
            raise ValueError("The round is frozen; do not reselect extensions")
        groups = (*folds, "multi") if multi_requested else folds
        for group in groups:
            folder = output / group
            if (folder / "extension-search.json").exists():
                raise ValueError(f"Extension search already completed for {group}")
            config, weights, note_weights = load_selection(folder)
            history = json.loads((folder / "tuning.json").read_text())
            if history.get("stopped"):
                write(folder / "extension-search.json", {"skipped": history["stopped"]})
                continue
            if group in ("multi", "product"):
                items = read_items(e / "slakh-auto4-tune.json", cache / "slakh-auto4", "tune")
                if group == "multi":
                    items += read_items(e / "aam-tune-manifest.json", cache / "aam-auto", "tune")
                else:
                    items += read_items(e / "aam-tune-dsp-manifest.json", cache / "aam-dsp", "tune")
                    items += read_items(e / "guitar-auto4.json", cache / "guitar-auto4", "tune")
            else:
                items = guitar_fold(
                    read_items(auto, cache / "guitar-auto", "tune"), group, test=False
                )
            selected, result = search_extensions(items, config, weights, note_weights)
            write(folder / "selection-before-extension-search.json", asdict(config))
            write(folder / "selection.json", asdict(selected))
            write(folder / "extension-search.json", result)
            print(
                group,
                result["initial_score"],
                result["selected_score"],
                selected.extensions,
                flush=True,
            )
        return
    if args.action in ("fit", "tune"):
        if (e / "FROZEN.sha256").exists():
            raise ValueError("The round is frozen; do not reselect settings")
        guard = []
        if args.action == "tune":
            for manifest, name in (
                (e / "slakh-auto4-tune.json", "slakh-auto4"),
                (e / "aam-tune-manifest.json", "aam-auto"),
            ):
                guard.extend(read_items(manifest, cache / name, "tune"))
        sets = [
            read_items(manifest, cache / name, split)
            for manifest, name in ((dsp, "guitar-dsp"), (auto, "guitar-auto"))
            for split in ("train", "tune")
        ]
        for group in folds:
            parts = (
                list(sets)
                if group == "product"
                else [guitar_fold(i, group, test=False) for i in sets]
            )
            if group == "product":
                parts[1] = read_items(e / "guitar-dsp4.json", cache / "guitar-dsp4", "tune")
                parts[3] = read_items(e / "guitar-auto4.json", cache / "guitar-auto4", "tune")
            if args.action == "fit":
                fit_fold(parts[0], parts[1], parts[2], output / group)
                continue
            product_groups = None
            if group == "product":
                product_groups = [
                    i for i in guard if not i.record["id"].startswith("aam-")
                ] + read_items(e / "aam-tune-dsp-manifest.json", cache / "aam-dsp", "tune")
            train_fold(
                parts[0], parts[1], parts[2], parts[3], guard, output / group, product_groups
            )
        if (
            args.action == "tune"
            and multi_requested
            and (
                sum(i.record["id"].startswith("aam-") for i in guard) == 24
                and sum(not i.record["id"].startswith("aam-") for i in guard) == 12
            )
        ):
            config, weights, note_weights = load_selection(output / "product")
            config, history = select(
                guard,
                NoteSettings(
                    base=ChordSettings(bass_weight=0.08, key_weight=0.12, switch_cost=0.08),
                    model_weight=0.02,
                ),
                weights,
                note_weights,
                guard,
                multi=True,
            )
            write(output / "multi" / "selection.json", asdict(config))
            write(output / "multi" / "tuning.json", history)
            write(output / "multi" / "weights.json", weights.tolist())
            write(output / "multi" / "note-weights.json", note_weights.tolist())
        return
    # Test command checks the exact frozen configuration before accessing results.
    verify_frozen(e)
    pooled: dict[str, list[Record]] = {"auto": [], "dsp": []}
    for group in folds:
        folder = output / group
        config, weights, note_weights = load_selection(folder)
        baseline = json.loads((folder / "baseline.json").read_text())
        w = np.asarray(json.loads((folder / "baseline-weights.json").read_text()))
        for backend, manifest in (("auto", auto), ("dsp", dsp)):
            name = f"guitar-{backend}" + ("4" if group == "product" else "")
            items = read_items(manifest, cache / name, "test")
            if group != "product":
                items = guitar_fold(items, group, test=True)
            logits = prepare(items, weights, note_weights)
            rows = exact_rows(items, config, logits)
            without_slash = exact_rows(items, replace(config, slash=False), logits)
            for row, no_slash in zip(rows, without_slash):
                row["no_slash"] = no_slash["candidate"]
            baselines = evaluate(items, baseline, w)
            for row, base in zip(rows, baselines):
                row["round1"] = base["candidate"]
            report_rows(result_root / group / backend, rows, ("round1", "master", "no_slash"))
            if group != "product":
                pooled[backend].extend(rows)
    for backend, rows in pooled.items():
        if rows:
            report_rows(result_root / "pooled" / backend, rows, ("round1", "master", "no_slash"))

    if multi_requested and (output / "multi" / "selection.json").exists():
        config, weights, note_weights = load_selection(output / "multi")
        for name, manifest in (
            ("slakh-auto4", e / "slakh-test-auto-manifest.json"),
            ("slakh-dsp4", e.parent / "chords/slakh-full-test-manifest.json"),
            ("slakh-dsp", e.parent / "chords/slakh-full-test-manifest.json"),
            ("aam-auto", e / "aam-test-manifest.json"),
            ("aam-dsp", e / "aam-test-dsp-manifest.json"),
        ):
            items = read_items(manifest, cache / name, "test")
            selected, spectral, note_model = (
                load_selection(output / "product")
                if name == "aam-dsp"
                else (config, weights, note_weights)
            )
            rows = exact_rows(items, selected, prepare(items, spectral, note_model))
            report_rows(result_root / name, rows, ("master", "legacy"))


if __name__ == "__main__":
    main()
