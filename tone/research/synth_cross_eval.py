"""Inverse tone matching against frozen Slakh and independent synth references."""

import argparse
import concurrent.futures
import fcntl
import json
import shutil
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np

from minifreak_lab._file_hash import sha
from minifreak_lab.match_features import distance, read_wav
from minifreak_lab.match_midi import read_midi
from minifreak_lab.match_refine import (
    OBJECTIVES,
    Objective,
    PerceptualMetric,
    refine,
    usable_features,
)
from minifreak_lab.match_render import (
    EffectSlot,
    MiniFreakRenderer,
    OscillatorEngine,
    OscillatorSlot,
    PatchInspection,
    RawParameter,
    RenderConfig,
    write_raw_wav,
)
from minifreak_lab.matcher import (
    CachedRender,
    Candidate,
    RenderCache,
    _evaluate,
    _factory_candidates,
)
from minifreak_lab.presets import digest
from research.synth_search_data import RATE, dump
from research.synth_search_eval import (
    BOOTSTRAP_COUNT,
    BOOTSTRAP_SEED,
    SEARCH_CODE,
    independent_measure,
    paired,
)

METRICS = ("clean_balanced", "clean_baseline", "separated_balanced", "separated_baseline")


def configure_bank(root: Path, prior: Path) -> None:
    sources = _factory_candidates((), None)
    renderer = MiniFreakRenderer()
    dump(
        root / "bank-config.json",
        {
            "factory_paths": [{"path": str(p), "sha256": sha(p)} for p in sources],
            "plugin": renderer.plugin_identity,
            "cached_factory_root": str(prior),
            "cached_dataset_sha256": sha(prior / "dataset.json"),
            "selection_sha256": sha(root / "selection.json"),
        },
    )


def decode_inspection(row: dict[str, Any]) -> PatchInspection:
    def parameter(value: dict[str, Any] | None) -> RawParameter | None:
        return None if value is None else RawParameter(**value)

    oscillators = []
    for slot in row["oscillators"]:
        oscillators.append(
            OscillatorSlot(
                slot=slot["slot"],
                type_key=slot["type_key"],
                engine=OscillatorEngine(**slot["engine"]),
                engines=tuple(OscillatorEngine(**v) for v in slot["engines"]),
                coarse=RawParameter(**slot["coarse"]),
                fine=RawParameter(**slot["fine"]),
                level=RawParameter(**slot["level"]),
                coarse_values=tuple(tuple(v) for v in slot["coarse_values"]),
                fine_values=tuple(tuple(v) for v in slot["fine_values"]),
                knobs=tuple(RawParameter(**v) for v in slot["knobs"]),
                path_active=slot["path_active"],
            )
        )
    effects = tuple(
        EffectSlot(
            slot["slot"],
            slot["enabled"],
            slot["algorithm"],
            slot["mode"],
            slot["routing"],
            parameter(slot["wet"]),
            parameter(slot["time"]),
        )
        for slot in row["fx_slots"]
    )
    return PatchInspection(
        row["name"],
        row["raw_values"],
        {key: RawParameter(**value) for key, value in row["parameters"].items()},
        effects,
        tuple(row["external_input"]),
        tuple(oscillators),
    )


def prior_factory(
    bank: dict[str, Any],
    renderer: MiniFreakRenderer,
    midi_sha: str,
) -> tuple[dict[str, CachedRender], bool]:
    prior = Path(bank["cached_factory_root"])
    receipt = prior / "dataset.json"
    if sha(receipt) != bank["cached_dataset_sha256"]:
        raise ValueError("Prior factory cache identity changed")
    dataset = json.loads(receipt.read_text())
    if dataset["plugin"] != renderer.plugin_identity:
        raise ValueError("Prior serialized factory plugin differs")
    same_performance = (
        dataset["midi_sha256"] == midi_sha
        and abs(dataset["tail_seconds"] - renderer.config.tail_seconds) <= 1e-8
    )
    if dataset["source_paths"] != [r["path"] for r in bank["factory_paths"]]:
        raise ValueError("Prior factory selector does not match default candidate list")
    result = {}
    for folder in sorted(prior.glob("*/item.json")):
        row = json.loads(folder.read_text())
        key = row["source"]
        take = row["takes"].get("factory")
        if not take or "error" in take:
            continue
        source = Path(key)
        wav, preset = folder.parent / "factory.wav", folder.parent / "factory.vstpreset"
        if (
            sha(source) != row["source_sha256"]
            or sha(wav) != take["wav_sha256"]
            or sha(preset) != take["preset_sha256"]
        ):
            raise ValueError("Prior factory artifact changed")
        result[key] = CachedRender(take["preset_sha256"], wav, preset, take["readback"], True, 0.0)
    return result, same_performance


def previous_inspections(root: Path, config_path: Path, plugin: str) -> dict[str, dict[str, Any]]:
    # Native source inspection is MIDI-independent. Reuse verified bank metadata,
    # not prior reference scores or target information.
    reused: dict[str, dict[str, Any]] = {}
    for receipt in sorted((root / "banks").glob("*/bank.json")):
        record = json.loads(receipt.read_text())
        if record["config_sha256"] != sha(config_path) or record["plugin"] != plugin:
            continue
        for row in record["factory_rows"]:
            if row["status"] == "rankable" or row["status"] == "external_input":
                reused.setdefault(row["path"], row)
    return reused


def saved_factory_render(
    folder: Path,
    cache: RenderCache,
    source: Path,
    prior: CachedRender,
) -> tuple[CachedRender, str]:
    # Retain any complete native-source cache work from the initial precompute.
    inputs = {**cache.inputs, "preset_sha256": sha(source), "edits": {}}
    key = digest(json.dumps(inputs, sort_keys=True, allow_nan=False).encode())
    if (cache.root / key[:2] / key / "entry.json").is_file():
        return cache.render(source, {}), "native_serialized_cache"
    # The earlier experiment already created and freshly reopened this exact
    # serialized factory state. A new MIDI needs a fresh plugin render, not
    # another native-to-VST conversion. Exact readback is still mandatory.
    output = folder / "verified-states" / sha(source)
    output.mkdir(parents=True, exist_ok=True)
    receipt, wav = output / "entry.json", output / "raw.wav"
    identity = {
        "factory_sha256": sha(source),
        "preset_sha256": sha(prior.preset),
        "render_inputs": cache.inputs,
        "settings": prior.settings,
    }
    state_key = digest(json.dumps(identity, sort_keys=True, allow_nan=False).encode())
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if record["inputs"] != identity or sha(wav) != record["wav_sha256"]:
            raise ValueError("Verified factory render receipt changed")
        return (
            CachedRender(state_key, wav, prior.preset, prior.settings, True, 0.0),
            "saved_state_cached",
        )
    # An incomplete prior write stays preserved in its own directory.
    if wav.exists():
        return cache.render(source, {}), "native_reload_after_incomplete_saved_state"
    start = time.monotonic()
    take = cache.renderer.render(prior.preset)
    actual = take.raw_readback
    if actual.keys() != prior.settings.keys() or any(
        abs(actual[k] - v) > 0.0002 for k, v in prior.settings.items()
    ):
        return cache.render(source, {}), "native_reload_after_saved_state_mismatch"
    elapsed = time.monotonic() - start
    write_raw_wav(wav, take.audio, take.sample_rate)
    dump(receipt, {"inputs": identity, "wav_sha256": sha(wav), "render_seconds": elapsed})
    return CachedRender(
        state_key, wav, prior.preset, actual, False, elapsed
    ), "saved_state_fresh_reopen"


def render_bank(root: Path, midi: Path, frames: int) -> Path:
    config_path = root / "bank-config.json"
    bank = json.loads(config_path.read_text())
    if sha(root / "selection.json") != bank["selection_sha256"]:
        raise ValueError("Cross-synth selection changed")
    midi_sha = sha(midi)
    phrase = read_midi(midi)
    tail = frames / RATE - phrase.duration_seconds
    if tail <= 0:
        raise ValueError("MIDI must leave a release window")
    config = RenderConfig(tail_seconds=tail)
    renderer = MiniFreakRenderer(midi_path=midi, config=config)
    if renderer.plugin_identity != bank["plugin"]:
        raise ValueError("MiniFreak plugin identity changed")
    folder = root / "banks" / f"{midi_sha}-{frames}"
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "bank.json"
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if receipt.exists():
            record = json.loads(receipt.read_text())
            if (
                record["config_sha256"] != sha(config_path)
                or record["midi_sha256"] != midi_sha
                or record["frames"] != frames
            ):
                raise ValueError("Factory bank identity changed")
            return receipt
        cached, same_performance = prior_factory(bank, renderer, midi_sha)
        inspections = previous_inspections(root, config_path, renderer.plugin_identity)
        cache = RenderCache(root / "cache", renderer, config, midi_sha)
        rows = []
        for item in bank["factory_paths"]:
            source = Path(item["path"])
            if sha(source) != item["sha256"]:
                raise ValueError(f"Frozen factory source changed: {source}")
            row: dict[str, Any] = {**item}
            rows.append(row)
            try:
                reused = inspections.get(str(source))
                if reused is not None and reused["sha256"] != item["sha256"]:
                    raise ValueError("Prior factory inspection source changed")
                if reused is not None and reused["status"] == "external_input":
                    row.update(
                        status="external_input",
                        external_input=reused["external_input"],
                        inspection_reused=True,
                    )
                    continue
                info = (
                    decode_inspection(reused["inspection"])
                    if reused is not None
                    else renderer.inspect(source)
                )
                row["inspection_reused"] = reused is not None
                if info.external_input:
                    row.update(status="external_input", external_input=info.external_input)
                    continue
                prior = cached.get(str(source))
                if prior is None:
                    artifact = cache.render(source, {})
                    method = "native_serialized_reload"
                elif same_performance:
                    artifact, method = prior, "prior_identical_midi"
                else:
                    artifact, method = saved_factory_render(folder, cache, source, prior)
                waveform, rate = read_wav(artifact.wav)
                usable_features(waveform, rate, frames, phrase.note_spans)
                row.update(
                    status="rankable",
                    inspection=asdict(info),
                    cache_key=artifact.key,
                    wav=str(artifact.wav),
                    preset=str(artifact.preset),
                    wav_sha256=sha(artifact.wav),
                    preset_sha256=sha(artifact.preset),
                    settings=artifact.settings,
                    reused_prior_factory=method == "prior_identical_midi",
                    factory_render_method=method,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                row.update(status="unusable", error=str(exc))
        if sum(row["status"] == "rankable" for row in rows) < 3:
            raise ValueError("Insufficient usable factory candidates")
        dump(
            receipt,
            {
                "config_sha256": sha(config_path),
                "midi_sha256": midi_sha,
                "frames": frames,
                "plugin": renderer.plugin_identity,
                "factory_rows": rows,
                "fresh_renders": cache.render_count,
                "saved_state_fresh_renders": sum(
                    row.get("factory_render_method") == "saved_state_fresh_reopen" for row in rows
                ),
                "cache_hits": cache.hits,
                "reused_prior_factory": sum(bool(row.get("reused_prior_factory")) for row in rows),
            },
        )
    return receipt


def precache(root: Path, workers: int, mode: str = "known") -> None:
    selection = json.loads((root / "selection.json").read_text())
    estimated = {}
    if mode == "estimated":
        estimated = {r["id"]: r for r in json.loads((root / "estimated.json").read_text())["items"]}
    unique: dict[tuple[str, int], tuple[Path, int]] = {}
    for item in selection["sources"]:
        midi = root / "cases" / item["id"] / f"{mode}.mid"
        if mode == "known" and item["kind"] == "surge" and not midi.is_file():
            midi = Path(item["source"])
        if mode == "estimated":
            receipt = estimated[item["id"]]
            if "error" in receipt:
                print(item["id"], receipt["error"], flush=True)
                continue
            if sha(midi) != receipt["midi_sha256"]:
                raise ValueError("Frozen estimated performance changed")
        if not midi.is_file():
            raise ValueError("Performance missing")
        frames = int(item["frames"])
        unique.setdefault((sha(midi), frames), (midi, frames))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(render_bank, root, midi, frames) for midi, frames in unique.values()]
        for future in concurrent.futures.as_completed(futures):
            print(future.result(), flush=True)


def evaluate_case(
    root: Path,
    row: dict[str, Any],
    mode: str,
    objective: Objective,
    budget: int,
) -> dict[str, Any]:
    ident = str(row["id"])
    directory = root / "cases" / ident
    out = root / "eval" / mode / ident
    if (out / "result.json").exists():
        result: dict[str, Any] = json.loads((out / "result.json").read_text())
        return result
    out.mkdir(parents=True, exist_ok=False)
    receipt = json.loads((directory / "item.json").read_text())
    midi = directory / f"{mode}.mid"
    if not midi.is_file():
        result = {"id": ident, "kind": row["kind"], "mode": mode, "error": "No estimated MIDI"}
        dump(out / "result.json", result)
        return result
    frames = receipt["frames"]
    reference_path = Path(row["reference"])
    if sha(reference_path) != row["sha256"]:
        raise ValueError("Frozen separated reference changed")
    phrase = read_midi(midi)
    config = RenderConfig(tail_seconds=frames / RATE - phrase.duration_seconds)
    renderer = MiniFreakRenderer(midi_path=midi, config=config)
    cache = RenderCache(root / "cache", renderer, config, sha(midi))
    audio, rate = read_wav(reference_path)
    try:
        reference = usable_features(audio, rate, frames, phrase.note_spans)
    except ValueError as exc:
        result = {"id": ident, "kind": row["kind"], "mode": mode, "error": str(exc)}
        dump(out / "result.json", result)
        return result
    bank_path = render_bank(root, midi, frames)
    bank = json.loads(bank_path.read_text())
    ranked = []
    for item in bank["factory_rows"]:
        if item["status"] != "rankable":
            continue
        wav, preset = Path(item["wav"]), Path(item["preset"])
        if sha(wav) != item["wav_sha256"] or sha(preset) != item["preset_sha256"]:
            raise ValueError("Frozen factory audio or state changed")
        waveform, rate = read_wav(wav)
        features = usable_features(waveform, rate, frames, phrase.note_spans)
        artifact = CachedRender(item["cache_key"], wav, preset, item["settings"], True, 0.0)
        candidate = Candidate(artifact, features, distance(reference, features))
        ranked.append((candidate, decode_inspection(item["inspection"]), item["path"]))
    ranked.sort(key=lambda x: x[0].score["score"])
    baseline, _, source = ranked[0]
    inspection = renderer.inspect(baseline.artifacts.preset)
    revised, edits, search = refine(
        baseline,
        renderer,
        inspection,
        reference,
        budget,
        [info for _, info, _ in ranked],
        lambda e: _evaluate(cache, baseline.artifacts.preset, e, reference),
        objective=objective,
    )
    dump(out / "search.json", search)
    # The isolated target and known-note evaluation clock are used only after the search.
    clean_path = directory / "target.wav"
    if sha(clean_path) != receipt["target_sha256"]:
        raise ValueError("Frozen clean cross-synth target changed")
    known = directory / "known.mid"
    if sha(known) != receipt["known_midi_sha256"]:
        raise ValueError("Known reference MIDI changed")
    eval_spans = read_midi(known).note_spans
    clean_audio, rate = read_wav(clean_path)
    clean = usable_features(clean_audio, rate, frames, eval_spans)
    reference_eval = usable_features(audio, RATE, frames, eval_spans)
    oracle_metric = PerceptualMetric(clean, RATE, eval_spans, "balanced", noisy=False)
    oracle_rows = []
    for candidate, _, path in ranked:
        waveform, rate = read_wav(candidate.artifacts.wav)
        features = usable_features(waveform, rate, frames, eval_spans)
        oracle_rows.append((oracle_metric.score(features), candidate, path))
    oracle_rows.sort(key=lambda entry: entry[0])
    _, oracle, oracle_source = oracle_rows[0]
    dump(
        out / "factory-ranking.json",
        {
            "default_separated": [
                {"source": path, "score": c.score["score"]} for c, _, path in ranked
            ],
            "oracle_clean": [{"source": path, "score": score} for score, _, path in oracle_rows],
            "bank_sha256": sha(bank_path),
            "bank": str(bank_path),
            "factory_count": len(ranked),
        },
    )

    def measured(label: str, candidate: Candidate) -> dict[str, Any]:
        return independent_measure(
            renderer,
            candidate.artifacts.preset,
            candidate.artifacts.settings,
            out,
            label,
            reference_eval,
            clean,
            evaluation_spans=eval_spans,
        )

    for label, candidate in (("A", baseline), ("B", revised), ("F", oracle)):
        shutil.copyfile(candidate.artifacts.preset, out / f"{label}.vstpreset")
    try:
        a = measured("A", baseline)
        f = a if oracle.artifacts.preset == baseline.artifacts.preset else measured("F", oracle)
    except (RuntimeError, OSError, ValueError) as exc:
        result = {"id": ident, "kind": row["kind"], "mode": mode, "error": str(exc)}
        dump(out / "result.json", result)
        return result
    b_error = None
    b = a
    if edits:
        try:
            b = measured("B", revised)
        except (RuntimeError, OSError, ValueError) as exc:
            b_error = str(exc)
    result = {
        "id": ident,
        "kind": row["kind"],
        "mode": mode,
        "snr_db": row["snr_db"],
        "factory_count": len(ranked),
        "cluster": row["cluster"],
        "retrieved": source,
        "oracle": oracle_source,
        "a": a,
        "b": b,
        "f": f,
        "edits": edits,
        "b_error": b_error,
        "search_reason": search["reason"],
        "search_sha256": sha(out / "search.json"),
        "midi_sha256": sha(midi),
        "known_midi_sha256": sha(known),
        "objective": objective,
        "budget": budget,
        "b_preset_sha256": sha(out / "B.vstpreset"),
    }
    dump(out / "result.json", result)
    return result


def cluster_paired(a: Sequence[float], b: Sequence[float], groups: Sequence[str]) -> dict[str, Any]:
    result = paired(a, b)
    if len(groups) != len(a):
        raise ValueError("Expected one source patch cluster per case")
    keys = sorted(set(groups))
    delta = np.asarray(b) - np.asarray(a)
    names = np.asarray(groups)
    sums = np.asarray([float(delta[names == key].sum()) for key in keys])
    counts = np.asarray([int(np.sum(names == key)) for key in keys])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = rng.integers(0, len(keys), size=(BOOTSTRAP_COUNT, len(keys)))
    boot = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    result.update(
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        cluster_count=len(keys),
        bootstrap_unit="source_patch",
    )
    return result


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [r for r in rows if "error" not in r]
    errors = [{k: r[k] for k in ("id", "kind", "error")} for r in rows if "error" in r]
    output: dict[str, Any] = {"count": len(rows), "usable": len(successful), "errors": errors}
    if not successful:
        return output
    clusters = [r["cluster"] for r in successful]
    for label, reference in (("retrieval", "a"), ("best_factory", "f")):
        output[label] = {
            key: cluster_paired(
                [r[reference][key] for r in successful], [r["b"][key] for r in successful], clusters
            )
            for key in METRICS
        }
        ratios = [
            r["b"]["clean_balanced"] / max(r[reference]["clean_balanced"], 1e-12)
            for r in successful
        ]
        output[label]["blind_proxy_ratio"] = cluster_paired([1.0] * len(ratios), ratios, clusters)
    output["changed"] = sum(bool(r["edits"]) and not r["b_error"] for r in successful)
    output["failed_finalists"] = sum(bool(r["b_error"]) for r in successful)
    return output


def evaluate(root: Path, freeze_path: Path, workers: int) -> None:
    output = root / "eval"
    if (output / "summary.json").exists():
        raise FileExistsError("Cross-synth test has already been scored")
    frozen = json.loads(freeze_path.read_text())
    objective = cast(Objective, frozen["objective"])
    budget = int(frozen["budget"])
    if frozen["search_code_sha256"] != sha(SEARCH_CODE) or frozen["weights"] != list(
        OBJECTIVES[objective]
    ):
        raise ValueError("Original tuning-selected search changed")
    refs = json.loads((root / "references.json").read_text())
    if refs["mixture_sha256"] != sha(root / "mixtures/manifest.json"):
        raise ValueError("Cross-synth mixture changed")
    estimated = json.loads((root / "estimated.json").read_text())
    estimates = {r["id"]: r for r in estimated["items"]}
    metadata = {r["id"]: r for r in json.loads((root / "slakh-metadata-audit.json").read_text())}
    for row in refs["items"]:
        row["cluster"] = (
            "slakh:" + metadata[row["id"]]["plugin_name"] if row["kind"] == "slakh" else row["id"]
        )
        e = estimates[row["id"]]
        if e["source_sha256"] != row["sha256"]:
            raise ValueError("Estimated MIDI source changed")
        if (
            "error" not in e
            and sha(root / "cases" / row["id"] / "estimated.mid") != e["midi_sha256"]
        ):
            raise ValueError("Estimated performance changed")
    output.mkdir(parents=True, exist_ok=True)
    freeze = {
        "selected_objective": objective,
        "budget": budget,
        "original_tuning_freeze_sha256": sha(freeze_path),
        "selection_sha256": sha(root / "selection.json"),
        "references_sha256": sha(root / "references.json"),
        "estimated_midi_sha256": sha(root / "estimated.json"),
        "bank_config_sha256": sha(root / "bank-config.json"),
        "slakh_metadata_sha256": sha(root / "slakh-metadata-audit.json"),
    }
    if (output / "freeze.json").exists():
        if json.loads((output / "freeze.json").read_text()) != freeze:
            raise ValueError("Cross-synth evaluation inputs changed")
    else:
        dump(output / "freeze.json", freeze)
    all_rows: dict[str, list[dict[str, Any]]] = {"known": [], "estimated": []}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [
            pool.submit(evaluate_case, root, row, mode, objective, budget)
            for mode in all_rows
            for row in refs["items"]
        ]
        for job in concurrent.futures.as_completed(jobs):
            result = job.result()
            all_rows[result["mode"]].append(result)
            print(result["mode"], result["id"], result.get("error", "complete"), flush=True)
    summaries = {}
    for mode, rows in all_rows.items():
        summaries[mode] = {
            "all": summarize(rows),
            **{
                kind: summarize([r for r in rows if r["kind"] == kind])
                for kind in ("slakh", "surge")
            },
        }
    valid_known = {r["id"]: r for r in all_rows["known"] if "error" not in r}
    both = [r for r in all_rows["estimated"] if "error" not in r and r["id"] in valid_known]
    by_midi = (
        {
            key: cluster_paired(
                [valid_known[r["id"]]["b"][key] for r in both],
                [r["b"][key] for r in both],
                [r["cluster"] for r in both],
            )
            for key in METRICS
        }
        if both
        else {}
    )
    dump(
        output / "summary.json",
        {"freeze": freeze, "metrics": summaries, "estimated_minus_known": by_midi},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prior-factory", type=Path)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--stage",
        choices=("bank-config", "precache-known", "precache-estimated", "test"),
        required=True,
    )
    args = parser.parse_args()
    if args.stage == "bank-config" and args.prior_factory:
        configure_bank(args.root, args.prior_factory)
    elif args.stage in {"precache-known", "precache-estimated"}:
        precache(args.root, args.workers, args.stage.removeprefix("precache-"))
    elif args.stage == "test" and args.frozen:
        evaluate(args.root, args.frozen, args.workers)
    else:
        parser.error("Missing arguments for stage")
