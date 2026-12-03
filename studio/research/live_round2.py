"""Paired live-condition evaluation on a frozen Slakh guitar/keyboard split."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import stats

from research.active_reference_diagnostics import active_frame_diagnostics
from research.live_separation_conditions import prepare
from research.real_live_check import agreement, correlation, overlap
from research.score_profile_bundle import delivery_gain
from research.separation_benchmark import (
    DEFAULT,
    MEGA,
    RATE,
    Audio,
    dump,
    evaluate,
    read_audio,
    render_default,
    render_worker,
)
from stem_separation.registry import PACKAGED_REGISTRY, read_models
from stem_separation.runtime import assets_root, file_sha256

SW_ID = "bs-roformer-sw-fixed-installed"
CLEANUP_ID = "dereverb-anvuew"
OVERLAP_ID = "sw-overlap4"
SW_TARGETS = ["guitar", "piano", "other"]
MEGA_TARGETS = ["guitar", "acoustic-guitar", "electric-guitar", "piano", "keys", "synth", "organ"]
CLEANUP_CHECKPOINT = "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt"
CLEANUP_SHA256 = "b4dfa4c4aa251c0afc303e5d512d904a1c2255e51d8d0dbfbddb18d740563d42"
CLEANUP_CONFIG_SHA256 = "5022524393c946974ec160df81b82299cd0055fb1f1b51058cb251098d9a01b7"
CLEANUP_REVISION = "bd5c6b55a429b4b74ce85fe5dcb690cfe36d91ec"
METRICS = ("sdr_db", "si_sdr_db", "active_sdr_db")
GUITAR_BASELINE = "sw"
KEYS_BASELINE = "sw"
PREVIOUS_KEYS_PROFILE = "sw-mega-50"
MIN_TUNING_TRACKS = 8
MIN_TEST_TRACKS = 24


def load_manifest(root: Path, *, confirmation: bool = False) -> dict[str, Any]:
    manifest = json.loads((root / "frozen-dataset.json").read_text())
    rows = manifest["tracks"]
    ids = [row["track"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Frozen tuning and test tracks overlap")
    test_count = (
        manifest.get("expected_test_tracks", MIN_TEST_TRACKS) if confirmation else MIN_TEST_TRACKS
    )
    if test_count < MIN_TEST_TRACKS or test_count % 4:
        raise ValueError("Invalid frozen confirmation size")
    splits = (
        (("test", test_count),)
        if confirmation
        else (("validation", MIN_TUNING_TRACKS), ("test", MIN_TEST_TRACKS))
    )
    if len(rows) != sum(count for _, count in splits):
        raise ValueError("Unexpected frozen dataset size")
    for split, count in splits:
        records = [row for row in rows if row["split"] == split]
        if len(records) != count:
            raise ValueError(f"Expected exactly {count} frozen {split} tracks")
        if sum(row["synth_active"] for row in records) != count // 2:
            raise ValueError(f"Unbalanced synth stratum: {split}")
        if sum(row["codec"] == "aac" for row in records) != count // 2:
            raise ValueError(f"Unbalanced codec stratum: {split}")
        if any(
            sum(row["codec"] == "aac" and row["synth_active"] == active for row in records)
            != count // 4
            for active in (True, False)
        ):
            raise ValueError(f"Unbalanced codec within synth stratum: {split}")
    return manifest


def prepare_all(root: Path, *, confirmation: bool = False) -> None:
    """Render and hash the complete data set before any model evaluation."""
    manifest = load_manifest(root, confirmation=confirmation)
    hashes = {}
    for row in manifest["tracks"]:
        track = root / "tracks" / row["split"] / row["track"]
        dst = root / "rendered" / row["split"] / row["track"]
        condition = "live" if row["codec"] == "aac" else "live-opus"
        if not dst.exists():
            prepare(track, dst, "slakh", condition, 15)
        receipt = json.loads((dst / "conditions.json").read_text())
        if receipt["condition"] != condition or receipt["frames"] != row["excerpt_frames"]:
            raise ValueError(f"Rendered input differs from frozen condition: {dst}")
        for name, digest in receipt["output_sha256"].items():
            if file_sha256(dst / name) != digest:
                raise ValueError(f"Rendered audio hash differs: {dst / name}")
        hashes[f"{row['split']}/{row['track']}"] = file_sha256(dst / "conditions.json")
    frozen = {
        "dataset_sha256": file_sha256(root / "frozen-dataset.json"),
        "render_receipts": hashes,
    }
    path = root / "frozen-rendered.json"
    if path.exists() and json.loads(path.read_text()) != frozen:
        raise ValueError("Frozen rendered dataset differs")
    dump(path, frozen)


def delivered(data: Audio) -> Audio:
    return data * delivery_gain(data)


def weighted(left: Audio, right: Audio, percent: int) -> Audio:
    """Match the product's SW gain, raw Mega, final delivery gain convention."""
    if not 0 <= percent <= 100 or left.shape != right.shape:
        raise ValueError("Invalid blend")
    return delivered((1 - percent / 100) * delivered(left) + (percent / 100) * right)


def candidates(sw: dict[str, Audio], mega: dict[str, Audio]) -> dict[str, dict[str, Audio]]:
    subtypes = mega["acoustic-guitar"] + mega["electric-guitar"]
    result = {
        "guitar": {
            "sw": delivered(sw["guitar"]),
            "mega": delivered(mega["guitar"]),
            "mega-subtypes": delivered(subtypes),
        },
        "keys": {
            "sw": delivered(sw["piano"]),
            "mega": delivered(mega["keys"]),
            "mega-components": delivered(mega["piano"] + mega["synth"] + mega["organ"]),
        },
        "piano": {"sw": delivered(sw["piano"]), "mega": delivered(mega["piano"])},
        "synth": {"sw": delivered(sw["other"]), "mega": delivered(mega["synth"])},
    }
    for weight in (25, 50, 75):
        result["guitar"][f"sw-mega-{weight}"] = weighted(sw["guitar"], mega["guitar"], weight)
        result["guitar"][f"sw-subtypes-{weight}"] = weighted(sw["guitar"], subtypes, weight)
        result["keys"][f"sw-mega-{weight}"] = weighted(sw["piano"], mega["keys"], weight)
    return result


def cleanup_model(model_dir: Path) -> dict[str, Any]:
    config = model_dir / "config.yaml"
    checkpoint = model_dir / CLEANUP_CHECKPOINT
    base = f"https://huggingface.co/anvuew/dereverb_bs_roformer/resolve/{CLEANUP_REVISION}/"
    return {
        "id": CLEANUP_ID,
        "name": "BS Roformer dereverb (anvuew)",
        "runner": "msst",
        "environment": "msst",
        "model_type": "bs_roformer",
        "device": "mps",
        "targets": ["noreverb"],
        "model_dir": str(model_dir),
        "config": str(config),
        "checkpoint": str(checkpoint),
        "assets": [
            {"path": str(config), "url": base + config.name, "sha256": CLEANUP_CONFIG_SHA256},
            {"path": str(checkpoint), "url": base + checkpoint.name, "sha256": CLEANUP_SHA256},
        ],
    }


def overlap_model(model_dir: Path, sw: dict[str, Any]) -> dict[str, Any]:
    import yaml

    original = Path(sw["config"])
    settings = yaml.full_load(original.read_text())
    settings["inference"]["num_overlap"] = 4
    config = model_dir / "sw-overlap4.yaml"
    contents = yaml.dump(settings)
    if config.exists() and config.read_text() != contents:
        raise ValueError("Overlap comparison settings changed")
    if not config.exists():
        config.write_text(contents)
    return {
        **sw,
        "id": OVERLAP_ID,
        "config": str(config),
        "assets": [
            asset if asset["path"] != str(original) else {"path": str(config)}
            for asset in sw["assets"]
        ],
    }


def write_input(path: Path, data: Audio) -> None:
    if path.exists():
        np.testing.assert_array_equal(read_audio(path, len(data)), data.astype(np.float32))
    else:
        sf.write(path, data, RATE, subtype="FLOAT")


def base_renders(
    source: Path, output: Path, models: dict[str, Any], python: Path
) -> tuple[dict[str, Audio], dict[str, Audio]]:
    frames = sf.info(source).frames
    sw_paths = render_worker(source, output / SW_ID, python, models[SW_ID], SW_TARGETS)
    mega_paths = render_worker(source, output / MEGA, python, models[MEGA], MEGA_TARGETS)
    return (
        {stem: read_audio(path, frames) for stem, path in sw_paths.items()},
        {stem: read_audio(path, frames) for stem, path in mega_paths.items()},
    )


def cleanup_render(
    method: str,
    source: Path,
    output: Path,
    sw: dict[str, Audio],
    models: dict[str, Any],
    python: Path,
) -> Audio:
    if method == OVERLAP_ID:
        path = render_worker(source, output / method, python, models[method], ["guitar"])
        return delivered(read_audio(path["guitar"], sf.info(source).frames))
    model = models[CLEANUP_ID]
    if method == "cleanup-pre-sw":
        clean = render_worker(source, output / "cleanup-pre", python, model, ["noreverb"])
        stem = render_worker(
            clean["noreverb"], output / "cleanup-pre-sw", python, models[SW_ID], ["guitar"]
        )["guitar"]
    elif method == "sw-cleanup-post":
        post_input = output / "post-input.wav"
        write_input(post_input, delivered(sw["guitar"]))
        stem = render_worker(post_input, output / method, python, model, ["noreverb"])["noreverb"]
    else:
        raise ValueError(f"Unsupported cleanup method: {method}")
    return delivered(read_audio(stem, sf.info(source).frames))


def score(reference: Audio, estimate: Audio) -> dict[str, Any]:
    values = evaluate({"target": reference}, {"target": estimate}, sdr_only=True)["target"]
    values.update(active_frame_diagnostics(reference, values["sdr_frames_db"]))
    if any(values[metric] is None for metric in METRICS):
        raise ValueError("An eligible track produced an undefined metric")
    return values


def row_scores(
    root: Path, row: dict[str, Any], models: dict[str, Any], selected: dict[str, str] | None
) -> None:
    split, name = row["split"], row["track"]
    reference = root / "rendered" / split / name
    output = root / "runs" / split / name
    receipt = output / "scores.json"
    if receipt.exists():
        return
    output.mkdir(parents=True, exist_ok=True)
    source = reference / "mixture.wav"
    python = assets_root() / "environments/msst/bin/python"
    sw, mega = base_renders(source, output, models, python)
    if split == "validation" and not (root / "default-route-equivalence.json").exists():
        # Check the benchmark's reconstructed delivery against the actual default CLI.
        paths = render_default(source, output / "default-cli", python, models[SW_ID])
        errors = {
            stem: float(
                np.max(np.abs(delivered(sw[stem]) - read_audio(paths[stem], row["excerpt_frames"])))
            )
            for stem in SW_TARGETS
        }
        if max(errors.values()) > 2e-5:
            raise ValueError(f"Reconstructed default differs from the exported CLI: {errors}")
        dump(root / "default-route-equivalence.json", {"track": name, "max_abs_error": errors})
    estimates = candidates(sw, mega)
    # Evaluate both chain orders only on tuning, then only the selected chain on test.
    chains = ("cleanup-pre-sw", "sw-cleanup-post", OVERLAP_ID)
    failures = {}
    for method in chains:
        if selected is not None and selected["guitar"] != method:
            continue
        try:
            estimates["guitar"][method] = cleanup_render(method, source, output, sw, models, python)
        except (ValueError, subprocess.SubprocessError) as error:
            if selected is not None:
                raise
            failures[method] = str(error)
    result = {}
    for target, methods in estimates.items():
        ref = read_audio(reference / f"{target}.wav", row["excerpt_frames"])
        if not np.any(ref):
            continue
        result[target] = {method: score(ref, data) for method, data in methods.items()}
    dump(
        receipt,
        {
            "track": name,
            "split": split,
            "codec": row["codec"],
            "synth_active": row["synth_active"],
            "source_sha256": file_sha256(source),
            "scores": result,
            "cleanup_failures": failures,
        },
    )


def read_scores(root: Path, manifest: dict[str, Any], split: str) -> list[dict[str, Any]]:
    return [
        json.loads((root / "runs" / split / row["track"] / "scores.json").read_text())
        for row in manifest["tracks"]
        if row["split"] == split
    ]


def paired(rows: list[dict[str, Any]], stem: str, method: str, metric: str) -> dict[str, Any]:
    """Track-level paired differences, exact sign test, percentile bootstrap of mean."""
    available = [row for row in rows if stem in row["scores"] and method in row["scores"][stem]]
    if not available:
        raise ValueError(f"No paired cases: {stem}/{method}/{metric}")
    baseline = np.array([row["scores"][stem]["sw"][metric] for row in available])
    trial = np.array([row["scores"][stem][method][metric] for row in available])
    differences = trial - baseline
    wins = int(np.sum(differences > 1e-9))
    losses = int(np.sum(differences < -1e-9))
    rng = np.random.default_rng(642)
    means = differences[rng.integers(0, len(differences), size=(10000, len(differences)))].mean(1)
    return {
        "n": len(differences),
        "baseline_mean_db": float(baseline.mean()),
        "baseline_median_db": float(np.median(baseline)),
        "trial_mean_db": float(trial.mean()),
        "trial_median_db": float(np.median(trial)),
        "mean_delta_db": float(differences.mean()),
        "median_delta_db": float(np.median(differences)),
        "delta_range_db": [float(differences.min()), float(differences.max())],
        "bootstrap_95_ci_db": np.quantile(means, [0.025, 0.975]).tolist(),
        "wins": wins,
        "losses": losses,
        "ties": len(differences) - wins - losses,
        "sign_p_two_sided": float(stats.binomtest(wins, wins + losses).pvalue)
        if wins + losses
        else 1.0,
        "per_item_delta_db": {
            row["track"]: float(delta) for row, delta in zip(available, differences, strict=True)
        },
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for target in ("guitar", "keys", "piano", "synth"):
        methods = sorted({key for row in rows for key in row["scores"].get(target, {})})
        result[target] = {
            method: {metric: paired(rows, target, method, metric) for metric in METRICS}
            for method in methods
        }
    return result


def choose_guitar(summary: dict[str, Any]) -> str:
    # Tune only. Require positive mean SI-SDR and active SDR, positive median SI-SDR.
    eligible = [
        method
        for method, scores in summary["guitar"].items()
        if scores["si_sdr_db"]["n"] == MIN_TUNING_TRACKS
        and scores["si_sdr_db"]["mean_delta_db"] > 0
        and scores["si_sdr_db"]["median_delta_db"] > 0
        and scores["active_sdr_db"]["mean_delta_db"] > 0
    ]
    return max(
        eligible,
        key=lambda method: summary["guitar"][method]["si_sdr_db"]["mean_delta_db"],
        default=GUITAR_BASELINE,
    )


def choose_keys(summary: dict[str, Any]) -> str:
    # The previous fixed blend is a confirmatory test candidate, not selected on test.
    # Also freeze a tuning-selected alternative in case that blend does not replicate.
    eligible = [
        method
        for method, scores in summary["keys"].items()
        if scores["si_sdr_db"]["n"] == MIN_TUNING_TRACKS
        and scores["si_sdr_db"]["mean_delta_db"] > 0
        and scores["si_sdr_db"]["median_delta_db"] > 0
        and scores["active_sdr_db"]["mean_delta_db"] > 0
    ]
    return max(
        eligible,
        key=lambda method: summary["keys"][method]["si_sdr_db"]["mean_delta_db"],
        default=KEYS_BASELINE,
    )


def choose_confirmation_blend(summary: dict[str, Any]) -> str:
    """Select a fresh confirmation candidate from the original validation scores only."""
    candidates = [
        method
        for method, scores in summary["guitar"].items()
        if method.startswith(("sw-mega-", "sw-subtypes-"))
        and scores["si_sdr_db"]["n"] == MIN_TUNING_TRACKS
        and scores["si_sdr_db"]["mean_delta_db"] > 0
        and scores["si_sdr_db"]["median_delta_db"] > 0
        and scores["active_sdr_db"]["mean_delta_db"] >= -0.1
    ]
    if not candidates:
        raise ValueError("No validation blend meets the confirmation criterion")
    return max(
        candidates, key=lambda method: summary["guitar"][method]["si_sdr_db"]["mean_delta_db"]
    )


def freeze_confirmation(
    root: Path, prior_policy: Path, previous_manifest: Path | None = None
) -> dict[str, str]:
    prior = json.loads(prior_policy.read_text())
    prior_manifest = prior_policy.parent / "frozen-dataset.json"
    manifest = load_manifest(root, confirmation=True)
    if manifest["prior_manifest_sha256"] != file_sha256(prior_manifest):
        raise ValueError("Confirmation must exclude the original frozen dataset")
    original = json.loads(prior_manifest.read_text())
    if {row["track"] for row in manifest["tracks"]} & {row["track"] for row in original["tracks"]}:
        raise ValueError("Confirmation tracks overlap the original benchmark")
    selected = {"guitar": choose_confirmation_blend(prior["tuning_summary"]), "keys": "sw"}
    record = {
        "frozen_rendered_sha256": file_sha256(root / "frozen-rendered.json"),
        "prior_tuning_policy_sha256": file_sha256(prior_policy),
        "tuning_tracks": prior["tuning_tracks"],
        "selected": selected,
        "selection_rule": (
            "Weighted blends only; select original validation's highest mean paired SI-SDR "
            "among complete candidates with positive mean/median SI-SDR and mean active SDR "
            "delta >= -0.1 dB. No weight choice from first held-out scores."
        ),
        "acceptance_rule": (
            "Same held-out guitar acceptance as the original benchmark: positive mean/median "
            "SI-SDR and active SDR, SI-SDR paired bootstrap CI lower bound > 0, and "
            "nonnegative mean standard SDR delta."
        ),
    }
    if previous_manifest is not None:
        previous_hash = file_sha256(previous_manifest)
        if previous_hash not in manifest.get("prior_manifest_sha256s", []):
            raise ValueError("Final confirmation must exclude the previous confirmation")
        earlier = json.loads(previous_manifest.read_text())
        if {row["track"] for row in manifest["tracks"]} & {
            row["track"] for row in earlier["tracks"]
        }:
            raise ValueError("Final confirmation overlaps the earlier confirmation")
        record["previous_confirmation_manifest_sha256"] = previous_hash
    path = root / "selected-policy.json"
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError("Confirmation selection has already been frozen")
    dump(path, record)
    return selected


def freeze_selection(root: Path, manifest: dict[str, Any]) -> dict[str, str]:
    path = root / "selected-policy.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["frozen_rendered_sha256"] != file_sha256(root / "frozen-rendered.json"):
            raise ValueError("Frozen selection belongs to other inputs")
        return saved["selected"]
    rows = read_scores(root, manifest, "validation")
    summary = summarize(rows)
    selected = {"guitar": choose_guitar(summary), "keys": choose_keys(summary)}
    dump(
        path,
        {
            "frozen_rendered_sha256": file_sha256(root / "frozen-rendered.json"),
            "tuning_tracks": [row["track"] for row in rows],
            "selected": selected,
            "prior_keys_profile": PREVIOUS_KEYS_PROFILE,
            "selection_rule": (
                "Maximize mean paired SI-SDR among complete validation candidates "
                "with positive mean/median SI-SDR and positive mean active SDR."
            ),
            "acceptance_rule": (
                "Held-out mean and median SI-SDR and active SDR positive; "
                "95% paired bootstrap CI lower bound for SI-SDR > 0; "
                "standard SDR mean delta nonnegative; for keys, "
                "mean SI-SDR and active SDR nonnegative in both synth strata. "
                "Retain fixed previous keys blend only if it passes; otherwise "
                "test the already-frozen alternative, not a new held-out winner."
            ),
            "tuning_summary": summary,
        },
    )
    print("FROZEN POLICY", selected, flush=True)
    return selected


def passes_test(
    summary: dict[str, Any],
    strata: dict[str, Any],
    stem: str,
    method: str,
    expected_n: int = MIN_TEST_TRACKS,
) -> bool:
    if method == "sw":
        return False
    scores = summary[stem][method]
    si, active = scores["si_sdr_db"], scores["active_sdr_db"]
    if not (
        si["n"] == expected_n
        and si["bootstrap_95_ci_db"][0] > 0
        and si["mean_delta_db"] > 0
        and si["median_delta_db"] > 0
        and active["mean_delta_db"] > 0
        and active["median_delta_db"] > 0
        and scores["sdr_db"]["mean_delta_db"] >= 0
    ):
        return False
    return stem != "keys" or all(
        strata[group][stem][method][metric]["mean_delta_db"] >= 0
        for group in ("synth", "no-synth")
        for metric in ("si_sdr_db", "active_sdr_db")
    )


def finish_test(root: Path, manifest: dict[str, Any]) -> dict[str, str]:
    selected = freeze_selection(root, manifest)
    rows = read_scores(root, manifest, "test")
    summary = summarize(rows)
    strata = {
        "synth": summarize([row for row in rows if row["synth_active"]]),
        "no-synth": summarize([row for row in rows if not row["synth_active"]]),
        "aac": summarize([row for row in rows if row["codec"] == "aac"]),
        "opus": summarize([row for row in rows if row["codec"] == "opus"]),
    }
    policy = {
        "guitar": selected["guitar"]
        if passes_test(summary, strata, "guitar", selected["guitar"])
        else "sw",
        "keys": "sw",
    }
    for method in (PREVIOUS_KEYS_PROFILE, selected["keys"]):
        if passes_test(summary, strata, "keys", method):
            policy["keys"] = method
            break
    dump(root / "test-summary.json", summary)
    dump(root / "test-strata-summary.json", strata)
    dump(
        root / "confirmed-policy.json",
        {
            "selected_policy_sha256": file_sha256(root / "selected-policy.json"),
            "test_summary_sha256": file_sha256(root / "test-summary.json"),
            "confirmed": policy,
        },
    )
    return policy


def real_views(
    source: Path,
    start: int,
    output: Path,
    models: dict[str, Any],
    selected: dict[str, str],
    reuse: Path | None,
) -> dict[str, dict[str, Audio]]:
    output.mkdir(parents=True, exist_ok=True)
    python = assets_root() / "environments/msst/bin/python"
    frames = 24 * RATE
    data, rate = sf.read(source, start=start * RATE, frames=frames, always_2d=True)
    if rate != RATE or data.shape != (frames, 2):
        raise ValueError("Real reference excerpt clock differs")
    if reuse is not None:
        clip = reuse / "source.wav"
        np.testing.assert_array_equal(read_audio(clip, frames), data.astype(np.float32))
        sw_paths = render_default(clip, reuse / DEFAULT, python, models[SW_ID])
        mega_paths = render_worker(
            clip,
            reuse / MEGA,
            python,
            models[MEGA],
            [
                "vocal",
                "bass",
                "guitar",
                "piano",
                "keys",
                "synth",
                "organ",
                "acoustic-guitar",
                "electric-guitar",
            ],
        )
        sw = {stem: read_audio(sw_paths[stem], frames) for stem in SW_TARGETS}
        mega = {stem: read_audio(mega_paths[stem], frames) for stem in MEGA_TARGETS}
    else:
        clip = output / "source.wav"
        write_input(clip, data)
        sw, mega = base_renders(clip, output, models, python)
    estimates = candidates(sw, mega)
    guitar = selected["guitar"]
    if guitar not in estimates["guitar"]:
        estimates["guitar"][guitar] = cleanup_render(guitar, clip, output, sw, models, python)
    return estimates


def recheck_real(root: Path, models: dict[str, Any], deadline: float) -> None:
    policy = json.loads((root / "confirmed-policy.json").read_text())["confirmed"]
    official = root / "real-official/source.webm"
    if file_sha256(official) != "408bd1385549386dd12033f6877a28077d43d53c13940cf5eeccfd5f75e2b3f0":
        raise ValueError("The official live video differs from its song note")
    kbs = Path(
        "/Volumes/external/music/archive/music-copy-lab/runs/"
        "lee-young-ji-yerin-baek-a-long-walk-kbs/input.flac"
    )
    cases = [
        (
            "kbs",
            kbs,
            "7421adade2464d5ce433d7282f9cf2662370842ea28153a3bbe1cbda03878bb3",
            85,
            root.parent / "runs/real-kbs",
        ),
        (
            "official",
            root / "real-official/source.flac",
            "6469bccbf7f9a95dd8f4281ed5d433c202a4c11c549aa9d7d1be2fde33155b0d",
            200,
            None,
        ),
    ]
    for name, source, digest, start, reuse in cases:
        output = root / f"real-{name}"
        receipt = output / "stability.json"
        if receipt.exists():
            continue
        if file_sha256(source) != digest:
            raise ValueError(f"Live source differs: {name}")
        if time.monotonic() + 420 >= deadline:
            print("BATCH TIME LIMIT; real examples deferred", flush=True)
            return
        left, right = [
            real_views(
                source,
                offset,
                output / label,
                models,
                policy,
                reuse / label if reuse is not None else None,
            )
            for label, offset in (("first", start), ("second", start + 10))
        ]
        overlap_scores = {
            target: {
                method: agreement(*overlap(audio, right[target][method], 10 * RATE))
                for method, audio in methods.items()
            }
            for target, methods in left.items()
        }
        cross_stem = {
            "sw": correlation(left["guitar"]["sw"], left["keys"]["sw"]),
            "prior_profile": correlation(left["guitar"]["sw"], left["keys"][PREVIOUS_KEYS_PROFILE]),
            "confirmed_profile": correlation(
                left["guitar"][policy["guitar"]], left["keys"][policy["keys"]]
            ),
        }
        dump(
            receipt,
            {
                "source": str(source),
                "source_sha256": digest,
                "original_video_sha256": file_sha256(official) if name == "official" else None,
                "reference_available": False,
                "first_start_seconds": start,
                "second_start_seconds": start + 10,
                "excerpt_seconds": 24,
                "overlap_seconds": 14,
                "confirmed_policy": policy,
                "overlap_agreement": overlap_scores,
                "cross_model_first": {
                    target: agreement(methods["sw"], methods["mega"])
                    for target, methods in left.items()
                },
                "guitar_keys_correlation_first": cross_stem,
                "note": "Agreement and cross-stem correlation do not measure accuracy or bleed.",
            },
        )
        print("RECHECKED", name, flush=True)


def run(root: Path, minutes: float) -> None:
    # The caller owns the shared sep.lock, and checks the queue before starting.
    if not (root / "frozen-rendered.json").exists():
        raise ValueError("Render the frozen benchmark before inference")
    prepare_all(root)
    manifest = load_manifest(root)
    models = {model["id"]: model for model in read_models(PACKAGED_REGISTRY)}
    models[CLEANUP_ID] = cleanup_model(root / "models")
    models[OVERLAP_ID] = overlap_model(root / "models", models[SW_ID])
    deadline = time.monotonic() + 60 * minutes
    for split in ("validation", "test"):
        selected = freeze_selection(root, manifest) if split == "test" else None
        for row in manifest["tracks"]:
            if row["split"] != split:
                continue
            path = root / "runs" / split / row["track"] / "scores.json"
            if path.exists():
                continue
            # Leave ample margin for one complete item and an orderly lock release.
            if time.monotonic() + 360 >= deadline:
                print("BATCH TIME LIMIT; remaining items deferred", flush=True)
                return
            print("RENDER", split, row["track"], flush=True)
            row_scores(root, row, models, selected)
            print("SCORED", split, row["track"], flush=True)
    print("COMPLETE", finish_test(root, manifest), flush=True)
    recheck_real(root, models, deadline)


def run_confirmation(
    root: Path, prior_policy: Path, minutes: float, previous_manifest: Path | None = None
) -> None:
    prepare_all(root, confirmation=True)
    selected = freeze_confirmation(root, prior_policy, previous_manifest)
    manifest = load_manifest(root, confirmation=True)
    models = {model["id"]: model for model in read_models(PACKAGED_REGISTRY)}
    deadline = time.monotonic() + 60 * minutes
    for row in manifest["tracks"]:
        if (root / "runs/test" / row["track"] / "scores.json").exists():
            continue
        if time.monotonic() + 240 >= deadline:
            print("BATCH TIME LIMIT; remaining confirmation items deferred", flush=True)
            return
        print("RENDER CONFIRMATION", row["track"], flush=True)
        row_scores(root, row, models, selected)
        print("SCORED CONFIRMATION", row["track"], flush=True)
    summary = summarize(read_scores(root, manifest, "test"))
    candidate = selected["guitar"]
    accepted = passes_test(summary, {}, "guitar", candidate, expected_n=len(manifest["tracks"]))
    dump(root / "test-summary.json", summary)
    dump(
        root / "confirmed-policy.json",
        {
            "selected_policy_sha256": file_sha256(root / "selected-policy.json"),
            "test_summary_sha256": file_sha256(root / "test-summary.json"),
            "confirmed": {"guitar": candidate if accepted else "sw"},
        },
    )
    print("CONFIRMATION COMPLETE", candidate, accepted, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "run", "prepare-confirmation", "run-confirmation")
    )
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--minutes", type=float, default=50)
    parser.add_argument("--prior-tuning-policy", type=Path)
    parser.add_argument("--previous-confirmation-manifest", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_all(args.root)
    elif args.command == "run":
        if not os.environ.get("MCOPY_ASSETS_ROOT"):
            raise ValueError("Set MCOPY_ASSETS_ROOT to the installed model directory")
        run(args.root, args.minutes)
    else:
        if args.prior_tuning_policy is None:
            raise ValueError("Supply the prior frozen validation policy")
        if args.command == "prepare-confirmation":
            prepare_all(args.root, confirmation=True)
            print(
                "FROZEN CONFIRMATION",
                freeze_confirmation(
                    args.root, args.prior_tuning_policy, args.previous_confirmation_manifest
                ),
            )
        else:
            run_confirmation(
                args.root,
                args.prior_tuning_policy,
                args.minutes,
                args.previous_confirmation_manifest,
            )


if __name__ == "__main__":
    main()
