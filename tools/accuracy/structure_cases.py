"""Replay the frozen section benchmark and key-window compatibility checks."""

import json
from unittest.mock import patch

from .core import load
from .key_successor import reviewed_structure
from .paired_cases import paired_metrics

METRICS = (
    "boundary_0.5_f",
    "boundary_3.0_f",
    "pairwise_f",
    "functional_accuracy",
    "functional_coverage",
)
MANIFEST_SHA = "7e9b5fbcff582e0584c868738bb8e3efd8539473e8255eb7c8d301e215f00306"


def section_metrics(row):
    return paired_metrics(
        *({k: row[arm].get(k) for k in METRICS} for arm in ("baseline", "candidate"))
    )


def replay_section(row, cache, inject):
    from acoustic import analyzer
    from research import structure_accuracy as research

    def legacy(timeline, energies, phrases, audio):
        return research.section_candidates(timeline, energies, phrases), None

    # Follow the analyzer's actual imported product entry, including its regression probe.
    with patch.object(
        research, "estimate_sections", legacy if inject else analyzer.estimate_sections
    ):
        return section_metrics(research.evaluate(row, cache, None))


def structure(ctx):
    from research.structure_key_regression import compare

    root = ctx.root / "structure"
    manifest = load(ctx.file(root / "frozen-strict.json", MANIFEST_SHA))
    receipt = ctx.read(root / "review-fix/heldout-corrected.json")
    if receipt["manifest_sha256"] != MANIFEST_SHA:
        raise ValueError("Section receipt belongs to another manifest")
    prior = {(r["dataset"], r["id"]): r for r in receipt["items"]}
    raw = {
        (r["dataset"], r["id"]): r
        for r in ctx.read(root / "review-fix/raw-annotation-hashes.json")
    }
    rows = [r for r in manifest if r["split"] == "test"]
    if {(r["dataset"], r["id"]) for r in rows} != prior.keys():
        raise ValueError("Section holdout differs")
    ctx.fast_limit = 1
    for row in rows:
        key = (row["dataset"], row["id"])
        folder = root / "cache" / "-".join(key)
        clock = ctx.read(folder / "manifest.json")
        inputs = [
            (folder / "audio.flac", clock["audio"]["sha256"]),
            (row["upper"], row["upper_sha256"]),
            (row["function"], row["function_sha256"]),
        ]
        if key in raw:
            inputs.append((raw[key]["raw_path"], raw[key]["sha256"]))
        ctx.add(
            row["dataset"],
            row["id"],
            section_metrics(prior[key]),
            lambda r=row: replay_section(r, root / "cache", ctx.inject),
            inputs,
        )

    sources = ctx.root / "song-agent/live-review-fixes-d18bb08"
    dsp = sources / "dsp/20261203T061229246685/candidates/source.json"
    auto = (
        sources / "arrangement/20261203T061303291184/library/"
        "86bf01fc84a64715afc470c1b022709a/c85d74a67bd84206b2af4b75482d6b39"
    )
    manifest = ctx.read(root / "review-fix/live-final/manifest.json")
    for name, source, review in (
        ("dsp", dsp, None),
        ("auto", auto / "source.json", auto / "review.json"),
    ):
        prior_path = root / f"review-fix/key-{name}-final.json"
        frozen = ctx.read(prior_path)
        if name == "auto":
            frozen = reviewed_structure(ctx, prior_path, frozen, len(manifest["timeline"]["bars"]))
        doc = ctx.read(source)
        evaluation = ctx.read(review) if review else None

        def key_replay(d=doc, e=evaluation, old=frozen):
            result = compare(d, manifest, e)
            return {"key_schedule_equal": float(json.loads(json.dumps(result)) == old)}

        ctx.add(
            "key-window", name, {"key_schedule_equal": 1.0}, key_replay, quick=False
        )
