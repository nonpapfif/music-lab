"""Frozen residual and named-family transcription/arrangement replay."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from .core import load
from .paired_cases import paired_metrics

FROZEN_SHA = "319409cdabb21e0cb3c79c52b321be444cc2433633c3027b4a7bb28c661700fa"
ROUTES = (
    (
        "residual",
        "candidate/test-scores.json",
        "48707928dfa5eae05e6fd90398a8ba7c349c90cf67025b8339d8e8602a2334ba",
    ),
    (
        "dedicated",
        "product-dedicated-gated/test-scores.json",
        "1515fb580985fe9893f53f60f36866da58c2143fdb358078d18a41a9dea34b37",
    ),
    (
        "combined",
        "product-combined/test-scores.json",
        "ca18457b608cf3337d3ffda5cf322c2d9e733aa7e439f94424f3a2897b8eb58d",
    ),
)


def score_metrics(row):
    raw = row["transcription"]
    return {
        "raw_exact_matches": raw["nonband"][2],
        "negative_estimates": -raw["nonband"][1],
        "core_raw_matches": raw["core"][2],
        "performed_pitch_class_matches": row["arrangement"]["nonband_class"][2],
        "physical_violations": -len(row["violations"]),
    }


def residual_metrics(row, legacy, bleed):
    current = score_metrics(row)
    return {
        **{f"on/{k}": v for k, v in current.items()},
        "gain/raw_exact_matches": current["raw_exact_matches"] - legacy[2],
        "gain/negative_estimates": current["negative_estimates"] + legacy[1],
        "on/removed_core_duplicates": bleed["core_matches"],
        "negative_removed_nonband_matches": -bleed["nonband_matches"],
    }


def removed_matches(row, removed):
    from research.nonband_audio.evaluate import as_records, counts
    from research.nonband_audio.replay import group

    estimates = as_records(removed, "other")
    return {
        f"{name}_matches": counts(group(row["reference"], name), estimates)[2]
        for name in ("core", "nonband")
    }


def replay_route(row, output, profile, route, inject):
    from acoustic import analyzer, transcription
    from research.nonband_audio import replay

    removed = []

    def wrapper(original):
        def capture(notes, wave, core, **kwargs):
            kept = notes if inject else original(notes, wave, core, **kwargs)
            lost = Counter(notes) - Counter(kept)
            removed.extend(lost.elements())
            return kept

        return capture

    with (
        patch.object(analyzer, "residual_notes", wrapper(analyzer.residual_notes)),
        patch.object(
            transcription, "residual_notes", wrapper(transcription.residual_notes)
        ),
    ):
        replay.run(row, output, profile, route=route)
    return replay.score(row, output, profile), removed_matches(row, removed)


def legacy_decoder(row):
    from acoustic.media import decode
    from acoustic.note_model import BasicPitch
    from research.nonband_audio.evaluate import as_records, counts
    from research.nonband_audio.replay import group

    # Historical 0.29 / 0.52 / 7 threshold and no bleed gate.
    notes = BasicPitch().predict(decode(Path(row["separation"]["sw-other"])))
    return counts(group(row["reference"], "nonband"), as_records(notes, "other"))


def nonband_audio(ctx):
    from acoustic.note_model import SHA256
    from research.nonband_audio.replay import DEFAULT_ROUTE

    root = ctx.root / "nonband-audio"
    rows = {
        r["track"]: r
        for r in load(ctx.file(root / "frozen.json", FROZEN_SHA))["tracks"]
        if r["split"] == "test"
    }
    expanded = {
        r["track"]: r
        for r in ctx.read(root / "expanded-test.json")["tracks"]
        if r["split"] == "test"
    }
    if rows.keys() != expanded.keys():
        raise ValueError("Named-family holdout differs from residual holdout")
    ctx.file(ctx.assets / "models/basic-pitch/nmp.onnx", SHA256)
    prior = {
        name: {r["track"]: r for r in load(ctx.file(root / file, checksum))}
        for name, file, checksum in ROUTES
    }
    if any(p.keys() != rows.keys() for p in prior.values()):
        raise ValueError("Non-band receipt coverage differs")
    bleed = {
        r["track"]: r for r in ctx.read(root / "bleed-heldout-ablation.json")["tracks"]
    }
    legacy = {
        r["track"]: r["transcription"]["nonband"]
        for r in ctx.read(root / "decoder-only-ablation.json")["legacy"]["tracks"]
    }
    route = {
        "residual": DEFAULT_ROUTE,
        **{
            name: ctx.read(root / f"{name}-route.json")
            for name in ("dedicated", "combined")
        },
    }
    profile = json.loads(Path("profiles/band-live.json").read_text())
    residual_results = {}

    def residual(track):
        if track not in residual_results:
            residual_results[track] = replay_route(
                rows[track],
                ctx.output / "residual" / track,
                profile,
                route["residual"],
                ctx.inject,
            )
        return residual_results[track]

    for name, _, _ in ROUTES:
        for track, row in (rows if name == "residual" else expanded).items():
            inputs = [
                (row["mixture"], row["mixture_sha256"]),
                (row["midi"], row["midi_sha256"]),
            ]
            inputs.extend(
                (row["separation"][key], row["separation_sha256"][key])
                for key in route[name].values()
            )
            if name == "residual":
                expected = residual_metrics(
                    prior[name][track], legacy[track], bleed[track]
                )

                def evaluate(t=track, r=row):
                    actual, removed = residual(t)
                    return residual_metrics(actual, legacy_decoder(r), removed)
            else:
                expected = paired_metrics(
                    score_metrics(prior["residual"][track]),
                    score_metrics(prior[name][track]),
                )

                def evaluate(t=track, r=row, n=name):
                    baseline, _ = residual(t)
                    if ctx.inject:
                        actual = baseline
                    else:
                        actual, _ = replay_route(
                            r, ctx.output / n / t, profile, route[n], False
                        )
                    return paired_metrics(
                        score_metrics(baseline), score_metrics(actual)
                    )

            ctx.add(
                name + "/test",
                track,
                expected,
                evaluate,
                inputs,
                quick=name == "residual",
            )
