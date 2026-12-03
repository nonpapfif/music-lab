"""Measure saved matched audio; candidate renders were not retained."""

from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from .core import load
from .paired_cases import paired_metrics


def tone_metrics(before, after):
    return paired_metrics(
        {"negative_profile_distance": -before[0], "negative_logmel_db": -before[1]},
        {"negative_profile_distance": -after[0], "negative_logmel_db": -after[1]},
    )


def replay_tone(reference, initial, matched, inject, start=0, duration=4):
    import numpy as np
    from guitar_tone_features import distance, profile
    from guitar_tone_match import read
    from research.guitar_tone_evaluate import EVAL_WEIGHTS
    from research.guitar_tone_metrics import logmel

    target = read(reference, start, duration)
    p = profile(target)
    mel = logmel(target)

    def metrics(path):
        x = read(path, 0, duration)
        return distance(p, profile(x), EVAL_WEIGHTS), float(
            np.mean(np.abs(mel - logmel(x)))
        )

    return tone_metrics(metrics(initial), metrics(initial if inject else matched))


def replay_search(initial, trace, weights, budget, truth_amp, inject):
    """Re-run proposal ordering and choice on saved scalar losses, not fake renders."""
    import guitar_tone_match as matcher
    import numpy as np

    known = {matcher.Settings(**r["settings"]): r["loss"] for r in trace}
    winner = min(trace[:budget], key=lambda row: row["loss"])
    unseen = []

    def cached_loss(di, settings):
        if settings not in known:
            unseen.append(settings)
        return np.asarray([known.get(settings, max(known.values()) + 1)], dtype=float)

    with (
        patch.object(matcher, "profile", side_effect=lambda value: value),
        patch.object(
            matcher,
            "distance",
            side_effect=lambda target, value, weight: float(value[0]),
        ),
    ):
        best, _, actual = matcher.search(
            np.zeros(1),
            np.zeros(1),
            matcher.Settings(**initial),
            cached_loss,
            tuple(weights),
            1 if inject else budget,
        )
    return {
        "trace_equal": float(not unseen and actual == trace[:budget]),
        "winner_equal": float(asdict(best) == winner["settings"]),
        **(
            {"amp_family_exact": float(best.amp == truth_amp)}
            if truth_amp is not None
            else {}
        ),
    }


def guitar_tone(ctx):
    root = ctx.root / "guitar-tone-match/revision2"
    ctx.file(root / "FROZEN.md")
    selected = ctx.read(root / "selected.json")
    split = load(ctx.file(root / "split.json", selected["split_sha256"]))
    key = f"{selected['name']}-{selected['budget']}"
    independent = {r["id"]: r for r in ctx.read(root / "test-independent-items.json")}
    for row in split:
        if row["split"] != "test":
            continue
        ident = row["id"]
        folder = root / "test" / ident
        old = ctx.read(folder / "results.json")
        if old["row"] != row:
            raise ValueError("Guitar tone holdout differs")
        reference = (
            Path(row["clean_mix_reference"])
            if row["domain"] == "separated"
            else folder / "reference.wav"
        )
        initial, matched = folder / "initial.wav", folder / (key + ".wav")
        expected = tone_metrics(
            (
                old["baseline"]["clean_distance"],
                independent[ident]["clean_logmel_db"]["baseline"],
            ),
            (
                old["options"][key]["clean_distance"],
                independent[ident]["clean_logmel_db"]["matched"],
            ),
        )
        trace = ctx.read(folder / (selected["name"] + "-trace.json"))
        budget = selected["budget"]
        winner = min(trace[:budget], key=lambda r: r["loss"])
        expected.update(
            trace_equal=1.0,
            winner_equal=1.0,
            amp_family_exact=float(winner["settings"]["amp"] == old["truth"]["amp"]),
        )

        def evaluate(
            ref=reference,
            a=initial,
            b=matched,
            settings=old["initial"],
            t=trace,
            amp=old["truth"]["amp"],
            budget=budget,
        ):
            return {
                **replay_tone(ref, a, b, ctx.inject),
                **replay_search(
                    settings, t, selected["weights"], budget, amp, ctx.inject
                ),
            }

        ctx.fast_limits["saved/" + row["domain"]] = 1
        ctx.add(
            "saved/" + row["domain"],
            ident,
            expected,
            evaluate,
            [
                (reference, row.get("clean_mix_reference_sha256")),
                (initial, None),
                (matched, None),
            ],
        )
    qc = root.parent / "qc-transfer"
    for row in ctx.read(qc / "split.json"):
        ident = row["id"]
        folder = qc / "normalized" / ident
        old = ctx.read(folder / "result.json")
        if old["row"] != row:
            raise ValueError("QC transfer holdout differs")
        reference = Path(row["reference"])
        initial, matched = (folder / k for k in ("baseline.wav", "matched.wav"))
        expected = tone_metrics(
            *(
                (old["scores"][k]["distance"], old["scores"][k]["logmel_db"])
                for k in ("baseline", "matched")
            )
        )
        expected.update(trace_equal=1.0, winner_equal=1.0)

        def evaluate(
            ref=reference,
            a=initial,
            b=matched,
            r=row,
            settings=old["initial"],
            t=old["trace"],
        ):
            return {
                **replay_tone(ref, a, b, ctx.inject, r["start_s"], r["duration_s"]),
                **replay_search(
                    settings,
                    t,
                    selected["weights"],
                    selected["budget"],
                    None,
                    ctx.inject,
                ),
            }

        ctx.add(
            "qc-transfer",
            ident,
            expected,
            evaluate,
            [(reference, row["source_sha256"]), (initial, None), (matched, None)],
            quick=False,
        )
