"""Replay the shipped separated-Tune calibration on original held-out phrases."""

from pathlib import Path

from .core import load


def tune_metrics(truth, pred, present, equal, route):
    expected = bool(truth["tune"])
    result = {
        f"{'positive' if expected else 'negative'}/tune": float(expected == present),
        "other_effects_equal": float(equal),
        "route_equal": float(route),
    }
    if "tune_strength" in truth:
        result["negative_mae/attack"] = -abs(
            pred["tune_strength"] - truth["tune_strength"]
        )
    return result


def paired_tune(truth, before, after, before_present, after_present, equal, route):
    result = tune_metrics(truth, after, after_present, equal, route)
    target = bool(truth["tune"])
    result["gain/presence_hit"] = float(after_present == target) - float(
        before_present == target
    )
    if "tune_strength" in truth:
        result["gain/negative_mae_attack"] = abs(
            before["tune_strength"] - truth["tune_strength"]
        ) - abs(after["tune_strength"] - truth["tune_strength"])
    return result


def tune_replay(row, model, inject):
    from vocal_fx import analyze, read_audio

    audio = read_audio(Path(row["audio"]), 0, 30)
    off = analyze(
        audio, model["base"], key=row.get("key"), key_mode=row.get("key_mode", "major")
    )
    on = analyze(
        audio,
        model["base"] if inject else model,
        key=row.get("key"),
        key_mode=row.get("key_mode", "major"),
    )
    equal = all(
        {k: v for k, v in off[key].items() if k not in ("tune", "tune_strength")}
        == {k: v for k, v in on[key].items() if k not in ("tune", "tune_strength")}
        for key in ("estimates", "presence")
    )
    return paired_tune(
        row["truth"],
        off["estimates"],
        on["estimates"],
        off["presence"]["tune"],
        on["presence"]["tune"],
        equal,
        on["schema"] == 4,
    )


def vocal_tune(ctx):
    root = ctx.root / "vocal-fx-2"
    model = load(
        ctx.file(
            root / "calibration-tune-separated-v4.json",
            "86f523334f23f52b8a6cd24e3875e6a46dbcd736c89c54565e0ef7393f3a0591",
        )
    )
    ctx.file(root / "review-fix-product-parity.log")
    prior = {
        r["label"]: r
        for r in ctx.read(root / "test-v4-items.json")
        if r["domain"] == "separated"
    }
    ctx.fast_limits["tune-separated"] = 8
    seen = set()
    for path in sorted((root / "features/test/separated").rglob("*.json")):
        row = ctx.read(path)
        if row["label"] not in prior or row["split"] != "test":
            continue
        old = prior[row["label"]]
        if any(
            row["truth"].get(k) != old["truth"].get(k)
            for k in ("tune", "tune_strength")
        ):
            raise ValueError("Separated Tune label differs from receipt")
        seen.add(row["label"])
        expected = paired_tune(
            row["truth"],
            old["before"],
            old["after"],
            old["before"]["tune"] >= model["base"]["thresholds"]["tune"],
            old["after"]["tune"] >= model["thresholds"]["tune"],
            True,
            True,
        )
        ctx.add(
            "tune-separated",
            str(path.relative_to(root)),
            expected,
            lambda r=row: tune_replay(r, model, ctx.inject),
            [(row[k], row[k + "_sha256"]) for k in ("audio", "label", "source")],
        )
    if seen != prior.keys() or len(seen) != 72:
        raise ValueError("Separated Tune holdout differs")
