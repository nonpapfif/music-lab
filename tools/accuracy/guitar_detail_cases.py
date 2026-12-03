"""Gate the frozen guitar FX detail estimator without model refitting."""

from .core import load
from .tone_cases import guitar_numeric_metrics


def detail_metrics(truth, pred):
    from guitar_fx import CLASSES, NUMERIC
    from research.guitar_fx_round2_fit import PRESENCE
    from research.guitar_fx_round3 import TOLS

    result = {}
    for k in PRESENCE:
        if k in truth:
            result[f"{'negative' if truth[k] == 'none' else 'positive'}/{k}"] = float(
                pred.get(k) == truth[k]
            )
    for k in CLASSES:
        if k in truth:
            result[f"class/{k}/{truth[k]}"] = float(pred.get(k) == truth[k])
    tolerances = {k: v for k, v in TOLS.items() if k in NUMERIC}
    result.update(guitar_numeric_metrics(truth, pred, tolerances, NUMERIC))
    if "amp_gain_fraction" in truth:
        error = (
            abs(pred["amp_gain_fraction"] - truth["amp_gain_fraction"])
            if "amp_gain_fraction" in pred
            else None
        )
        result["negative_mae/amp_gain_fraction"] = -error if error is not None else None
        result["within/amp_gain_fraction"] = float(
            error is not None and error <= TOLS["amp_gain_fraction"]
        )
        result["predicted/amp_gain_fraction"] = float(error is not None)
    return result


def paired_detail(truth, before, after):
    off, on = detail_metrics(truth, before), detail_metrics(truth, after)
    return {
        **{f"on/{k}": v for k, v in on.items()},
        **{
            f"gain/{k.replace('/', '_')}": None
            if v is None or off[k] is None
            else v - off[k]
            for k, v in on.items()
        },
    }


def detail_replay(row, old_model, detail, inject):
    from research.guitar_fx_round3 import compare, measure

    actual = compare(
        row if "features" in row or "error" in row else measure(row), old_model, detail
    )
    return paired_detail(
        row["truth"], actual["v2"], actual["v2"] if inject else actual["detail"]
    )


def guitar_detail(ctx):
    from research.guitar_fx_round3 import with_gain_probe

    root = ctx.root / "guitar-fx-3"
    detail = load(
        ctx.file(
            root / "detail-model.json",
            "f7cb73292e8dfc88192ee401e10028c4fb280a04769422c28d2effe80ed6dfec",
        )
    )
    model = with_gain_probe(
        ctx.read(ctx.root / "guitar-fx/round2/models/selected-model.json")
    )
    rows = {r["id"]: r for r in ctx.read(root / "features-test.json")}
    for group in ("test", "idmt", "egfx", "marshall"):
        for old in ctx.read(root / f"{group}-items.json"):
            if old["split"] != "test":
                raise ValueError("Guitar FX detail includes non-test data")
            row = (
                rows[old["id"]]
                if group == "test"
                else {
                    k: v
                    for k, v in old.items()
                    if k not in ("v2", "detail") and v is not None
                }
            )
            if group == "marshall":
                row["start_s"] = int(old["id"].rsplit(":", 1)[1])
            if row["truth"] != old["truth"]:
                raise ValueError("Guitar FX detail reference differs")
            cohort = "detail/" + old["domain"]
            ctx.fast_limits[cohort] = 12
            ctx.add(
                cohort,
                old["id"],
                paired_detail(old["truth"], old["v2"], old["detail"]),
                lambda r=row: detail_replay(r, model, detail, ctx.inject),
                [(old["path"], None)],
            )
