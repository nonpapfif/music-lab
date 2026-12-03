"""Reviewed PR 67 successor receipts for global fallback in regional key gaps."""

from .core import load

REASON = "PR 67 (dad269d): use global key outside regional key windows"
FOLDER = "accuracy-suite/revision4/review-fix"


def effective_schedule(global_key, regional, bars):
    """Independent projection of the documented key-signature contract."""
    if not regional:
        return {"1": global_key} if global_key else {}
    local = {
        bar: window["name"]
        for window in regional
        for bar in range(window["start_bar"], window["end_bar"] + 1)
    }
    result = {}
    previous = None
    for bar in range(1, bars + 1):
        key = local.get(bar, global_key)
        if key != previous:
            result[str(bar)] = key
        previous = key
    return result


def score_schedule(keys):
    from arrangement.score.markings import key_signature

    rows = []
    for bar, key in keys.items():
        signature = key_signature(key) if key else (0, "none")
        if signature is None:
            raise ValueError(f"Invalid reviewed key: {key}")
        rows.append([bar, str(signature[0]), signature[1]])
    return rows


def structure_successor(old, bars):
    keys = effective_schedule(old["global_key"], old["local_key_candidates"], bars)
    result = {**old, "key_changes": keys}
    if "score_keys" in old:
        result["score_keys"] = score_schedule(keys)
    return result


def live_successor(old):
    keys = effective_schedule(old["global_key"], old["regional"], old["bars"])
    xml = score_schedule(keys)
    return {**old, "keys": keys, "xml": [xml if part else [] for part in old["xml"]]}


def differences(old, new, fields, ident):
    changed = {
        key: {"previous": old[key], "successor": new[key]} for key in fields if old[key] != new[key]
    }
    return {"id": ident, "changes": changed} if changed else None


def reviewed_structure(ctx, prior_path, prior, bars):
    path = ctx.root / FOLDER / "structure-key-window-pr67.json"
    receipt = load(ctx.file(path))
    projected = structure_successor(prior, bars)
    if receipt["row"] != projected or receipt["previous_sha256"] != ctx.hashes[str(prior_path)]:
        raise ValueError("Structure successor differs beyond the reviewed PR 67 key signature")
    change = differences(prior, projected, ("key_changes", "score_keys"), "auto")
    if receipt["changes"] != [change]:
        raise ValueError("Structure successor change list differs")
    ctx.record_successor(prior_path, path, receipt["changes"], REASON)
    return receipt["row"]


def reviewed_live(ctx, prior_path, prior):
    path = ctx.root / FOLDER / "live-key-schedules-pr67.json"
    receipt = load(ctx.file(path))
    projected = [live_successor(row) for row in prior]
    changes = [
        change
        for old, new in zip(prior, projected, strict=True)
        if (change := differences(old, new, ("keys", "xml"), old["condition"] + "/" + old["id"]))
    ]
    if (
        receipt["rows"] != projected
        or receipt["changes"] != changes
        or receipt["previous_sha256"] != ctx.hashes[str(prior_path)]
    ):
        raise ValueError("Live key successor differs beyond the reviewed PR 67 key signature")
    ctx.record_successor(prior_path, path, changes, REASON)
    return receipt["rows"]
