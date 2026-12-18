"""Run the real song-agent integration and its standalone producer comparisons."""

import json
from unittest.mock import patch

from .core import remapped


def song_agent(ctx):
    import song_agent_arrangement_eval as arrangement
    import song_agent_eval as notes

    root = ctx.root / "song-agent"
    prior = root / "parity-tempo-source-b74d608"
    ctx.fast_limits["arrangement"] = 2  # Both held-out arrangements protect the non-band gain.
    # All five are inexpensive and must cover both guitar and synth integration.
    ctx.fast_limits["notes"] = 5

    def compact(row):
        result = {"parity": float(row.get("equal", False))}
        if row.get("status") != "complete":
            return result
        if row["type"] == "notes":
            for key in ("onset", "onset_offset"):
                result[key] = row["integrated"][key]["f1"]
        else:
            result["accuracy"] = row["accuracy"]
            if row["type"] == "vocal_fx":
                for key, truth in row["truth"].items():
                    result[f"{'positive' if truth else 'negative'}/{key}"] = float(
                        row["integrated"].get(key) == truth
                    )
        return result

    # Use the exact frozen selection, not the convenience selector from a later revision.
    for item in ctx.read(prior / "frozen-selection.json"):
        baseline = ctx.read(prior / item["id"] / "comparison.json")
        inputs = [
            (item["path"], baseline["source"]["sha256"]),
            (ctx.assets / "models/basic-pitch/nmp.onnx", None),
            (ctx.root / "guitar-fx/guitar_fx_model.json", None),
        ]
        if "label_sha256" in item:
            inputs.append((item["label"], item["label_sha256"]))
        if "calibration" in item:
            inputs.append((item["calibration"], None))

        def evaluate(i=item):
            if not ctx.inject or i["type"] != "key":
                row = notes.evaluate_item(remapped(i), ctx.root, ctx.output, ctx.assets)
            else:
                # Damage only the fresh standalone key report, never a frozen receipt.
                direct = notes.direct

                def wrong_key(*args, **kwargs):
                    path = direct(*args, **kwargs)
                    data = json.loads(path.read_text())
                    data["key_candidate"] = (
                        "C major" if data["key_candidate"] != "C major" else None
                    )
                    path.write_text(json.dumps(data))
                    return path

                with patch.object(notes, "direct", wrong_key):
                    row = notes.evaluate_item(remapped(i), ctx.root, ctx.output, ctx.assets)
            return compact(row)

        ctx.add(item["type"], item["id"], compact(baseline), evaluate, inputs)

    def compact_arrangement(row):
        result = {"parity": float(row["equal"]), "physical_violations": -len(row["violations"])}
        for group in ("core", "nonband"):
            counts = row["integrated"][group]
            result[f"{group}/f1"] = (
                2 * counts["50ms_matches"] / (counts["reference"] + counts["estimated"])
            )
        return result

    prior = root / "arrangement-parity-tempo-source-b74d608/summary.json"
    for row in ctx.read(prior)["items"]:
        inputs = [
            (p["path"], p["sha256"]) for p in [row["source"], row["label"], *row["source_stems"]]
        ]
        inputs.extend(
            [
                (ctx.assets / "models/basic-pitch/nmp.onnx", None),
                (ctx.root / "guitar-fx/guitar_fx_model.json", None),
            ]
        )

        def evaluate(r=row):
            result = compact_arrangement(
                arrangement.evaluate(ctx.root, ctx.assets, ctx.output, r["track"], r["bpm"])
            )
            if ctx.inject:
                # Restore the historical non-band score without disturbing parity.
                result["nonband/f1"] = compact_arrangement(r)["nonband/f1"]
            return result

        ctx.add("arrangement", row["track"], compact_arrangement(row), evaluate, inputs)

    from .song_round2_cases import song_round2

    song_round2(ctx)
