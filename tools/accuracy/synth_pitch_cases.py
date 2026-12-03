"""Paired synth pitch ranker and guarded combined decoder regression cases."""

from functools import lru_cache
from hashlib import sha256

from .core import load
from .paired_cases import paired_metrics


def synth_metrics(row):
    return {
        "onset_f1": row["onset_f1"],
        "offset_f1": row["offset_f1"],
        "negative_register_mae": None
        if row["register_mae"] is None
        else -row["register_mae"],
    }


def replay_synth(item, baseline, model, *, pad_guard=False):
    from research.synth_pitch import item_audio, pitch_metrics, spans

    wave = item_audio(item)
    reference = spans(item["reference"])
    before = baseline(wave, item)
    after = model.predict(wave, family="synth")
    result = paired_metrics(
        synth_metrics(pitch_metrics(reference, before)),
        synth_metrics(pitch_metrics(reference, after)),
    )
    if pad_guard:
        result["pad_unchanged"] = float(before == after)
    return result


def synth_pitch(ctx):
    from acoustic.note_model import SHA256, BasicPitch
    from stem_transcription import transcribe_stems

    root = ctx.root / "synth-pitch"
    combined = ctx.root / "synth-pitch-2"
    ctx.file(root / "FROZEN.md")
    ctx.file(root / "ROUND3-FROZEN.md")
    ctx.file(
        root / "calibration.json",
        "3b3dedfb09f2f72bfcbfb17113a78624d13ab136246c1cfd9be29c9f003fe9e8",
    )
    ctx.file(combined / "FROZEN.md")
    ctx.file(combined / "GUARD-FROZEN.txt")
    ctx.file(
        combined / "guarded/calibration.json",
        "1967be0add885d83ca0800742bf01ac5ad2eb888cf046c4d30eac474057fd53b",
    )
    checkpoint = ctx.file(ctx.assets / "models/basic-pitch/nmp.onnx", SHA256)

    @lru_cache(maxsize=3)
    def model(route):
        return BasicPitch(
            synth_pitch_ranker=route == "ranker",
            synth_pitch_combined=route == "combined",
        )

    defaults = {}

    def baseline(wave, item):
        key = (
            item["source_sha256"],
            item.get("offset"),
            item.get("duration"),
            item["condition"].endswith(("-separated", "-mixture")),
        )
        if key not in defaults:
            defaults[key] = model("off").predict(wave, family="synth")
        return defaults[key]

    for route, folder, manifest, group in (
        ("ranker", root / "test-product", root / "test-base/manifest.json", "primary"),
        (
            "ranker",
            root / "verified-product",
            root / "verified-base/manifest.json",
            "verified",
        ),
        (
            "ranker",
            root / "round3-product",
            root / "round3-base/manifest.json",
            "round3",
        ),
        (
            "combined",
            combined / "guard-diagnostic",
            combined / "test-cache/manifest.json",
            "prior",
        ),
        (
            "combined",
            combined / "guard-human-diagnostic",
            combined / "human-cache/manifest.json",
            "human",
        ),
        (
            "combined",
            combined / "fresh-evaluation",
            combined / "fresh-cache/manifest.json",
            "fresh",
        ),
        (
            "combined",
            combined / "guard-separated-evaluation",
            combined / "separated-cache/manifest.json",
            "separated",
        ),
    ):
        items = ctx.read(manifest)
        # The independent test split is unchanged. The expensive inherited
        # Round 3 repeat stress conditions use the planned fixed half.
        halves = {}
        for condition in (
            "mf-round3-clean",
            "mf-round3-mixture",
            "mf-round3-separated",
        ):
            rows = sorted(
                (r for r in items if r["condition"] == condition),
                key=lambda r: sha256(r["id"].encode()).hexdigest(),
            )
            halves[condition] = {r["id"] for r in rows[: (len(rows) + 1) // 2]}
        for item in items:
            if (
                item["condition"] in halves
                and item["id"] not in halves[item["condition"]]
            ):
                continue
            if item["split"] != "test":
                raise ValueError("Synth pitch receipt includes non-test data")
            prior = ctx.read(folder / f"{item['id']}.json")
            if prior["item"] != item:
                raise ValueError("Synth pitch item differs from frozen manifest")
            condition = item["condition"]
            if condition == "slakh":
                condition += "-" + item["family"]
            cohort = f"{route}/{group}/{condition}"
            ctx.fast_limits[cohort] = 1
            quick = (
                group == "primary"
                and condition in ("slakh-lead", "slakh-pad", "mf-clean")
                if route == "ranker"
                else group == "fresh"
                and condition
                in (
                    "slakh-lead",
                    "slakh-pad",
                    "slakh-keys",
                    "surge-clean",
                    "dexed-clean",
                )
                or group == "human"
            )
            pad = group == "fresh" and condition == "slakh-pad"
            expected = paired_metrics(
                synth_metrics(prior["base"]), synth_metrics(prior["candidate"])
            )
            if pad:
                expected["pad_unchanged"] = 1.0

            def evaluate(r=item, mode=route, guard=pad):
                return replay_synth(
                    r, baseline, model("off" if ctx.inject else mode), pad_guard=guard
                )

            ctx.add(
                cohort,
                item["id"],
                expected,
                evaluate,
                [(item[k], item[k + "_sha256"]) for k in ("source", "label")],
                quick=quick,
            )

    # Reuse the original, hash-bound raw CLI fixture to verify the flag really
    # reaches the production decoder and appears in the output manifest.
    manifest = root / "raw-cli-input/stems.json"
    bundle = ctx.read(manifest)
    inputs = [
        (manifest.parent / r["path"], r["sha256"]) for r in bundle["stems"].values()
    ]
    inputs.append(
        (manifest.parent / bundle["layer_map"]["path"], bundle["layer_map"]["sha256"])
    )
    for route, receipt in (
        ("ranker", root / "raw-cli-ranker"),
        ("combined", combined / "cli-guarded"),
    ):
        old = ctx.read(receipt / "synth.notes.json")["notes"]
        flag = f"synth_pitch_{route}"

        def route_replay(mode=route, key=flag, previous=old):
            options = {} if ctx.inject else {key: True}
            result = transcribe_stems(
                manifest,
                None,
                ["synth"],
                ctx.output / ("route-" + mode),
                "basic-pitch",
                checkpoint,
                **options,
            )
            doc = load(result)
            notes = load(result.parent / "synth.notes.json")["notes"]
            return {
                "route_equal": float(doc["transcription"].get(key) is True),
                "notes_equal": float(notes == previous),
            }

        ctx.add(
            route + "/cli-route",
            route,
            {"route_equal": 1.0, "notes_equal": 1.0},
            route_replay,
            inputs,
        )
