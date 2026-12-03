"""Re-run the real raw-transcription entry on frozen SW Fixed bundles."""

from contextlib import nullcontext
from unittest.mock import patch

from .core import load
from .paired_cases import note_metrics, paired_metrics


def replay_mix(row, manifest, output, checkpoint, inject):
    from research.transcription_gt.metrics import score
    from stem_transcription import transcribe_stems

    arms = []
    route = 0.0
    for on in (False, True):
        context = (
            nullcontext()
            if on and not inject
            else patch("stem_transcription.sw_guitar_stems", return_value={})
        )
        with context:
            result = transcribe_stems(
                manifest,
                None,
                ["guitar"],
                output / ("on" if on else "off"),
                "basic-pitch",
                checkpoint,
            )
        layer = load(result)["layers"][0]
        if on:
            route = float(layer.get("guitar_from_mix") is True)
        notes = load(result.parent / layer["notes"]["path"])["notes"]
        estimates = [
            {"pitch": n["pitch"], "start": n["start_seconds"], "end": n["end_seconds"]}
            for n in notes
        ]
        arms.append(note_metrics(score(row["reference"], estimates)))
    return {**paired_metrics(*arms), "route_equal": route}


def guitar_mix(ctx):
    from acoustic.note_model import SHA256

    root = ctx.root / "guitar-mix-notes"
    rows = [r for r in ctx.read(root / "frozen.json")["items"] if r["split"] == "test"]
    receipt = {r["id"]: r for r in ctx.read(root / "results-test.json")}
    product = {
        r["id"]: r for r in ctx.read(root / "merge-pr61/eval/product-verification.json")
    }
    checkpoint = ctx.file(ctx.assets / "models/basic-pitch/nmp.onnx", SHA256)
    if {r["id"] for r in rows} != receipt.keys() or receipt.keys() != product.keys():
        raise ValueError("Separated guitar holdout differs")
    for row in rows:
        ident = row["id"]
        old = receipt[ident]
        manifest = root / "review-fix-pr58/raw-holdout" / ident / "bundle/manifest.json"
        bundle = ctx.read(manifest)
        if bundle["stems"]["guitar"]["sha256"] != product[ident]["guitar_sha256"]:
            raise ValueError("Guitar provenance differs from receipt")
        inputs = [(row["label"], row["label_sha256"])]
        inputs.extend(
            (manifest.parent / s["path"], s["sha256"]) for s in bundle["stems"].values()
        )
        layer = bundle["layer_map"]
        inputs.append((manifest.parent / layer["path"], layer["sha256"]))
        expected = {
            **paired_metrics(
                note_metrics(old["baseline"]), note_metrics(old["candidate"])
            ),
            "route_equal": 1.0,
        }
        ctx.add(
            row["cohort"],
            ident,
            expected,
            lambda r=row, m=manifest: replay_mix(
                r, m, ctx.output / r["id"], checkpoint, ctx.inject
            ),
            inputs,
        )
