"""Exercise the live ensemble's real blend without launching either separator."""

from pathlib import Path
from unittest.mock import patch

from .core import digest, load
from .paired_cases import paired_metrics


def blend_metrics(before, after, guitar, route):
    fields = ("sdr_db", "si_sdr_db")
    return {
        **paired_metrics({k: before[k] for k in fields}, {k: after[k] for k in fields}),
        "guitar_unchanged": float(guitar),
        "route_equal": float(route),
    }


def replay_blend(source, reference, sw, mega, output, inject):
    import numpy as np
    import soundfile as sf
    from research.live_round2 import delivered, score
    from research.separation_benchmark import read_audio
    from stem_separation import bundle

    frames = sf.info(source).frames
    ref = read_audio(reference, frames)
    baseline = delivered(read_audio(sw / "piano.wav", frames))
    if inject:
        return blend_metrics(score(ref, baseline), score(ref, baseline), True, False)
    output.mkdir(parents=True)

    def saved_extract(_source, _staging, model_id, targets, _sha):
        if model_id == "bs-roformer-sw-fixed-installed":
            folder = sw
            assert set(targets) == {"guitar", "piano"}
        elif model_id == "mvsep-mega-53":
            folder = mega
            assert set(targets) == {"keys"}
        else:
            raise ValueError("Unexpected separator request")
        return {name: folder / (name + ".wav") for name in targets}, {"id": model_id}

    # The predecessor evaluates the float64 blend before WAV serialization.
    # Capture that exact argument and also verify the written float32 samples.
    with (
        patch.object(bundle, "_extract", side_effect=saved_extract),
        patch.object(bundle.sf, "write", wraps=sf.write) as writer,
    ):
        paths, evidence = bundle._extract_live_profile(
            source, output, ["guitar", "keys"], digest(source)
        )
    if writer.call_count != 1:
        raise ValueError("Unexpected live blend write count")
    target, wave, rate = writer.call_args.args
    if Path(target) != paths["keys"] or rate != sf.info(source).samplerate:
        raise ValueError("Live blend clock differs")
    persisted = read_audio(paths["keys"], frames)
    if not np.array_equal(persisted, wave.astype(np.float32)):
        raise ValueError("Live blend WAV does not preserve float32 samples")
    return blend_metrics(
        score(ref, baseline),
        score(ref, delivered(wave)),
        digest(paths["guitar"]) == digest(sw / "guitar.wav"),
        evidence["routes"]["keys"]
        == "sw-piano-delivery-gain-and-mega-keys-equal-average"
        and evidence["routes"]["guitar"] == "sw",
    )


def live_separation(ctx):
    for version in ("round2", "round2c"):
        root = ctx.root / "separation-sdr" / version
        frozen = ctx.read(root / "frozen-rendered.json")
        manifest = load(
            ctx.file(root / "frozen-dataset.json", frozen["dataset_sha256"])
        )
        policy = ctx.read(root / "confirmed-policy.json")
        ctx.file(root / "test-summary.json", policy["test_summary_sha256"])
        if version == "round2" and policy["confirmed"] != {
            "guitar": "sw",
            "keys": "sw-mega-50",
        }:
            raise ValueError("Live ensemble policy differs")
        for row in manifest["tracks"]:
            if row["split"] != "test":
                continue
            ident = row["track"]
            run = root / "runs/test" / ident
            folder = root / "rendered/test" / ident
            condition = load(
                ctx.file(
                    folder / "conditions.json",
                    frozen["render_receipts"]["test/" + ident],
                )
            )
            source = folder / "mixture.wav"
            reference = folder / "keys.wav"
            old = ctx.read(run / "scores.json")
            if old["source_sha256"] != condition["output_sha256"]["mixture.wav"]:
                raise ValueError("Live conditions source differs from score")
            sw = run / "bs-roformer-sw-fixed-installed"
            mega = run / "mvsep-mega-53"
            inputs = [
                (source, old["source_sha256"]),
                (reference, condition["output_sha256"]["keys.wav"]),
            ]
            for component, targets in ((sw, ("piano", "guitar")), (mega, ("keys",))):
                raw = ctx.read(component / "raw-manifest.json")
                if raw["input_sha256"] != old["source_sha256"]:
                    raise ValueError("Saved component uses a different recording")
                hashes = ctx.read(component / "raw-files.json")
                inputs.extend((component / (t + ".wav"), hashes[t]) for t in targets)
            metrics = old["scores"]["keys"]
            expected = blend_metrics(metrics["sw"], metrics["sw-mega-50"], True, True)
            cohort = version + ("/synth-active" if row["synth_active"] else "/no-synth")
            ctx.add(
                cohort,
                ident,
                expected,
                lambda s=source, r=reference, a=sw, b=mega, v=version, i=ident: (
                    replay_blend(s, r, a, b, ctx.output / v / i, ctx.inject)
                ),
                inputs,
                quick=version == "round2" and row["synth_active"],
            )
