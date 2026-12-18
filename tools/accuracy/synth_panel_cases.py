"""Replay PR 77's frozen paired synth panel through the automatic Studio route."""

from dataclasses import asdict
from functools import cache
from pathlib import Path
from unittest.mock import patch

from .alias_cases import midi_semantics, normalized_source
from .core import digest, load, moved
from .paired_cases import paired_metrics
from .studio_cases import basic_model, note_inputs, raw_metrics
from .tsumugi_cases import clipped_notes


def panel_metrics(before, after, route):
    return {
        **{f"off/{k}": v for k, v in raw_metrics(before).items()},
        **paired_metrics(raw_metrics(before), raw_metrics(after)),
        "route_equal": float(route),
    }


def analyze(item, output, checkpoint_sha256, alias="synth", inject=False):
    from acoustic.analyzer import AudioAnalyzer

    source = moved(item["source"])
    result = AudioAnalyzer().analyze(
        source,
        output,
        stems={alias: source},
        backend="auto",
        bpm=item["bpm"],
        first_downbeat=0,
        steps_per_beat=4,
        **({"tsumugi_synth": False} if inject else {}),
    )
    track = result["tracks"][0]
    worker = output / "audio" / f"{alias}-tsumugi.json"
    identity = load(worker)["identity"] if worker.is_file() else {}
    midi_kind = "raw_model_spans" if track["model_notes"] else "quantized_source_candidates"
    route = (
        result.get("synth_transcription_status") == "tsumugi_selected"
        and track["name"] == alias
        and track["transcription_backend"] == "tsumugi_and_spectrum"
        and track["midi_kind"] == midi_kind
        and track["sha256"] == item["source_sha256"]
        and identity.get("part") == "keyboard"
        and identity.get("source_sha256") == item["source_sha256"]
        and identity.get("model_sha256") == checkpoint_sha256
        and identity.get("worker_sha256")
        == digest(
            Path(__file__).resolve().parents[2] / "studio/musiccopy/transcription/audio_worker.py"
        )
    )
    return result, route


def replay(item, output, checkpoint_sha256, inject):
    from acoustic.media import decode
    from research.transcription_gt.metrics import score

    before = clipped_notes(
        [asdict(n) for n in basic_model().predict(decode(moved(item["source"])), family="synth")],
        item["duration"],
    )
    result, route = analyze(item, output, checkpoint_sha256, inject=inject)
    after = clipped_notes(result["tracks"][0]["model_notes"], item["duration"])
    return panel_metrics(score(item["reference"], before), score(item["reference"], after), route)


def synth_panel(ctx):
    from acoustic.transcription_instruments import SOURCE_FAMILIES
    from research.transcription_gt.metrics import score
    from research.transcription_gt.synth_panel import items

    root = ctx.root / "synth-panel"
    manifest_path = ctx.file(
        root / "frozen.json",
        "8775c5b0a4b99a50be307ff05c5171967eac0edf0f096be2d436b5878c511447",
    )
    manifest = load(manifest_path)
    separated = ctx.file(
        root / "separated.json",
        "b7487755ba0b4c71b4f8238cbe5fdb305290ea75c6da8e25c2d43b91ed9a07ac",
    )
    ctx.file(root / "FROZEN.md", manifest["protocol_sha256"])
    ctx.file(root / "assets.json", manifest["assets_sha256"])
    ctx.file(root / "bundle/manifest.json", load(separated)["bundle_sha256"])
    ctx.file(ctx.assets / "models/basic-pitch/nmp.onnx", manifest["basic_sha256"])
    checkpoint = manifest["tsumugi_sha256"]
    ctx.file(ctx.assets / "models/transcription/other_v1_5.pth", checkpoint)
    vendor = ctx.assets / "vendor/tsumugi/instrument_agnostic_amt/amt"
    for name in (
        "cli/infer.py",
        "inference/windowed.py",
        "inference/types.py",
        "inference/audio.py",
    ):
        ctx.file(vendor / name)
    prior = load(
        ctx.file(
            root / "results.json",
            "9e639f5870b1be34a5fdebc76c294202018ef3efad753c63b1c5077834138670",
        )
    )
    from research.transcription_gt import synth_panel as panel

    original = panel.verify

    def verify(path, sha256):
        return original(moved(path), sha256)

    with patch.object(panel, "verify", verify):
        frozen = items(root)
    rows = {row["case"]: row for row in prior["rows"]}
    if (
        len(rows) != len(prior["rows"])
        or rows.keys() != {item["case"] for item in frozen}
        or prior["frozen_sha256"] != digest(manifest_path)
        or prior["separated_sha256"] != digest(separated)
    ):
        raise ValueError("Panel results do not match the frozen selection")
    for item in frozen:
        case = item["case"]
        row = rows[case]
        if {k: v for k, v in row.items() if k != "metrics"} != item:
            raise ValueError(f"Panel receipt item changed: {case}")
        for model in ("basic", "tsumugi"):
            receipt = ctx.read(root / model / f"{case}.json")
            if (
                receipt["source_sha256"] != item["source_sha256"]
                or score(item["reference"], receipt["notes"]) != row["metrics"][model]
            ):
                raise ValueError(f"Panel score receipt changed: {model}/{case}")
        ctx.add(
            item["condition"] + "/" + item["class"],
            case,
            panel_metrics(row["metrics"]["basic"], row["metrics"]["tsumugi"], True),
            lambda i=item: replay(i, ctx.output / i["case"], checkpoint, ctx.inject),
            note_inputs(item),
            quick=False,
        )

    # Check all currently supported synth aliases on the same frozen synth audio.
    # The fixture is picked by case ID, without looking at its model scores.
    fixture = min((i for i in frozen if i["condition"] == "clean"), key=lambda i: i["case"])

    @cache
    def projection(alias):
        output = ctx.output / "aliases" / alias
        doc, route = analyze(fixture, output, checkpoint, alias, ctx.inject)
        midi = midi_semantics(output / doc["tracks"][0]["midi_path"], alias, "synth")
        return (normalized_source(doc, alias, "synth"), midi), route

    for alias in sorted(
        {
            "synth",
            *(
                name.replace(" ", "-")
                for name, family in SOURCE_FAMILIES.items()
                if family == "synth"
            ),
        }
    ):

        def compare(name=alias):
            reference, reference_route = projection("synth")
            actual, route = projection(name)
            return {
                "route_equal": float(route and reference_route),
                "parity": float(reference == actual),
            }

        ctx.add(
            "automatic-alias",
            alias,
            {"route_equal": 1.0, "parity": 1.0},
            compare,
            note_inputs(fixture),
            quick=False,
        )
