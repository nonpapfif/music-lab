"""Guard the human GuitarSet live release refinement and key schedule."""

import json
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

from .core import moved
from .key_successor import reviewed_live, reviewed_printed_live
from .paired_cases import note_metrics, paired_metrics


def release_metrics(row, admitted_equal):
    positive = row["condition"] in ("crowd", "live")
    return {
        **paired_metrics(note_metrics(row["baseline"]), note_metrics(row["candidate"])),
        ("changed" if positive else "negative_changed"): float(row["changed"])
        * (1 if positive else -1),
        "notes_admitted_equal": float(admitted_equal),
    }


def replay_release(row, model, inject):
    from acoustic.media import decode
    from acoustic.note_release import guitar_release_input
    from research.live_transcription_release import evaluated

    baseline = []
    with patch(
        "acoustic.note_release.guitar_release_input",
        side_effect=(lambda x: None) if inject else guitar_release_input,
    ):
        candidate = model.predict(
            decode(moved(row["audio"])), family="guitar", guitar_baseline=baseline
        )
    same = [(n.pitch, n.start, n.score) for n in baseline] == [
        (n.pitch, n.start, n.score) for n in candidate
    ]
    return release_metrics(
        {
            "condition": row["condition"],
            "baseline": evaluated(row, baseline),
            "candidate": evaluated(row, candidate),
            "changed": baseline != candidate,
        },
        same,
    )


def key_payload(row, output, profile):
    from acoustic.analyzer import AudioAnalyzer
    from arrangement.allocation import arrange, parts
    from arrangement.score.clock import ScoreClock
    from arrangement.score.markings import ScoreMarkings
    from arrangement.score.notation import score_xml

    audio = moved(row["audio"])
    source = AudioAnalyzer().analyze(
        audio, output, stems={"guitar": audio}, backend="auto", steps_per_beat=4
    )
    clock = ScoreClock.from_source(source, len(source["timeline"]))
    keys = ScoreMarkings(source, clock).key_changes
    decisions = arrange(source, profile)
    xml = score_xml(
        source["title"],
        source["tempo"],
        list(parts(source, profile, decisions)),
        decisions,
        source,
    )
    schedules = [
        [
            (m.attrib["number"], k.findtext("fifths"), k.findtext("mode"))
            for m in p.findall("measure")
            for k in m.findall("attributes/key")
        ]
        for p in ET.fromstring(xml).findall("part")
    ]
    result = {
        "keys": keys,
        "xml": schedules,
        "global_key": source["key_candidate"],
        "regional": source["local_key_candidates"],
        "bars": len(source["timeline"]),
        "mix_sha256": source["mix_sha256"],
        "ensemble_chords": source["ensemble_chord_candidates"],
    }
    return json.loads(json.dumps(result))


def replay_key(row, output, profile, expected):
    actual = key_payload(row, output, profile)
    return {"key_schedule_equal": float(actual == {k: expected[k] for k in actual})}


def live_release(ctx):
    from acoustic.note_model import SHA256, BasicPitch

    root = ctx.root / "live-transcription"
    rows = ctx.read(root / "release/test-manifest.json")
    receipt = {r["id"]: r for r in ctx.read(root / "review-fix/human-rows.json")}
    prior_keys = root / "review-fix/key-product/rows.json"
    prior = reviewed_live(ctx, prior_keys, ctx.read(prior_keys))
    keys = {(r["id"], r["condition"]): r for r in reviewed_printed_live(ctx, prior)}
    ctx.file(root / "FROZEN.md")
    ctx.file(root / "release/FROZEN.md")
    ctx.file(root / "review-fix/guard-selection.json")
    ctx.file(ctx.assets / "models/basic-pitch/nmp.onnx", SHA256)
    if {
        r["id"] for r in rows if r["split"] == "test" and r["dataset"] == "guitarset"
    } != receipt.keys():
        raise ValueError("Live release holdout differs")
    profile = json.loads(Path("profiles/band-live.json").read_text())

    @lru_cache(maxsize=1)
    def model():
        return BasicPitch()

    for row in rows:
        if row["id"] not in receipt:
            continue
        inputs = [(row["audio"], row["audio_sha256"])]
        ctx.add(
            "guitarset/" + row["condition"],
            row["song"],
            release_metrics(receipt[row["id"]], True),
            lambda r=row: replay_release(r, model(), ctx.inject),
            inputs,
        )
        if row["condition"] in ("clean", "live"):
            old = keys[(row["song"], row["condition"])]
            ctx.add(
                "key-schedule/" + row["condition"],
                row["song"],
                {"key_schedule_equal": 1.0},
                lambda r=row, e=old: replay_key(r, ctx.output / "key" / r["id"], profile, e),
                inputs,
                quick=False,
            )
