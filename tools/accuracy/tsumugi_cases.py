"""Optional heavyweight Studio specialist routes on frozen Slakh ground truth."""

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from .paired_cases import note_metrics, paired_metrics


def specialist_metrics(before, after, route):
    return {
        **paired_metrics(note_metrics(before), note_metrics(after)),
        "route_equal": float(route),
    }


def octave_fold(notes):
    return [{**note, "pitch": note["pitch"] % 12} for note in notes]


def folded_metrics(reference, before, after):
    """Score pitch class and timing without choosing a disputed reference octave."""
    from research.transcription_gt.metrics import score

    def folded(notes):
        scores = score(octave_fold(reference), octave_fold(notes))
        return {f"folded_{key}": value for key, value in note_metrics(scores).items()}

    return paired_metrics(folded(before), folded(after))


def clipped_notes(notes, duration):
    return [
        {**note, "end": min(note["end"], duration)}
        for note in notes
        if note["start"] < min(note["end"], duration)
    ]


def stock_notes(receipt, duration):
    return clipped_notes(
        [
            {"pitch": n["pitch"], "start": n["start_seconds"], "end": n["end_seconds"]}
            for n in receipt["notes"]
        ],
        duration,
    )


def bass_expected(ctx, item, stock, baseline, prior):
    from research.transcription_gt.metrics import score

    # The frozen stock Basic Pitch note receipt uses the same bass/default decoder.
    raw = ctx.root / "transcription-gt/runs/slakh/basic" / item["id"]
    before = clipped_notes(ctx.read(raw / "frame=0.29,onset=0.52,min=7.json"), item["duration"])
    after = stock_notes(stock, item["duration"])
    reference = item["reference"]
    if (
        note_metrics(score(reference, before)) != note_metrics(baseline)
        or note_metrics(score(reference, after)) != note_metrics(prior)
    ):
        raise ValueError("Bass folded-score inputs do not reproduce the raw predecessor")
    return folded_metrics(reference, before, after)


def replay_specialist(item, family, model, output, inject):
    from acoustic.analyzer import AudioAnalyzer
    from acoustic.media import decode
    from research.transcription_gt.metrics import score

    audio = Path(item["source"])
    reference = item["reference"]
    duration = item["duration"]
    baseline = clipped_notes(
        [asdict(n) for n in model.predict(decode(audio), family=family)], duration
    )
    before = score(reference, baseline)
    if inject:
        return specialist_metrics(before, before, False) | (
            folded_metrics(reference, baseline, baseline) if family == "bass" else {}
        )
    result = AudioAnalyzer().analyze(
        audio,
        output,
        stems={family: audio},
        backend="auto",
        bpm=120,
        first_downbeat=0,
        steps_per_beat=4,
        **{f"tsumugi_{family}": True},
    )
    track = result["tracks"][0]
    notes = clipped_notes(track["model_notes"], duration)
    route = (
        track["transcription_backend"] == "tsumugi_and_spectrum"
        and track["midi_kind"] == "raw_model_spans"
        and track["sha256"] == item["source_sha256"]
    )
    return specialist_metrics(before, score(reference, notes), route) | (
        folded_metrics(reference, baseline, notes) if family == "bass" else {}
    )


def tsumugi(ctx):
    from acoustic.note_model import SHA256, BasicPitch
    from research.transcription_gt.separated import category

    root = ctx.root / "transcription-gt"
    base = {
        (r["dataset"], r["id"]): r
        for r in ctx.read(root / "current-master-8dc32be/per-item.json")
    }
    ctx.file(ctx.assets / "models/basic-pitch/nmp.onnx", SHA256)
    ctx.file(
        ctx.assets / "models/transcription/bass_v2.pth",
        "807eedb409c77a710357d57c9e47d17821c4518db3b09c78d8dabd205a2b604a",
    )
    ctx.file(
        ctx.assets / "models/transcription/other_v1_5.pth",
        "e836d5b30a29ad2301726aedb9ae348db927fbb4813359cdfb2e304ba3084501",
    )
    for name in ("infer.py", "../inference/windowed.py", "../inference/types.py"):
        ctx.file(
            (
                ctx.assets / "vendor/tsumugi/instrument_agnostic_amt/amt/cli" / name
            ).resolve()
        )

    @lru_cache(maxsize=1)
    def model():
        return BasicPitch()

    for corpus in ("slakh", "slakh-synth", "slakh-keys"):
        raw = root / "runs" / corpus / "tsumugi"
        old = {
            r["id"]: r
            for r in ctx.read(raw / "per-item.json")
            if r["split"] == "test" and r["setting"] == "0.0"
        }
        for item in ctx.read(root / (corpus + "-manifest.json")):
            if item["split"] != "test" or item["part"] == "guitar":
                continue
            kind = category(item)
            family = (
                "synth"
                if kind.startswith("synth")
                else "keys"
                if kind in ("piano", "organ")
                else kind
            )
            ident = item["id"]
            prior = old[ident]
            baseline = base[(item["dataset"], ident)]
            stock = ctx.read(raw / ident / "bias-0.0.json")
            if stock["identity"]["source_sha256"] != item["source_sha256"]:
                raise ValueError("Tsumugi receipt belongs to another source")
            expected = specialist_metrics(baseline, prior, True)
            if family == "bass":
                expected.update(bass_expected(ctx, item, stock, baseline, prior))
            ctx.add(
                kind,
                ident,
                expected,
                lambda r=item, f=family: replay_specialist(
                    r, f, model(), ctx.output / f / r["id"], ctx.inject
                ),
                [(item[k], item[k + "_sha256"]) for k in ("source", "label")],
                quick=False,
            )
