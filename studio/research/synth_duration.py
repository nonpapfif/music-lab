"""Measure note releases on the frozen Slakh keyboard and synth manifests."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from acoustic.note_model import NoteSpan

Record = dict[str, Any]


def pairs(reference: list[NoteSpan], estimate: list[NoteSpan]) -> list[tuple[NoteSpan, NoteSpan]]:
    """Maximum-cardinality exact pitch/onset matching; minimize onset error on ties."""
    matched: list[tuple[NoteSpan, NoteSpan]] = []
    for p in sorted({n.pitch for n in reference} & {n.pitch for n in estimate}):
        r = [n for n in reference if n.pitch == p]
        e = [n for n in estimate if n.pitch == p]
        error = np.abs(np.array([n.start for n in r])[:, None] - [n.start for n in e])
        valid = error <= 0.05
        rows, cols = linear_sum_assignment(np.where(valid, error, 1 + min(len(r), len(e))))
        matched.extend((r[i], e[j]) for i, j in zip(rows, cols) if valid[i, j])
    return matched


def overlap(reference: list[NoteSpan], estimate: list[NoteSpan]) -> float:
    """Pitch-time intersection over union, including misses and false positives."""
    tracks: dict[int, list[tuple[float, int, int]]] = defaultdict(list)
    for side, notes in enumerate((reference, estimate)):
        for n in notes:
            tracks[n.pitch].extend([(n.start, side, 1), (n.end, side, -1)])
    intersection = union = 0.0
    for edges in tracks.values():
        active = [0, 0]
        previous = edges[0][0]
        for t, side, change in sorted(edges):
            intersection += (t - previous) * bool(all(active))
            union += (t - previous) * bool(any(active))
            active[side] += change
            previous = t
    return intersection / union if union else 0.0


def measure(reference: list[NoteSpan], estimate: list[NoteSpan]) -> Record:
    """Measure exact one-to-one onset and offset F1 and conditional duration error."""
    matched = pairs(reference, estimate)
    errors = [e.end - e.start - (r.end - r.start) for r, e in matched]
    n = len(reference) + len(estimate)
    offsets = 0
    for p in sorted({n.pitch for n in reference} & {n.pitch for n in estimate}):
        r = [n for n in reference if n.pitch == p]
        e = [n for n in estimate if n.pitch == p]
        starts = np.abs(np.array([n.start for n in r])[:, None] - [n.start for n in e])
        stops = np.abs(np.array([n.end for n in r])[:, None] - [n.end for n in e])
        valid = (starts <= 0.05) & (
            stops <= np.maximum(0.05, [0.2 * (n.end - n.start) for n in r])[:, None]
        )
        rows, cols = linear_sum_assignment(np.where(valid, 0, 1))
        offsets += int(valid[rows, cols].sum())
    return {
        "reference": len(reference),
        "estimate": len(estimate),
        "matched": len(matched),
        "onset_f1": 2 * len(matched) / max(1, n),
        "offset_f1": 2 * offsets / max(1, n),
        "duration_mae": float(np.mean(np.abs(errors))) if errors else None,
        "duration_bias": float(np.mean(errors)) if errors else None,
        "sustain_iou": overlap(reference, estimate),
    }


def spans(rows: list[Record]) -> list[NoteSpan]:
    return [NoteSpan(n["pitch"], n["start"], n["end"], n.get("score", 1.0)) for n in rows]


def paired_interval(
    baseline: list[float], candidate: list[float], *, repetitions: int = 10000
) -> Record:
    """Percentile paired item bootstrap; report signed candidate minus baseline."""
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("Expected paired nonempty samples")
    delta = np.array(candidate) - np.array(baseline)
    rng = np.random.default_rng(20261203)
    sampled = rng.choice(delta, size=(repetitions, len(delta)), replace=True).mean(axis=1)
    return {
        "n": len(delta),
        "mean": float(delta.mean()),
        "low": float(np.quantile(sampled, 0.025)),
        "high": float(np.quantile(sampled, 0.975)),
        "better": int(np.count_nonzero(delta > 1e-9)),
        "equal": int(np.count_nonzero(np.abs(delta) <= 1e-9)),
        "worse": int(np.count_nonzero(delta < -1e-9)),
    }


def stage_trace(source: Record, profile: Record, reference: list[NoteSpan], guide: Path) -> Record:
    from acoustic.source_midi import SourceMidiWriter
    from arrangement.allocation import arrange, parts
    from arrangement.score.playback import midi
    from research.score_loss import replay
    from research.score_loss_ground_truth import read_midi
    from research.score_loss_keyboard import row_spans

    track = source["tracks"][0]
    raw = spans(track["model_notes"])
    before_holds, held, final = replay(source, profile)
    assert final == arrange(source, profile)
    selected = [r for r in before_holds if r["status"] == "assigned"]
    ids = {r["phrase"] for r in selected}
    guide.write_bytes(midi(source["tempo"], list(parts(source, profile, final)), final, source))
    stages = {
        "raw": raw,
        "quantized": SourceMidiWriter.quantized_spans(track["events"]),
        "ranked": row_spans(source["phrases"], source),
        "allocated": row_spans([p for p in source["phrases"] if p["id"] in ids], source),
        "realized": row_spans(selected, source, assigned=True),
        "maintained": row_spans(held, source, assigned=True),
        "guide_midi": read_midi(guide),
    }
    return {
        name: {
            **measure(reference, notes),
            "note_seconds": sum(n.end - n.start for n in notes),
        }
        for name, notes in stages.items()
    }


def analyze_frozen(item: Record, original: Record, model: Any) -> Record:
    """Retain the previous run's beat/downbeat clock; use production analysis for everything else."""
    from acoustic.harmony_map import apply_harmony_map
    from acoustic.media import decode
    from acoustic.source_evidence import SourceEvidence, track_evidence
    from acoustic.structure import rank_phrases
    from acoustic.transcription import GridTranscriber

    x = decode(Path(item["source"]))
    source = original.copy()
    family = original["tracks"][0]["name"]
    bars = source["timeline"]
    result = GridTranscriber(model).transcribe(
        family, "user_supplied", x, bars, source["beats_per_bar"], source["steps_per_beat"]
    )
    evidence = SourceEvidence(x, bars)
    evidence.add_track(result)
    rank_phrases(evidence.phrases, bars)
    source["phrases"] = evidence.phrases
    source["tracks"] = [{**original["tracks"][0], **track_evidence(result)}]
    source["chord_candidates"] = evidence.chords
    source["uncertain_regions"] = evidence.uncertain
    apply_harmony_map(source)
    return source


def main() -> None:
    import argparse
    import json

    from acoustic.note_model import BasicPitch
    from research.score_loss_ground_truth import file_hash

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("tune", "test"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    profiles = {
        name: json.loads((Path("profiles") / f"{name}.json").read_text())
        for name in ("six-piece", "band-live")
    }
    items = [i for i in json.loads(args.manifest.read_text()) if i["split"] == args.split]
    model = BasicPitch()
    for item in items:
        if (
            file_hash(Path(item["source"])) != item["source_sha256"]
            or file_hash(Path(item["label"])) != item["label_sha256"]
        ):
            raise ValueError(f"Identity mismatch: {item['id']}")
        original = json.loads((args.source_root / item["id"] / "analysis/source.json").read_text())
        if original["mix_sha256"] != item["source_sha256"] or original["steps_per_beat"] != 4:
            raise ValueError(f"Source clock mismatch: {item['id']}")
        candidate = analyze_frozen(item, original, model)
        output = args.output / item["id"]
        output.mkdir()
        reference = spans(item["reference"])
        result = {
            "id": item["id"],
            "group": item["group"],
            "program": item["program"],
            "source_sha256": item["source_sha256"],
            "label_sha256": item["label_sha256"],
            "profiles": {
                name: {
                    variant: stage_trace(doc, profile, reference, output / f"{name}-{variant}.mid")
                    for variant, doc in (("base", original), ("candidate", candidate))
                }
                for name, profile in profiles.items()
            },
        }
        (output / "raw-candidate.json").write_text(
            json.dumps(candidate["tracks"][0]["model_notes"], indent=2) + "\n"
        )
        (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(item["id"], flush=True)


if __name__ == "__main__":
    main()
