"""Compare candidate dedicated-family note lists and mixed residual routing on validation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from acoustic.analyzer import AudioAnalyzer
from acoustic.features import Audio
from acoustic.media import decode
from acoustic.nonband import pitch_support
from acoustic.note_model import BasicPitch, NoteSpan
from acoustic.transcription import GridTranscriber
from arrangement.allocation import arrange
from research.arrangement_cover.evaluate import playability_violations
from research.nonband_audio.evaluate import decode_cached
from research.nonband_audio.replay import score, summary
from research.transcription_gt.basic import Settings

Record = dict[str, Any]
PITCHED_FAMILIES = {"strings", "brass", "woodwind"}


def is_duplicate(a: NoteSpan, b: NoteSpan) -> bool:
    if a.pitch != b.pitch or abs(a.start - b.start) > 0.10:
        return False
    overlap = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    return overlap >= 0.5 * min(a.end - a.start, b.end - b.start)


def suppress(
    residual: list[NoteSpan],
    residual_audio: Audio,
    named: dict[str, tuple[list[NoteSpan], Audio]],
    ratio: float,
) -> list[NoteSpan]:
    result = []
    for note in residual:
        energy = pitch_support(residual_audio, note)
        redundant = any(
            is_duplicate(note, other) and pitch_support(audio, other) >= ratio * energy
            for spans, audio in named.values()
            for other in spans
        )
        if not redundant:
            result.append(note)
    return result


def suppress_cross_family(
    named: dict[str, tuple[list[NoteSpan], Audio]], ratio: float = 0.5
) -> dict[str, list[NoteSpan]]:
    """Reject a substantially weaker duplicate in a competing named family."""
    return {
        family: [
            note
            for note in spans
            if not any(
                is_duplicate(note, competing)
                and pitch_support(audio, note) < ratio * pitch_support(other_audio, competing)
                for other, (other_spans, other_audio) in named.items()
                if other != family
                for competing in other_spans
            )
        ]
        for family, (spans, audio) in named.items()
    }


class CandidateGrid(GridTranscriber):
    """Use frozen candidate spans with the normal grid, evaluation only.

    The explicit span path is not a Tsumugi inference: this temporary adapter
    uses its existing grid seam and marks the resulting provenance as a trial.
    """

    def __init__(self, model: BasicPitch, spans: dict[str, list[NoteSpan]]) -> None:
        super().__init__(model)
        self.spans = spans

    def transcribe(
        self,
        name: str,
        origin: str,
        x: Audio,
        timeline: list[Record],
        beats_per_bar: int,
        steps_per_beat: int = 2,
    ) -> Record:
        if name not in self.spans:
            return super().transcribe(name, origin, x, timeline, beats_per_bar, steps_per_beat)
        worker = GridTranscriber(tsumugi_spans=self.spans[name])
        result = worker.transcribe(name, origin, x, timeline, beats_per_bar, steps_per_beat)
        result["transcription_backend"] = "frozen_basic_pitch_trial"
        return result


def candidate_notes(
    row: Record, root: Path, selected: Record
) -> tuple[dict[str, list[NoteSpan]], dict[str, Path], dict[str, Audio]]:
    specs = {k: v for k, v in selected.items() if k in PITCHED_FAMILIES}
    paths = {
        "guitar": Path(row["separation"]["sw-guitar"]),
        "piano": Path(row["separation"]["sw-piano"]),
        "other": Path(row["separation"]["sw-other"]),
        **{family: Path(row["separation"][spec["stem"]]) for family, spec in specs.items()},
    }
    cache = root / "cache" / row["track"]
    original = json.loads((root / "candidate" / row["track"] / "source.json").read_text())
    predicted = {
        "other": [
            NoteSpan(**n)
            for t in original["tracks"]
            if t["name"] == "other"
            for n in t["model_notes"]
        ]
    }
    waves = {family: decode(path) for family, path in paths.items()}
    core = [waves[n] for n in ("guitar", "piano")]
    for family, spec in specs.items():
        notes = decode_cached(cache / f"{spec['stem']}.npz", Settings(**spec["settings"]))
        threshold = spec["core_ratio"]
        predicted[family] = [
            n
            for n in notes
            if pitch_support(waves[family], n)
            >= threshold * max(1e-9, *(pitch_support(x, n) for x in core))
        ]
    return predicted, paths, waves


def trial(
    row: Record,
    root: Path,
    selected: Record,
    model: BasicPitch,
    profile: Record,
    mode: str,
    ratio: float,
) -> Record:
    predicted, paths, waves = candidate_notes(row, root, selected)
    if mode.endswith("-family-gate"):
        named = {
            family: (notes, waves[family])
            for family, notes in predicted.items()
            if family != "other"
        }
        predicted.update(suppress_cross_family(named))
    if mode.startswith("dedicated"):
        paths.pop("other")
        predicted.pop("other")
    elif mode.startswith("combined"):
        named = {
            family: (notes, waves[family])
            for family, notes in predicted.items()
            if family != "other"
        }
        predicted["other"] = suppress(predicted["other"], waves["other"], named, ratio)
    else:
        raise ValueError("Unknown trial")
    output = root / f"trial-{mode}-{ratio}" / row["track"]
    source = AudioAnalyzer(transcriber=CandidateGrid(model, predicted)).analyze(
        Path(row["mixture"]),
        output,
        stems=paths,
        backend="auto",
        bpm=row["bpm"],
        first_downbeat=row["downbeat"],
        steps_per_beat=4,
    )
    decisions = arrange(source, profile)
    (output / "decisions.json").write_text(json.dumps(decisions, indent=2))
    (output / "violations.json").write_text(
        json.dumps(playability_violations(source, profile, decisions))
    )
    return {"track": row["track"], **score(row, output, profile)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    args = parser.parse_args()
    rows = [r for r in json.loads(args.manifest.read_text())["tracks"] if r["split"] == args.split]
    selected = json.loads((args.output / "family-route-selected.json").read_text())
    profile = json.loads(Path("profiles/band-live.json").read_text())
    model = BasicPitch()
    options: Sequence[tuple[str, float]] = (
        ("dedicated", 0.0),
        ("combined", 0.0),
        ("combined", 0.25),
        ("combined", 0.5),
        ("combined", 1.0),
        ("dedicated-family-gate", 0.0),
        ("combined-family-gate", 0.25),
        ("combined-family-gate", 0.5),
    )
    if args.split == "test":
        choice = json.loads((args.output / "combined-selected.json").read_text())
        options = ((choice["mode"], choice["ratio"]),)
    for mode, ratio in options:
        records = []
        for row in rows:
            records.append(trial(row, args.output, selected, model, profile, mode, ratio))
            print(mode, ratio, row["track"], flush=True)
        result = summary(records)
        path = args.output / f"trial-{mode}-{ratio}-{args.split}-summary.json"
        path.write_text(json.dumps(result, indent=2))
        (path.parent / f"trial-{mode}-{ratio}-{args.split}-scores.json").write_text(
            json.dumps(records, indent=2)
        )
        print(
            mode, ratio, result["transcription"]["nonband"], result["arrangement"]["nonband_class"]
        )


if __name__ == "__main__":
    main()
