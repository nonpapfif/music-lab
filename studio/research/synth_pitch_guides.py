"""Replay the independent MiniFreak clean cohort on its known MIDI tempo/grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from acoustic.analyzer import AudioAnalyzer
from acoustic.transcription import GridTranscriber
from research.score_loss_ground_truth import read_midi
from research.synth_duration import analyze_frozen, spans, stage_trace
from research.synth_pitch import (
    SavedPitchModel,
    digest,
    pitch_metrics,
    summarize,
)


def evaluate(directory: Path, output: Path) -> None:
    paths = sorted(directory.glob("mf-round3-clean-*.json"))
    if len(paths) != 42:
        raise ValueError("Expected the complete independent 42-source MiniFreak clean cohort")
    output.mkdir(parents=True, exist_ok=False)
    profiles = {
        name: json.loads((Path("profiles") / f"{name}.json").read_text())
        for name in ("band-live", "six-piece")
    }
    results = []
    for path in paths:
        row = json.loads(path.read_text())
        item = row["item"]
        reference = spans(item["reference"])
        source = Path(item["source"])
        if (
            digest(source) != item["source_sha256"]
            or digest(Path(item["label"])) != item["label_sha256"]
        ):
            raise ValueError(f"Source identity mismatch: {item['id']}")
        out = output / item["id"]
        out.mkdir()
        model = SavedPitchModel(spans(row["notes"]))
        # The fixture MIDI uses 120 BPM from time zero. Both variants receive
        # the same timeline, not an independently estimated tempo/downbeat.
        original = AudioAnalyzer(transcriber=GridTranscriber(model)).analyze(
            source,
            out / "analysis",
            bpm=120,
            first_downbeat=0,
            steps_per_beat=4,
            stems={"synth": source},
        )
        candidate = analyze_frozen(item, original, SavedPitchModel(spans(row["candidate_notes"])))
        for name, profile in profiles.items():
            metrics = {}
            traces = {}
            for mode, doc in (("base", original), ("candidate", candidate)):
                guide = out / f"{name}-{mode}.mid"
                traces[mode] = stage_trace(doc, profile, reference, guide)
                metrics[mode] = pitch_metrics(reference, read_midi(guide))
            results.append({"item": {**item, "condition": name}, "stages": traces, **metrics})
        (out / "metrics.json").write_text(json.dumps(results[-2:], indent=2) + "\n")
        print(item["id"], flush=True)
    (output / "summary.json").write_text(json.dumps(summarize(results), indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.evaluation, args.output)


if __name__ == "__main__":
    main()
