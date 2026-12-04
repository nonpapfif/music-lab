"""Command line entry point for preparing a recording bundle."""

import argparse
import json
from pathlib import Path
from subprocess import CalledProcessError

from .bundle import prepare


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for audio.flac and manifest.json")
    parser.add_argument("--title", required=True)
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument("--input", type=Path)
    reference.add_argument("--url", help="Selected YouTube video URL; requires the youtube extra")
    parser.add_argument("--source-url", help="Reference URL for a local file, with no download")
    parser.add_argument(
        "--prepared-source", type=Path, help="Import existing audio with source.json"
    )
    parser.add_argument("--version")
    parser.add_argument("--start", type=float, help="Trim start in original recording seconds")
    parser.add_argument("--end", type=float, help="Trim end in original recording seconds")
    parser.add_argument("--bpm", type=float)
    parser.add_argument(
        "--live-grid",
        choices=("auto", "onset", "beat-this"),
        help="Select a live recording beat tracker; explicit BPM/downbeat overrides take priority",
    )
    parser.add_argument("--meter", type=int, default=4, help="Beats per bar")
    parser.add_argument("--meter-map", type=Path, help="JSON meter changes, beat times or swing")
    parser.add_argument("--first-downbeat", type=float, help="Downbeat in prepared audio seconds")
    parser.add_argument("--steps-per-beat", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--section-evidence", type=Path, help="Studio source.json for this clock")
    parser.add_argument(
        "--legacy-measurements",
        action="store_true",
        help="Write legacy librosa measurements; requires the measurements extra",
    )
    args = parser.parse_args()
    try:
        prepare(
            args.output,
            title=args.title,
            original=args.input,
            url=args.url,
            prepared_source=args.prepared_source,
            source_url=args.source_url,
            version=args.version,
            start=args.start,
            end=args.end,
            bpm=args.bpm,
            meter=args.meter,
            first_downbeat=args.first_downbeat,
            steps=args.steps_per_beat,
            section_evidence=args.section_evidence,
            legacy_measurements=args.legacy_measurements,
            meter_map=json.loads(args.meter_map.read_text()) if args.meter_map else None,
            live_clock=args.live_grid,
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        ImportError,
        CalledProcessError,
    ) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(args.output.absolute() / "manifest.json")


if __name__ == "__main__":
    main()
