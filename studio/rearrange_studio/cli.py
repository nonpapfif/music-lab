"""Command-line entry point for local listening, analysis, and arrangement."""

import argparse
import json
import sys
import uuid
from contextlib import ExitStack
from pathlib import Path

from musiccopy.runtime import COMMANDS, launch
from rearrange_studio.audit import safe_message
from rearrange_studio.store import read


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in COMMANDS:
        try:
            return launch(argv[0], argv[1:])
        except OSError as error:
            print(safe_message(error), file=sys.stderr)
            return 1

    from acoustic.transcription_instruments import validate_transcription_choices
    from rearrange_studio.service import DEFAULT_STEPS_PER_BEAT

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pipeline = sub.add_parser("run", help="Analyze a recording and render the first lineup")
    pipeline.add_argument("audio", type=Path, help="Audio file or a recording-timeline manifest")
    pipeline.add_argument("output", type=Path, help="Session library directory")
    pipeline.add_argument("--profile", default="six-piece")
    pipeline.add_argument("--first-downbeat", type=float, help="First downbeat in source seconds")
    pipeline.add_argument(
        "--steps-per-beat", type=int, choices=(1, 2, 4), default=DEFAULT_STEPS_PER_BEAT
    )
    pipeline.add_argument("--bpm", type=float)
    pipeline.add_argument("--meter", type=int, default=4)
    pipeline.add_argument("--meter-map", type=Path, help="JSON meter changes, beat times or swing")
    pipeline.add_argument(
        "--backend", choices=("dsp", "auto", "demucs", "demucs-6s"), default="auto"
    )
    pipeline.add_argument("--stem", action="append", default=[], metavar="NAME=PATH")
    pipeline.add_argument(
        "--stem-bundle", type=Path, help="Import aligned stems with verified separation provenance"
    )
    pipeline.add_argument(
        "--tsumugi-bass", action="store_true", help="Use Music Copy's local bass transcription"
    )
    pitch_decoder = pipeline.add_mutually_exclusive_group()
    pitch_decoder.add_argument(
        "--synth-pitch-ranker",
        action="store_true",
        help="Opt into the experimental MiniFreak synth pitch hypothesis ranker",
    )
    pipeline.add_argument(
        "--guitar-palm-mute",
        action="store_true",
        help=(
            "Broader experimental P.M. cues for standalone guitar (strict policy by default); "
            "50 ms TAB precision 85.37%% DI / 91.18%% amp; some hardware transfers below 80%%"
        ),
    )
    pipeline.add_argument(
        "--guitar-pull-off",
        action="store_true",
        help=(
            "Experimental standalone guitar pull-off cues (default off); "
            "observed precision 100%% on Oslo windows (4/4, 95%% interval 39.8–100%%) "
            "and EG-IPT DI clips (3/3, 29.2–100%%), "
            "but 33 false cues on four alternate-picked scales (3.06/min)"
        ),
    )
    pitch_decoder.add_argument(
        "--synth-pitch-combined",
        action="store_true",
        help="Opt into the measured general synth timing and pitch combiner",
    )
    pipeline.add_argument(
        "--tsumugi-guitar", action="store_true", help="Use Music Copy's local guitar transcription"
    )
    pitch_decoder.add_argument(
        "--tsumugi-synth",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Select or disable Tsumugi synth (automatic for recognized model-assisted stems)",
    )
    pipeline.add_argument(
        "--tsumugi-keys", action="store_true", help="Use Music Copy's local keyboard transcription"
    )
    for name, (_, help_text) in COMMANDS.items():
        sub.add_parser(name, help=help_text)
    args = parser.parse_args(argv)
    try:
        validate_transcription_choices(
            tsumugi_guitar=args.tsumugi_guitar,
            guitar_palm_mute=args.guitar_palm_mute,
            guitar_pull_off=args.guitar_pull_off,
        )
    except ValueError as exc:
        pipeline.error(str(exc))
    from acoustic.file_identity import file_sha256
    from acoustic.transcription_instruments import sw_guitar_stems
    from audio_transcription import inspect_stems
    from rearrange_studio.service import (
        AnalysisOptions,
        ArrangementRequest,
        Recording,
        StudioService,
    )
    from rearrange_studio.workflow import presets
    from stem_analysis import inspect_timeline

    service = StudioService(args.output)
    key = uuid.uuid4().hex
    try:
        profile = presets().get(args.profile) or read(Path(args.profile))
        with ExitStack() as files:
            stems = []
            provenance = None
            if args.stem_bundle and args.stem:
                raise ValueError("Choose --stem-bundle or individual --stem inputs, not both.")
            for entry in args.stem:
                name, separator, path = entry.partition("=")
                if not separator:
                    raise ValueError("Each stem needs NAME=PATH.")
                stem = Path(path)
                stems.append((name, Recording(stem.name, files.enter_context(stem.open("rb")))))
            audio_path = args.audio
            reference = None
            if audio_path.suffix == ".json":
                bundle = inspect_timeline(audio_path)
                audio_path = Path(bundle["audio_path"])
                reference = {
                    k: bundle[k]
                    for k in ("recording_id", "title", "timeline_revision", "audio", "timeline")
                }
                timeline = reference["timeline"]
                args.meter = timeline["beats_per_bar"]
                args.bpm = timeline["tempo"] if timeline["tempo_source"] == "user" else None
                downbeat = timeline["first_downbeat"]
                args.first_downbeat = downbeat["seconds"] if downbeat["method"] == "user" else None
                args.steps_per_beat = timeline["steps_per_beat"]
            if args.stem_bundle:
                stem_bundle = inspect_stems(
                    args.stem_bundle, args.audio if reference is not None else None
                )
                if file_sha256(audio_path) != stem_bundle["source_audio_sha256"]:
                    raise ValueError("Stem bundle belongs to a different recording.")
                for name, path in stem_bundle["stem_paths"].items():
                    stem = Path(path)
                    stems.append((name, Recording(stem.name, files.enter_context(stem.open("rb")))))
                if guitar_stems := sw_guitar_stems(stem_bundle):
                    provenance = {
                        "model": stem_bundle["model"],
                        "source_audio_sha256": stem_bundle["source_audio_sha256"],
                        "stems": {name: stem_bundle["stems"][name] for name in guitar_stems},
                    }
            recording = Recording(audio_path.name, files.enter_context(audio_path.open("rb")))
            job = service.import_audio(
                recording,
                stems,
                AnalysisOptions(
                    args.backend,
                    args.meter,
                    args.bpm,
                    args.first_downbeat,
                    args.steps_per_beat,
                    reference,
                    tsumugi_bass=args.tsumugi_bass,
                    synth_pitch_ranker=args.synth_pitch_ranker,
                    guitar_palm_mute=args.guitar_palm_mute,
                    guitar_mix_provenance=provenance,
                    guitar_pull_off=args.guitar_pull_off,
                    synth_pitch_combined=args.synth_pitch_combined,
                    tsumugi_guitar=args.tsumugi_guitar,
                    tsumugi_synth=args.tsumugi_synth,
                    tsumugi_keys=args.tsumugi_keys,
                    meter_map=read(args.meter_map) if args.meter_map else None,
                ),
            )
        key = job.key
        job.future.result()
        state = service.jobs.state(key)
        if state["status"] != "ready":
            raise ValueError(state["error"])
        folder = service.repo.folder(key)
        if args.backend == "auto":
            status = read(folder / state["source"]).get("note_model_status")
            if status == "checkpoint_absent":
                from acoustic.analyzer import MODEL

                missing = f"the Basic Pitch model checkpoint is missing at {MODEL}"
            elif status == "runtime_absent":
                missing = "the Basic Pitch runtime package onnxruntime is missing"
            else:
                missing = None
            if missing:
                print(f"Warning: {missing}. Results use the simpler DSP analysis.", file=sys.stderr)
        job = service.render(key, ArrangementRequest(state["revision"], profile, []))
        job.future.result()
        state = service.jobs.state(key)
        if state["status"] != "ready":
            raise ValueError(state["error"])
        print(
            json.dumps(
                {
                    "session": key,
                    "source": str(folder / state["source"]),
                    "arrangement": str(folder / state["arrangements"][-1]["id"]),
                }
            )
        )
    except Exception as exc:  # noqa: BLE001 - log errors at the command boundary
        service.audit.record(key, "cli", "failed", backend=args.backend, error=exc)
        print(safe_message(exc), file=sys.stderr)
        return 1
    finally:
        service.jobs.close()
    return 0
