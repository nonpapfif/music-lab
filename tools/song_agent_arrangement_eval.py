"""Compare the song agent and the direct Studio path on fixed held-out Slakh clips."""

import argparse
import subprocess
from pathlib import Path
from typing import Any

import song_agent as agent
from accuracy.core import moved
from song_agent_eval import configuration, direct

TRACKS = (("Track01876", 88.0), ("Track01878", 70.0))
Record = dict[str, Any]


def prepare_bundle(folder: Path, recording: Record, original_stems: list[Path]) -> Path:
    """Convert the archived benchmark's aligned WAV files to the required FLAC contract."""
    folder.mkdir()
    clock = {k: recording["audio"][k] for k in ("sample_rate", "channels", "frames")}
    identity = {
        "recording_id": recording["recording_id"],
        "timeline_revision": recording["timeline_revision"],
        "source_audio_sha256": recording["audio"]["sha256"],
    }
    stems = {}
    for source in original_stems:
        name = source.stem.removeprefix("stem-")
        target = folder / f"{name}.flac"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-i",
                str(source),
                "-ar",
                str(clock["sample_rate"]),
                "-ac",
                str(clock["channels"]),
                "-c:a",
                "flac",
                str(target),
            ],
            check=True,
        )
        stems[name] = {
            "path": target.name,
            "sha256": agent.digest(target),
            "model_output": name,
            "listening_gain": 1.0,
            "source_delivery": agent.file_record(source),
        }
    layer_map = folder / "instrument-map.json"
    agent.save(
        layer_map,
        {
            **identity,
            "coordinate_system": "prepared-audio-seconds",
            "layers": [
                {
                    "layer_id": name,
                    "presence": "supplied_heldout_estimate",
                    "regions": [],
                }
                for name in stems
            ],
        },
    )
    manifest = folder / "manifest.json"
    agent.save(
        manifest,
        {
            "schema_version": 1,
            **identity,
            **clock,
            "model": {"id": "provided-heldout-demucs-deliveries", "runner": "none"},
            "stems": stems,
            "layer_map": {"path": layer_map.name, "sha256": agent.digest(layer_map)},
        },
    )
    return manifest


def score(
    source: Path, profile: Record, midi: Path, output: Path, python: str
) -> Record:
    profile_path = output.with_suffix(".profile.json")
    agent.save(profile_path, profile)
    with output.with_suffix(".stdout").open("x") as out:
        subprocess.run(
            [
                python,
                "-m",
                "research.arrangement_cover.evaluate_audio",
                str(source),
                str(profile_path),
                str(output),
                "--midi",
                str(midi),
            ],
            cwd=agent.STUDIO,
            stdout=out,
            check=True,
        )
    return agent.read(output)


def normalized_source(path: Path) -> Record:
    """Compare run-relative paths by filename and the exact artifact bytes."""
    source = agent.read(path)
    for row, field in [(source, "mix_path")] + [
        (track, field)
        for track in source["tracks"]
        for field in ("path", "midi_path")
        if track.get(field)
    ]:
        artifact = moved(path.parent / row[field]).resolve(strict=True)
        row[field] = {"name": artifact.name, "sha256": agent.digest(artifact)}
    return source


def evaluate(root: Path, assets: Path, output: Path, track: str, bpm: float) -> Record:
    benchmark = root / "arrangement-cover"
    sessions = [p for p in (benchmark / f"studio-{track}").iterdir() if p.is_dir()]
    if len(sessions) != 1:
        raise ValueError(f"Expected a single frozen benchmark session for {track}")
    session = sessions[0]
    original = session / "reference.flac"
    original_stems = sorted(session.glob("stem-*.wav"))
    midi = (
        benchmark / "Slakh2100_MIDIs/slakh2100_flac_redux/test" / track / "all_src.mid"
    )
    if len(original_stems) != 6:
        raise ValueError(f"Expected six delivered stem estimates for {track}")
    folder = output / track
    folder.mkdir()
    config = configuration({"id": track, "path": str(original)}, root, assets)
    config["bpm"] = bpm
    config["guitar_calibration"] = None
    config["vocal_calibration"] = None
    config["targets"] = [p.stem.removeprefix("stem-") for p in original_stems]
    prepare = [
        config["studio_python"],
        "-m",
        "recording_timeline",
        str(folder / "prepared"),
        "--title",
        track,
        "--input",
        str(original),
        "--version",
        "test",
        "--bpm",
        str(bpm),
        "--first-downbeat",
        "0",
        "--steps-per-beat",
        "4",
    ]
    with (folder / "prepare.stdout").open("x") as out:
        subprocess.run(prepare, cwd=agent.STUDIO, stdout=out, check=True)
    config["recording_bundle"] = agent.file_record(folder / "prepared/manifest.json")
    pipeline = agent.Pipeline(folder, config, None)
    pipeline.stage(
        "recording", (), "inspect-timeline", ["heldout excerpt"], pipeline.recording
    )
    config["stem_bundle"] = agent.file_record(
        prepare_bundle(folder / "stems", pipeline.data("recording"), original_stems)
    )
    pipeline.stage(
        "separation",
        ("recording",),
        "inspect-stems",
        ["supplied prior separated benchmark"],
        pipeline.separation,
    )
    pipeline.stage(
        "arrangement",
        ("recording", "separation"),
        "studio run --backend auto --profile band-live",
        ["heldout excerpt"],
        pipeline.arrangement,
    )
    agent.save(folder / "run.json", config)
    record = pipeline.results["arrangement"]
    if record["status"] != "complete":
        raise RuntimeError(f"Arrangement did not complete: {record.get('reason')}")
    data = record["data"]
    original_command = record["commands"][0]
    integrated_library = Path(data["review_path"]).parents[2]
    direct_receipt = agent.read(
        direct(
            original_command,
            folder / "direct.stdout",
            {str(integrated_library): str(folder / "direct-library")},
        )
    )
    integrated_review = agent.read(Path(data["review_path"]))
    direct_review = agent.read(Path(direct_receipt["arrangement"]) / "review.json")
    integrated_source = agent.read(Path(data["analysis_source_path"]))
    direct_source = agent.read(Path(direct_receipt["source"]))
    parity_fields = {
        key: integrated_review[key] == direct_review[key]
        for key in ("decisions", "allocation", "profile", "practice_tracks")
    }
    parity_fields.update(
        source=normalized_source(Path(data["analysis_source_path"]))
        == normalized_source(Path(direct_receipt["source"])),
        projected_decisions=data["decisions"] == direct_review["decisions"],
        projected_key=data["arrangement_key_candidate"]
        == direct_source.get("key_candidate"),
        projected_chords=data["arrangement_chord_candidates"]
        == direct_source.get("ensemble_chord_candidates", []),
    )
    integrated_score = score(
        Path(data["analysis_source_path"]),
        integrated_review["profile"],
        midi,
        folder / "integrated-score.json",
        config["studio_python"],
    )
    direct_score = score(
        Path(direct_receipt["source"]),
        direct_review["profile"],
        midi,
        folder / "direct-score.json",
        config["studio_python"],
    )
    parity_fields.update(
        {
            key: integrated_score[key] == direct_score[key]
            for key in ("proxy_metrics", "ground_truth_pooled", "violations")
        }
    )
    parity_fields["rendered_decisions_match_score"] = (
        integrated_score["decisions"] == integrated_review["decisions"]
        and direct_score["decisions"] == direct_review["decisions"]
    )
    return {
        "track": track,
        "bpm": bpm,
        "source": agent.file_record(original),
        "label": agent.file_record(midi),
        "source_stems": [agent.file_record(p) for p in original_stems],
        "raw_source_equal": integrated_source == direct_source,
        "parity_fields": parity_fields,
        "equal": all(parity_fields.values()),
        "integrated": integrated_score["ground_truth_pooled"],
        "standalone": direct_score["ground_truth_pooled"],
        "violations": integrated_score["violations"],
        "evidence_id": record["id"],
        "prepare_command": prepare,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets-root", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    rows = []
    for track, bpm in TRACKS:
        print(track, flush=True)
        result = evaluate(args.round_root, args.assets_root, args.output, track, bpm)
        agent.save(args.output / track / "comparison.json", result)
        rows.append(result)
    agent.save(
        args.output / "summary.json",
        {
            "n": len(rows),
            "exact_parity": sum(r["equal"] for r in rows),
            "items": rows,
        },
    )


if __name__ == "__main__":
    main()
