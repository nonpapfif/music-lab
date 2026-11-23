"""Evaluate beat phase in trimmed GuitarSet microphone recordings."""

import json
import re
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from common import (
    Json,
    average,
    canonical,
    file_hash,
    fingerprint,
    load,
    match_times,
    paired_metrics,
)
from recording import (
    PROJECT,
    SOURCE_RATE,
    TOLERANCE,
    decode_reference,
    grid,
    prepare,
    selected_grid,
)

HERE = Path(__file__).resolve().parent
SPEC = HERE / "specs/guitarset-clock.json"
EVIDENCE = Path("/Volumes/external/rearrange/local-learning-evidence/guitarset-1.1.0")
DATASET = "https://doi.org/10.5281/zenodo.3371780"
BASELINE = {"method": "bass-attack-following", "radius": 0.34, "smoothing": 0.5}
CANDIDATE = {"method": "declared-tempo-grid"}
END_SECONDS = 22
TRIM_SAMPLES = 7648
ERRATA = {"04_BN3-154-E_comp", "04_Jazz1-200-B_comp", "02_Funk2-119-G_comp"}


def case_groups(cases: list[Json]) -> list[str]:
    groups: set[str] = set()
    for case in cases:
        track = case["track"]
        match = re.fullmatch(r"(\d{2})_([A-Za-z]+\d+)-\d+-[A-G][b#]?_comp", track)
        if match is None or track in ERRATA:
            raise ValueError(f"Unexpected recording identifier: {track}")
        performer, progression = match.groups()
        groups.update(
            (f"guitarset:performer:{performer}", f"guitarset:progression:{progression}")
        )
    return sorted(groups)


def source_hashes() -> dict[str, str]:
    paths = [Path(__file__), HERE / "common.py", HERE / "recording.py"]
    paths.extend(
        PROJECT / "recording_timeline" / name
        for name in ("audio.py", "bundle.py", "features.py", "rhythm.py", "sections.py")
    )
    return {str(path): file_hash(path) for path in paths}


def input_member(case: Json, split: str, kind: str) -> Path:
    member = case[kind]
    suffix = "_mic.wav" if kind == "audio" else ".jams"
    path = EVIDENCE / split / case["track"] / (case["track"] + suffix)
    if Path(member["member"]).name != path.name or file_hash(path) != member["sha256"]:
        raise ValueError(f"Input member differs from the frozen evidence: {path}")
    return path


def labels(case: Json, split: str) -> tuple[list[float], list[float]]:
    annotation = load(input_member(case, split, "annotation"))
    if annotation["file_metadata"]["title"] != case["track"]:
        raise ValueError("The annotation belongs to another performance")
    (entry,) = (
        tag for tag in annotation["annotations"] if tag["namespace"] == "beat_position"
    )
    start = TRIM_SAMPLES / SOURCE_RATE
    rows = [row for row in entry["data"] if start <= row["time"] < END_SECONDS]
    if len(rows) < 20 or any(row["value"]["num_beats"] != 4 for row in rows):
        raise ValueError("Expected a long, fixed four-beat annotated excerpt")
    beats = [float(row["time"] - start) for row in rows]
    downbeats = [
        beat
        for beat, row in zip(beats, rows, strict=True)
        if row["value"]["position"] == 1
    ]
    return beats, downbeats


def compare(expected: list[float], actual: list[float]) -> Json:
    pairs = match_times(expected, actual, TOLERANCE)
    deviations = [abs(expected[i] - actual[j]) for i, j in pairs]
    return {
        "f1": 2 * len(pairs) / (len(expected) + len(actual)),
        "matches": len(pairs),
        "misses": len(expected) - len(pairs),
        "extras": len(actual) - len(pairs),
        "mae_ms": 1000 * average(deviations) if deviations else None,
    }


def observe(path: Path, output: Path, settings: Json, nominal_bpm: int) -> Json:
    use_declared_tempo = settings == CANDIDATE
    manifest = prepare(
        output,
        title=path.stem,
        original=path,
        start=TRIM_SAMPLES / SOURCE_RATE,
        end=END_SECONDS,
        bpm=nominal_bpm if use_declared_tempo else None,
        meter=4,
    )
    beats, downbeats = grid(manifest)
    samples = decode_reference(output / "audio.flac")
    if not use_declared_tempo:
        beats, downbeats = selected_grid(settings, samples, beats, downbeats, 4)
    clock_error = (
        round(manifest["source"]["trim_offset_seconds"] * SOURCE_RATE) - TRIM_SAMPLES
    )
    original, rate = sf.read(
        path, start=TRIM_SAMPLES, frames=SOURCE_RATE, dtype="float64"
    )
    prepared, output_rate = sf.read(
        output / "audio.flac", frames=SOURCE_RATE, always_2d=True
    )
    if rate != SOURCE_RATE or output_rate != rate or original.ndim != 1:
        raise ValueError(
            "Expected the publisher's original mono 44.1 kHz microphone capture"
        )
    sample_error = float(
        np.max(abs(prepared - original[:, None] * 10 ** (-4 / 20) * 2**-0.5))
    )
    if clock_error or sample_error > 2e-5:
        raise ValueError("Prepared signal differs from the declared source trim")
    duration = manifest["audio"]["duration_seconds"]
    return {
        "beats": [beat for beat in beats if 0 <= beat < duration],
        "downbeats": [beat for beat in downbeats if 0 <= beat < duration],
        "tempo_bpm": manifest["timeline"]["tempo"],
        "prepared_audio_sha256": manifest["audio"]["sha256"],
        "trim_error_samples": clock_error,
        "source_sample_max_error": sample_error,
    }


def run_case(case: Json, split: str, folder: Path) -> Json:
    original = input_member(case, split, "audio")
    nominal_bpm = int(case["track"].split("-")[1])
    runs = {
        field: observe(original, folder / field, settings, nominal_bpm)
        for field, settings in (
            ("baseline", BASELINE),
            ("baseline_repeat", BASELINE),
            ("candidate", CANDIDATE),
        )
    }
    if len({row["prepared_audio_sha256"] for row in runs.values()}) != 1:
        raise ValueError("The benchmark workflows prepared different audio")
    truth, downbeats = labels(case, split)
    deliberate_shift = [time + 2 * TOLERANCE for time in truth]
    negative = compare(truth, deliberate_shift)["f1"]
    if negative > 0.05:
        raise ValueError("The comparator accepted a deliberately shifted reference")
    for row in runs.values():
        beat = compare(truth, row["beats"])
        row.update(
            score=beat["f1"],
            metrics={
                "beat_f1": beat["f1"],
                "clock": float(row["trim_error_samples"] == 0),
            },
            beat_comparison=beat,
            downbeat_diagnostic=compare(downbeats, row["downbeats"]),
        )
    return {
        "case": case,
        "labels": {"beats": truth, "downbeats": downbeats},
        "public_nominal_bpm": nominal_bpm,
        "negative_control_beat_f1": negative,
        **runs,
    }


def evaluate(request: Json, split: str) -> Json:
    spec = load(SPEC)
    groups = {key: case_groups(spec[key]) for key in ("development", "holdout")}
    if set(groups["development"]) & set(groups["holdout"]):
        raise ValueError("A performer or progression family appears in both splits")
    hashes = source_hashes()
    inputs = {
        "case_manifest_sha256": file_hash(SPEC),
        "dataset": DATASET,
        "trim_samples": TRIM_SAMPLES,
        "end_seconds": END_SECONDS,
    }
    rule = {
        "evaluator_id": f"guitarset-clock-{fingerprint(hashes)}",
        "holdout_id": f"guitarset-microphone-clock-{fingerprint(spec['holdout'])}",
        "development_groups": groups["development"],
        "holdout_groups": groups["holdout"],
    }
    if request["baseline"] != BASELINE or request["candidate"] != CANDIDATE:
        raise ValueError("The benchmark request uses unsupported settings")
    if split == "holdout" and (
        any(request["input"].get(key) != value for key, value in inputs.items())
        or any(request["evaluation"].get(key) != value for key, value in rule.items())
    ):
        raise ValueError(
            "The benchmark request does not match the frozen inputs or evaluator"
        )
    with TemporaryDirectory(prefix=".guitarset-clock-", dir=Path.cwd()) as work:
        rows = [
            run_case(case, split, Path(work) / case["track"]) for case in spec[split]
        ]
    if hashes != source_hashes() or inputs["case_manifest_sha256"] != file_hash(SPEC):
        raise ValueError("An evaluator or case manifest changed during evaluation")
    repeat_gap = max(
        abs(row["baseline"]["score"] - row["baseline_repeat"]["score"]) for row in rows
    )
    return {
        "evidence_kind": "independently recorded acoustic guitar with backing-grid labels",
        "split": split,
        "input": inputs,
        "evaluation": rule,
        "evaluator_source_sha256": hashes,
        "baseline_repeat_max_score_difference": repeat_gap,
        "baseline_score": average([row["baseline"]["score"] for row in rows]),
        "candidate_score": average([row["candidate"]["score"] for row in rows]),
        "baseline_metrics": paired_metrics(rows, "baseline"),
        "candidate_metrics": paired_metrics(rows, "candidate"),
        "cases": rows,
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--develop", action="store_true")
    args = parser.parse_args()
    request = load(args.request)
    evidence = evaluate(request, "development" if args.develop else "holdout")
    if args.develop:
        print(json.dumps(evidence, allow_nan=False, indent=2))
        return
    if (
        evidence["baseline_repeat_max_score_difference"]
        >= request["evaluation"]["min_gain"]
    ):
        raise ValueError(
            "Baseline repeat variation meets or exceeds the frozen minimum gain"
        )
    artifact = Path("benchmark.json")
    with artifact.open("xb") as stream:
        stream.write(
            canonical(
                {
                    "schema": "local-benchmark-preset/v1",
                    "project": request["project"],
                    "benchmark": request["benchmark"],
                    "baseline": request["baseline"],
                    "candidate": request["candidate"],
                    "input": request["input"],
                    "evaluation": request["evaluation"],
                    "evidence": evidence,
                }
            )
            + b"\n"
        )
    print(
        json.dumps(
            {
                "outcome": "evaluated",
                "artifact": artifact.name,
                **{
                    key: evidence[key]
                    for key in (
                        "baseline_score",
                        "candidate_score",
                        "baseline_metrics",
                        "candidate_metrics",
                    )
                },
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
