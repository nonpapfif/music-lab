"""Cache prepared audio and score section candidates against public annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.audio_sections import bar_descriptors
from acoustic.clock_features import RATE, _db
from acoustic.section_features import estimate_sections, section_candidates
from recording_timeline.audio import decode_reference
from recording_timeline.bundle import prepare

Record = dict[str, Any]
FUNCTIONS = ("intro", "verse", "prechorus", "chorus", "bridge", "solo", "outro")


def load_annotation(path: Path) -> tuple[np.ndarray, list[str]]:
    """Read onset/label files, dropping zero-length intervals."""
    points: dict[float, str] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            time, label = line.strip().split(maxsplit=1)
            points[float(time)] = label.strip()
    starts = sorted(points)
    return np.column_stack((starts[:-1], starts[1:])), [points[t] for t in starts[:-1]]


def function_name(label: str) -> str:
    normalized = re.sub(r"[-_ ]|\d+$", "", label.lower().strip())
    return normalized if normalized in FUNCTIONS else "unknown"


def load_functional_annotation(path: Path, raw: Path | None = None) -> tuple[np.ndarray, list[str]]:
    """Resolve simultaneous SALAMI roles using the final human row at each timestamp.

    Multiple roles on that row describe one interval. Earlier rows at the same
    time have zero duration. Parsed single-label intervals retain their labels.
    """
    points: dict[float, list[str]] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            time, label = line.strip().split(maxsplit=1)
            points.setdefault(float(time), []).append(label.strip())
    human: dict[float, str] = {}
    if raw is not None:
        for line in raw.read_text().splitlines():
            if line.strip():
                time, label = line.strip().split(maxsplit=1)
                human[float(time)] = label
    starts = sorted(points)
    labels = []
    for onset in starts[:-1]:
        if len(points[onset]) > 1 and raw is not None:
            roles = {function_name(token) for token in human[onset].split(",")}
            labels.append("|".join(name for name in FUNCTIONS if name in roles) or "unknown")
        else:
            labels.append(function_name(points[onset][-1]))
    return np.column_stack((starts[:-1], starts[1:])), labels


def functional_frames(row: Record, end: float) -> tuple[list[float], list[frozenset[str]]]:
    """Sample requested human roles, counting each eligible frame once."""
    from importlib import import_module

    util = import_module("mir_eval.util")
    path = Path(row["function"])
    raw = path.parent.parent / "textfile1.txt" if row["dataset"] != "harmonix" else None
    intervals, names = load_functional_annotation(path, raw)
    intervals, names = clip(intervals, names, end)
    times, sampled = util.intervals_to_samples(intervals, names)
    return times, [frozenset(name.split("|")).intersection(FUNCTIONS) for name in sampled]


def section_groups(sections: list[Record]) -> list[str]:
    """Transitive closure of the baseline's explicit similar-passage links."""
    if all("repeat_group" in section.get("evidence", {}) for section in sections):
        return [str(section["evidence"]["repeat_group"]) for section in sections]
    parents = list(range(len(sections)))

    def root(i: int) -> int:
        while parents[i] != i:
            i = parents[i]
        return i

    for i, section in enumerate(sections):
        for match in section.get("evidence", {}).get("similar_passages", []):
            parents[root(i)] = root(int(match["section"]) - 1)
    return [str(root(i)) for i in range(len(sections))]


def candidate_function(section: Record) -> str:
    value = section.get("evidence", {}).get(
        "functional_label", section["name"].removesuffix(" candidate")
    )
    return function_name(value) if isinstance(value, str) else "unknown"


def clip(intervals: np.ndarray, labels: list[str], end: float) -> tuple[np.ndarray, list[str]]:
    mask = (intervals[:, 0] < end) & (intervals[:, 1] > 0)
    selected = np.clip(intervals[mask], 0, end)
    retained = [label for label, keep in zip(labels, mask) if keep]
    if selected[0, 0] > 0:
        selected = np.vstack(([0, selected[0, 0]], selected))
        retained.insert(0, "unknown-leading")
    if selected[-1, 1] < end:
        selected = np.vstack((selected, [selected[-1, 1], end]))
        retained.append("unknown-trailing")
    return selected, retained


def fast_pairwise(reference: list[str], estimate: list[str]) -> tuple[float, float, float]:
    """Same frame-pair counts as mir_eval.segment.pairwise, using contingency counts."""
    _, truth = np.unique([label.casefold() for label in reference], return_inverse=True)
    _, pred = np.unique([label.casefold() for label in estimate], return_inverse=True)
    width = int(np.max(pred)) + 1

    def pairs(counts: np.ndarray) -> float:
        return float(np.sum(counts * (counts - 1)) / 2)

    correct = pairs(np.bincount(truth * width + pred))
    predicted = pairs(np.bincount(pred))
    actual = pairs(np.bincount(truth))
    p, r = correct / predicted if predicted else 0.0, correct / actual if actual else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def score(row: Record, sections: list[Record], *, fast: bool = False) -> dict[str, float]:
    # mir_eval is an experiment-only dependency, imported on the scoring path.
    from importlib import import_module

    segment = import_module("mir_eval.segment")
    util = import_module("mir_eval.util")
    reference, labels = load_annotation(Path(row["upper"]))
    estimate = np.asarray([[s["start"], s["end"]] for s in sections])
    end = float(min(reference[-1, 1], estimate[-1, 1]))
    reference, labels = clip(reference, labels, end)
    estimate, groups = clip(estimate, section_groups(sections), end)
    result = {}
    for window in (0.5, 3.0):
        values = segment.detection(reference, estimate, window=window, trim=True)
        for name, number in zip(("p", "r", "f"), values):
            result[f"boundary_{window}_{name}"] = float(number)
    if fast:
        pair = fast_pairwise(
            util.intervals_to_samples(reference, labels)[1],
            util.intervals_to_samples(estimate, groups)[1],
        )
    else:
        pair = segment.pairwise(reference, labels, estimate, groups, frame_size=0.1)
    for name, number in zip(("p", "r", "f"), pair):
        result[f"pairwise_{name}"] = float(number)
    times, functional = functional_frames(row, end)
    estimated = np.asarray([[s["start"], s["end"]] for s in sections])
    estimated, names = clip(estimated, list(map(candidate_function, sections)), end)
    predicted = util.interpolate_intervals(estimated, names, times)
    eligible = np.asarray([bool(roles) for roles in functional])
    correct = np.asarray([name in roles for name, roles in zip(predicted, functional)])
    predicted_names = np.asarray(predicted)
    if eligible.any():
        result["functional_accuracy"] = float(np.mean(correct[eligible]))
        result["functional_coverage"] = float(
            np.mean(np.isin(predicted_names[eligible], FUNCTIONS))
        )
    result["functional_reference_frames"] = float(eligible.sum())
    result["functional_correct_frames"] = float(np.sum(correct))
    for name in FUNCTIONS:
        mask = np.asarray([name in roles for roles in functional])
        result[f"functional_{name}_reference"] = float(np.sum(mask))
        result[f"functional_{name}_correct"] = float(np.sum(mask & (predicted_names == name)))
    return result


def cache(row: Record, output: Path) -> None:
    folder = output / f"{row['dataset']}-{row['id']}"
    if not (folder / "manifest.json").exists():
        if hashlib.sha256(Path(row["audio"]).read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Source hash changed: {row['id']}")
        prepare(folder, title=row["title"], original=Path(row["audio"]))
    descriptors = folder / "descriptors.npy"
    if not descriptors.exists():
        manifest = json.loads((folder / "manifest.json").read_text())
        bars = manifest["timeline"]["bars"]
        np.save(descriptors, bar_descriptors(decode_reference(folder / "audio.flac"), bars))


def evaluate(row: Record, output: Path, phrase_directory: Path | None) -> Record:
    folder = output / f"{row['dataset']}-{row['id']}"
    manifest = json.loads((folder / "manifest.json").read_text())
    for field in ("upper", "function"):
        key = row.get(f"{field}_sha256")
        if key and hashlib.sha256(Path(row[field]).read_bytes()).hexdigest() != key:
            raise ValueError(f"Reference annotation changed: {row['id']} {field}")
    if (
        hashlib.sha256((folder / "audio.flac").read_bytes()).hexdigest()
        != manifest["audio"]["sha256"]
    ):
        raise ValueError(f"Prepared audio changed: {row['id']}")
    bars = manifest["timeline"]["bars"]
    samples = decode_reference(folder / "audio.flac")
    energies = [_db(samples[round(b["start"] * RATE) : round(b["end"] * RATE)]) for b in bars]
    phrases = []
    if phrase_directory is not None:
        source = json.loads((phrase_directory / row["id"] / "source.json").read_text())
        if source["mix_sha256"] != manifest["audio"]["sha256"] or source["timeline"] != bars:
            raise ValueError(f"Phrase evidence belongs to a different clock: {row['id']}")
        phrases = source["phrases"]
    baseline = section_candidates(bars, energies, phrases)
    candidate, basis = estimate_sections(bars, energies, phrases, samples)
    reference, _ = load_annotation(Path(row["upper"]))
    boundaries = reference[1:, 0]
    boundaries = boundaries[boundaries < bars[-1]["end"]]
    bar_edges = np.asarray([bar["start"] for bar in bars[1:]])
    error = (
        np.min(abs(boundaries[:, None] - bar_edges), axis=1)
        if len(boundaries) and len(bar_edges)
        else np.full(len(boundaries), np.inf)
    )
    return {
        "dataset": row["dataset"],
        "id": row["id"],
        "artist": row["artist"],
        "title": row["title"],
        "split": row["split"],
        "baseline": score(row, baseline),
        "candidate": score(row, candidate),
        "baseline_sections": baseline,
        "candidate_sections": candidate,
        "candidate_basis": basis,
        "prepared_sha256": manifest["audio"]["sha256"],
        "baseline_manifest_equal": baseline == manifest["timeline"]["sections"]
        if not phrases
        else None,
        "grid_boundary_coverage_0.5": float(np.mean(error <= 0.5)) if len(error) else None,
        "grid_boundary_coverage_3": float(np.mean(error <= 3.0)) if len(error) else None,
    }


def paired_summary(rows: list[Record]) -> Record:
    summary: Record = {"items": len(rows)}
    metrics = (
        "boundary_0.5_p",
        "boundary_0.5_r",
        "boundary_0.5_f",
        "boundary_3.0_p",
        "boundary_3.0_r",
        "boundary_3.0_f",
        "pairwise_p",
        "pairwise_r",
        "pairwise_f",
        "functional_accuracy",
        "functional_coverage",
    )
    for metric in metrics:
        values = np.asarray(
            [
                (row["baseline"][metric], row["candidate"][metric])
                for row in rows
                if metric in row["baseline"] and metric in row["candidate"]
            ]
        )
        if not len(values):
            continue
        delta = values[:, 1] - values[:, 0]
        rng = np.random.default_rng(20261203)
        resamples = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(axis=1)
        summary[metric] = {
            "items": len(values),
            "baseline_mean": float(values[:, 0].mean()),
            "baseline_sd": float(values[:, 0].std()),
            "candidate_mean": float(values[:, 1].mean()),
            "candidate_sd": float(values[:, 1].std()),
            "paired_delta_mean": float(delta.mean()),
            "paired_delta_ci95": np.percentile(resamples, [2.5, 97.5]).tolist(),
            "better": int(np.sum(delta > 1e-9)),
            "equal": int(np.sum(abs(delta) <= 1e-9)),
            "worse": int(np.sum(delta < -1e-9)),
        }
    for name in FUNCTIONS:
        ref_frames = sum(row["baseline"][f"functional_{name}_reference"] for row in rows)
        summary[f"functional_{name}"] = {
            "reference_frames": int(ref_frames),
            "baseline_correct_frames": int(
                sum(row["baseline"][f"functional_{name}_correct"] for row in rows)
            ),
            "candidate_correct_frames": int(
                sum(row["candidate"][f"functional_{name}_correct"] for row in rows)
            ),
        }
    for window in ("0.5", "3"):
        key = f"grid_boundary_coverage_{window}"
        coverage = [row[key] for row in rows if row[key] is not None]
        summary[key] = float(np.mean(coverage)) if coverage else None
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--split", choices=("tune", "test"), required=True)
    parser.add_argument("--evaluate", type=Path, help="Compare baseline and product; write JSON")
    parser.add_argument("--phrases", type=Path, help="Directory containing ID/source.json evidence")
    args = parser.parse_args()
    results = []
    for row in json.loads(args.manifest.read_text()):
        if row["split"] == args.split:
            if args.evaluate:
                results.append(evaluate(row, args.cache, args.phrases))
            else:
                cache(row, args.cache)
            print(row["dataset"], row["id"], flush=True)
    if args.evaluate:
        by_dataset = {}
        for dataset in sorted({row["dataset"] for row in results}):
            by_dataset[dataset] = paired_summary(
                [row for row in results if row["dataset"] == dataset]
            )
        args.evaluate.write_text(
            json.dumps(
                {
                    "split": args.split,
                    "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                    "summary": paired_summary(results),
                    "by_dataset": by_dataset,
                    "items": results,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
