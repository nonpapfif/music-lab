"""Evaluate note decoding on fixed separated guitar mixtures, without changing stem audio."""

from __future__ import annotations

import argparse
import importlib
import itertools
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from acoustic.features import RATE, Audio
from acoustic.file_identity import file_sha256
from acoustic.media import decode
from acoustic.note_model import HOP, MARGIN, SHA256, BasicPitch, NoteSpan
from research.guitar_mix_data import read_json, rms, stereo, write_json
from research.transcription_gt.basic import SAMPLE_STEP, Settings, decode_frames
from research.transcription_gt.metrics import score
from stem_separation.runtime import assets_root

BASELINE = Settings(0.47, 0.70, 7)
STEP = SAMPLE_STEP / RATE
SW_SHA256 = "100ecbba1c52129a573a665e2d5da785ad2f42fcb940d005079a7d82cac73ee6"


@dataclass(frozen=True)
class Policy:
    frame: float = 0.47
    onset: float = 0.70
    minimum: int = 7
    anchor: int = 0
    bleed: float = 0.0
    confidence: float = 1.0
    string_range: str = "none"
    ensemble: float = 0.0
    method: str = "frame"
    gap: int = 2
    dominance_min: float = 0.0
    dominance_max: float = 1e9


def capture(model: BasicPitch, source: Path) -> tuple[Audio, Audio, int, list[NoteSpan]]:
    class Capture:
        def __init__(self, session: Any):
            self.session = session
            self.notes: list[Audio] = []
            self.attacks: list[Audio] = []

        def run(self, outputs: Any, inputs: Any) -> Any:
            note, onset = self.session.run(outputs, inputs)
            self.notes.append(note[0, MARGIN:-MARGIN])
            self.attacks.append(onset[0, MARGIN:-MARGIN])
            return note, onset

    x = decode(source)
    recorded = Capture(model.session)
    session = model.session
    model.session = recorded
    original: list[NoteSpan] = []
    try:
        model.predict(x, family="guitar", guitar_baseline=original)
    finally:
        model.session = session
    count = int(np.ceil(len(x) / SAMPLE_STEP))
    frames = np.concatenate(recorded.notes)[:count]
    attacks = np.concatenate(recorded.attacks)[:count]
    if decode_frames(frames, attacks, len(x), BASELINE) != original:
        raise AssertionError("Baseline capture differs from the shipped guitar decoder")
    return frames, attacks, len(x), original


def pitch_energy(samples: Audio) -> Audio:
    """Pitch-specific harmonic amplitude on a 256-sample clock."""
    # Match centered, zero-padded STFT framing without retaining the full
    # song's 4097-bin complex spectrogram.
    padded = np.pad(samples, (1024, 1024 + (-len(samples) % HOP)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, 2048)[::HOP]
    window = signal.windows.hann(2048, sym=False)
    bands = []
    for index in range(88):
        frequency = 440 * 2 ** ((index + 21 - 69) / 12)
        ranges = []
        for harmonic in range(1, 5):
            position = frequency * harmonic * 8192 / RATE
            if position >= 4095:
                break
            center = round(position)
            width = max(1, round(position * 0.015))
            ranges.append((max(0, center - width), center + width + 1, harmonic))
        bands.append(ranges)
    energy = np.zeros((len(frames), 88))
    for start in range(0, len(frames), 256):
        stop = min(start + 256, len(frames))
        magnitude = np.abs(np.fft.rfft(frames[start:stop] * window, n=8192)) / np.sum(window)
        for index, ranges in enumerate(bands):
            for lo, hi, harmonic in ranges:
                energy[start:stop, index] += magnitude[:, lo:hi].max(axis=1) / harmonic
    return energy


def competitors(row: dict[str, Any], folder: Path) -> dict[str, Path]:
    if "separation" in row:
        stems = {name: Path(path) for name, path in row["separation"].items()}
        for name, path in stems.items():
            key = "sw-" + name if name != "mega-guitar" else name
            if file_sha256(path) != row["separation_sha256"][key]:
                raise ValueError(f"Prior separation hash differs: {path}")
        return stems
    manifest = read_json(folder / "separated" / row["id"] / "manifest.json")
    if (
        manifest["status"] != "completed"
        or manifest["model"] != "guitar-bsroformer"
        or manifest["input_sha256"] != row["mixture_sha256"]
        or manifest["model_sha256"] != SW_SHA256
    ):
        raise ValueError(f"Wrong separation identity: {row['id']}")
    stems = {}
    for item in manifest["stems"]:
        path = Path(item["flac"])
        if file_sha256(path) != item["flac_sha256"]:
            raise ValueError(f"Changed separated audio: {path}")
        stems[item["name"]] = path
    return stems


def cache(row: dict[str, Any], folder: Path, model: BasicPitch) -> None:
    target = folder / "features" / (row["id"] + ".npz")
    stems = competitors(row, folder)
    stem_hashes = {k: file_sha256(p) for k, p in stems.items()}
    if target.exists():
        receipt = read_json(target.with_suffix(".json"))
        if (
            receipt["stem_sha256"] != stem_hashes
            or receipt.get("checkpoint_sha256", SHA256) != SHA256
        ):
            raise ValueError(f"Cached features belong to another input/model: {row['id']}")
        return
    activity, attacks, count, baseline = capture(model, stems["guitar"])
    clean_path = Path(row["clean"])
    if file_sha256(clean_path) != row["clean_sha256"]:
        raise ValueError(f"Changed clean guitar: {clean_path}")
    _, _, _, clean = capture(model, clean_path)
    guitars = pitch_energy(decode(stems["guitar"]))
    others = np.zeros_like(guitars)
    for name, path in stems.items():
        if name in {"guitar", "drums", "mega-guitar"}:
            continue
        energy = pitch_energy(decode(path))
        if energy.shape != guitars.shape:
            raise ValueError("Compared stems are not aligned")
        others = np.maximum(others, energy)
    data: dict[str, Any] = {
        "activity": activity,
        "attacks": attacks,
        "count": count,
        "guitar_energy": guitars,
        "other_energy": others,
    }
    if "mega-guitar" in stems:
        data["mega_activity"], data["mega_attacks"], mega_count, _ = capture(
            model, stems["mega-guitar"]
        )
        if mega_count != count:
            raise ValueError("Ensemble clocks differ")
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        target.with_suffix(".json"),
        {
            "baseline": [asdict(n) for n in baseline],
            "clean": [asdict(n) for n in clean],
            "stem_sha256": stem_hashes,
            "checkpoint_sha256": SHA256,
        },
    )
    np.savez_compressed(target, **data)


def energy_ratio(note: NoteSpan, guitar: Audio, other: Audio) -> float:
    return energy_level(note, guitar) / max(energy_level(note, other), 1e-8)


def energy_level(note: NoteSpan, energy: Audio) -> float:
    begin = max(0, round((note.start + 0.025) * RATE / HOP))
    end = max(begin + 1, round(min(note.end, note.start + 0.15) * RATE / HOP))
    begin = min(begin, len(energy) - 1)
    end = min(end, len(energy))
    k = note.pitch - 21
    return float(np.mean(energy[begin:end, k]))


def onset_first(activity: Audio, attacks: Audio, count: int, policy: Policy) -> list[NoteSpan]:
    """Use onset peaks to enter notes; allow short frame-posterior dropouts during sustain."""
    spans: list[NoteSpan] = []
    maximum_time = count / RATE
    for index in range(activity.shape[1]):
        values = activity[:, index]
        peaks = signal.find_peaks(
            attacks[:, index], height=policy.onset, distance=4, prominence=0.12
        )[0]
        peaks = [
            p
            for p in peaks
            if np.max(values[max(0, p - 2) : min(len(values), p + 7)]) >= policy.frame
        ]
        used = np.zeros(len(values), dtype=bool)
        for start, ceiling in itertools.pairwise([*peaks, len(values)]):
            stop = start
            below = 0
            while stop < ceiling and below < policy.gap:
                below = below + 1 if values[stop] < policy.frame else 0
                stop += 1
            # Onsets may slightly precede note energy; look for the first supported frame.
            if stop - below - start < policy.minimum:
                future = np.flatnonzero(values[start : min(ceiling, start + 7)] >= policy.frame)
                if not len(future):
                    continue
                stop = start + int(future[0])
                below = 0
                while stop < ceiling and below < policy.gap:
                    below = below + 1 if values[stop] < policy.frame else 0
                    stop += 1
            end = stop - below
            if end - start < policy.minimum:
                continue
            used[start:end] = True
            spans.append(
                NoteSpan(
                    index + 21,
                    start * STEP,
                    min(maximum_time, end * STEP),
                    round(float(np.mean(values[start:end])), 3),
                )
            )
        # A sustained legato note may lack a distinct onset peak. Admit only strong
        # residual activity, avoiding a duplicate of an already decoded event.
        remaining = (values >= policy.frame) & ~used
        edges = np.flatnonzero(np.diff(np.r_[False, remaining, False]))
        for begin, end in edges.reshape(-1, 2):
            if end - begin < policy.minimum or (
                (begin > 0 and used[begin - 1]) or (end < len(used) and used[end])
            ):
                continue
            strength = float(np.mean(values[begin:end]))
            if strength < 0.5:
                continue
            spans.append(
                NoteSpan(
                    index + 21, begin * STEP, min(maximum_time, end * STEP), round(strength, 3)
                )
            )
    return sorted(spans, key=lambda note: note.start)


def decode_policy(
    data: Any, policy: Policy, *, spans: list[NoteSpan] | None = None
) -> list[NoteSpan]:
    activity, attacks = data["activity"], data["attacks"]
    if policy.dominance_min or policy.dominance_max < 1e9:
        own = float(np.mean(np.max(data["guitar_energy"], axis=1)))
        other = float(np.mean(np.max(data["other_energy"], axis=1)))
        dominance = own / max(other, 1e-8)
        if not policy.dominance_min <= dominance <= policy.dominance_max:
            return decode_frames(activity, attacks, int(data["count"]), BASELINE)
    if policy.ensemble:
        weight = policy.ensemble
        activity = (1 - weight) * activity + weight * data["mega_activity"]
        attacks = (1 - weight) * attacks + weight * data["mega_attacks"]
    if spans is None:
        if policy.method == "onset":
            spans = onset_first(activity, attacks, int(data["count"]), policy)
        else:
            spans = decode_frames(
                activity,
                attacks,
                int(data["count"]),
                Settings(policy.frame, policy.onset, policy.minimum),
            )
    result: list[NoteSpan] = []
    last_end: dict[int, float] = {}
    for note in spans:
        k = note.pitch - 21
        if policy.anchor:
            a = round(note.start / STEP)
            left = max(0, a - policy.anchor)
            right = min(len(attacks), a + policy.anchor + 1)
            peak = left + int(np.argmax(attacks[left:right, k]))
            onset = peak * STEP
            if attacks[peak, k] >= 0.30 and onset < note.end - STEP:
                onset = max(onset, last_end.get(note.pitch, 0.0))
                if onset < note.end:
                    note = NoteSpan(note.pitch, onset, note.end, note.score)
        if policy.string_range != "none" and not 40 <= note.pitch <= 88:
            if policy.string_range == "reject":
                continue
            corrected = note.pitch + (12 if note.pitch < 40 else -12)
            if 40 <= corrected <= 88:
                start, end = round(note.start / STEP), round(note.end / STEP)
                support = activity[start : max(start + 1, end), corrected - 21]
                if len(support) and np.mean(support) >= 0.5 * note.score:
                    note = NoteSpan(corrected, note.start, note.end, note.score)
        if (
            policy.bleed
            and note.score <= policy.confidence
            and energy_ratio(note, data["guitar_energy"], data["other_energy"]) < policy.bleed
        ):
            continue
        result.append(note)
        last_end[note.pitch] = note.end
    return sorted(result, key=lambda n: n.start)


def onset_f1(reference: list[dict[str, Any]], estimate: list[NoteSpan]) -> float:
    """Maximum same-pitch onset matching in sorted time order (50 ms inclusive)."""
    if not reference and not estimate:
        return 0.0
    ref: dict[int, list[float]] = defaultdict(list)
    est: dict[int, list[float]] = defaultdict(list)
    for note in reference:
        ref[note["pitch"]].append(note["start"])
    for prediction in estimate:
        est[prediction.pitch].append(prediction.start)
    matches = 0
    for pitch, values in ref.items():
        starts = sorted(values)
        predicted = sorted(est.get(pitch, []))
        i = j = 0
        while i < len(starts) and j < len(predicted):
            diff = predicted[j] - starts[i]
            if diff < -0.05000000001:
                j += 1
            elif diff > 0.05000000001:
                i += 1
            else:
                matches += 1
                i += 1
                j += 1
    return 2 * matches / (len(reference) + len(estimate))


def grouped_mean(rows: list[dict[str, Any]], values: list[float]) -> float:
    groups: dict[str, list[float]] = defaultdict(list)
    for row, value in zip(rows, values, strict=True):
        groups[row["cohort"]].append(value)
    return float(np.mean([np.mean(v) for v in groups.values()]))


def matching(
    reference: list[dict[str, Any]], estimate: list[dict[str, Any]]
) -> list[tuple[int, int]]:
    if not reference or not estimate:
        return []
    transcription = importlib.import_module("mir_eval.transcription")
    return transcription.match_notes(
        np.array([[n["start"], n["end"]] for n in reference]),
        np.array([440 * 2 ** ((n["pitch"] - 69) / 12) for n in reference]),
        np.array([[n["start"], n["end"]] for n in estimate]),
        np.array([440 * 2 ** ((n["pitch"] - 69) / 12) for n in estimate]),
        onset_tolerance=0.05,
        pitch_tolerance=50,
        offset_ratio=None,
        strict=False,
    )


def attribute(
    reference: list[dict[str, Any]],
    estimate: list[dict[str, Any]],
    clean: list[dict[str, Any]],
    other: list[dict[str, Any]],
) -> dict[str, Any]:
    """Disjoint diagnostic associations, not an assertion of causal source identity."""
    pairs = matching(reference, estimate)
    clean_pairs = matching(reference, clean)
    ref_matches = {i for i, _ in pairs}
    clean_matches = {i for i, _ in clean_pairs}
    used = {j for _, j in pairs}
    extras = [n for j, n in enumerate(estimate) if j not in used]
    # General MIDI percussion numbers do not describe sounding pitch.
    other = [note for note in other if note["family"] != "drums"]
    bleed = matching(other, extras)
    used_bleed = {j for _, j in bleed}
    by_family: dict[str, int] = defaultdict(int)
    for i, _ in bleed:
        by_family[other[i]["family"]] += 1
    remaining = [n for j, n in enumerate(extras) if j not in used_bleed]
    matched_clean = {k for _, k in clean_pairs}
    clean_extras = [n for j, n in enumerate(clean) if j not in matched_clean]
    intrinsic = len(matching(clean_extras, remaining))
    return {
        "separation_associated_misses": len(clean_matches - ref_matches),
        "missed_in_clean_and_separated": len(reference) - len(clean_matches | ref_matches),
        "recovered_only_after_separation": len(ref_matches - clean_matches),
        "extra_associated_with_other_reference": dict(by_family),
        "extra_also_in_clean": intrinsic,
        "extra_unexplained": len(remaining) - intrinsic,
    }


def known_backing_energy(row: dict[str, Any]) -> dict[str, Audio]:
    """Measure the true controlled backing contributions, not separator estimates."""
    files = {Path(path): digest for path, digest in row["backing_sources"].items()}
    audio = {}
    for path, digest in files.items():
        if file_sha256(path) != digest:
            raise ValueError(f"Backing source changed: {path}")
        audio[path.stem] = stereo(path, row["backing_start_frame"], row["duration"])
    summed = sum((audio[n] for n in ("bass", "drums")), audio["vocals"])
    backing = stereo(Path(row["backing"]), 0, row["duration"])
    gain = rms(backing) / rms(summed)
    return {
        "guitar": pitch_energy(decode(Path(row["clean"]))),
        **{
            name: pitch_energy(signal.resample_poly(values.mean(axis=1) * gain, 1, 2))
            for name, values in audio.items()
            if name in {"bass", "vocals"}
        },
    }


def backing_dominant_extras(
    reference: list[dict[str, Any]],
    estimate: list[dict[str, Any]],
    clean: list[dict[str, Any]],
    energy: dict[str, Audio],
) -> dict[str, int]:
    """Proxy for interference among unmatched notes not already made on clean guitar."""
    used = {j for _, j in matching(reference, estimate)}
    extras = [note for j, note in enumerate(estimate) if j not in used]
    clean_used = {j for _, j in matching(reference, clean)}
    clean_extras = [note for j, note in enumerate(clean) if j not in clean_used]
    explained_clean = {j for _, j in matching(clean_extras, extras)}
    counts: dict[str, int] = defaultdict(int)
    for j, note in enumerate(extras):
        if j in explained_clean:
            continue
        span = NoteSpan(**note)
        winner = max(("bass", "vocals"), key=lambda name: energy_level(span, energy[name]))
        rival = energy_level(span, energy[winner])
        own = energy_level(span, energy["guitar"])
        if rival > max(4 * own, 1e-4):
            counts[winner] += 1
    return dict(counts)


def paired_interval(
    rows: list[dict[str, Any]], confidence: float = 0.95
) -> tuple[float, float, float]:
    """Resample composition clusters (paired), not individual attacks."""
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        groups[row["cluster"]].append(
            row["candidate"]["onset"]["f1"] - row["baseline"]["onset"]["f1"]
        )
    values = list(groups.values())
    rng = np.random.default_rng(20261203)
    bootstrap = np.array(
        [
            np.mean([d for index in indices for d in values[index]])
            for indices in rng.integers(0, len(values), size=(10000, len(values)))
        ]
    )
    means = [delta for group in values for delta in group]
    tail = 50 * (1 - confidence)
    return (
        float(np.mean(means)),
        float(np.percentile(bootstrap, tail)),
        float(np.percentile(bootstrap, 100 - tail)),
    )


def load_items(folder: Path, split: str) -> list[dict[str, Any]]:
    return [item for item in read_json(folder / "frozen.json")["items"] if item["split"] == split]


def separate(folder: Path, *, limit_seconds: int) -> None:
    """Run the existing production separator; caller must hold the machine lock."""
    runtime = assets_root() / "environments/msst/bin/python"
    started = time.monotonic()
    rows = load_items(folder, "tune") + load_items(folder, "test")
    for row in rows:
        if "separation" in row:
            continue
        out = folder / "separated" / row["id"]
        if (out / "manifest.json").exists():
            manifest = read_json(out / "manifest.json")
            if manifest["status"] == "completed":
                competitors(row, folder)
                continue
        if time.monotonic() - started >= limit_seconds:
            break
        if file_sha256(Path(row["mixture"])) != row["mixture_sha256"]:
            raise ValueError(f"Changed mixture: {row['id']}")
        out.mkdir(parents=True, exist_ok=True)
        command = [
            str(runtime),
            "-m",
            "stem_separation.local_separate",
            "--model",
            "guitar-bsroformer",
            "--input",
            row["mixture"],
            "--output",
            str(out),
            "--targets",
            "guitar",
            "piano",
            "other",
            "bass",
            "vocals",
            "drums",
        ]
        with (out / "command.log").open("a") as stream:
            stream.write(" ".join(command) + "\n")
            stream.flush()
            subprocess.run(
                command, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=240
            )
        competitors(row, folder)
        print(row["id"], flush=True)


def tune(folder: Path, *, slakh_only: bool) -> None:
    rows = load_items(folder, "tune")
    if slakh_only:
        rows = [row for row in rows if row["cohort"] == "slakh"]
    data = [dict(np.load(folder / "features" / (row["id"] + ".npz"))) for row in rows]
    records: list[dict[str, Any]] = []

    def trial(policy: Policy, spans: list[list[NoteSpan]] | None = None) -> float:
        predecoded: list[list[NoteSpan] | None] = (
            list(spans) if spans is not None else [None] * len(data)
        )
        estimates = [
            decode_policy(d, policy, spans=s) for d, s in zip(data, predecoded, strict=True)
        ]
        values = [
            onset_f1(row["reference"], notes) for row, notes in zip(rows, estimates, strict=True)
        ]
        value = grouped_mean(rows, values)
        records.append({"policy": asdict(policy), "mean": value, "items": values})
        return value

    trial(Policy())
    frame_grid = itertools.product((0.20, 0.29, 0.38, 0.47, 0.56), (0.35, 0.52, 0.70), (4, 7, 10))
    for frame, onset, minimum in frame_grid:
        policy = Policy(frame, onset, minimum)
        if policy != Policy():
            trial(policy)
    for frame, onset, minimum, gap in itertools.product(
        (0.20, 0.38, 0.47), (0.35, 0.52, 0.70), (4, 7), (2, 4)
    ):
        trial(Policy(frame, onset, minimum, method="onset", gap=gap))
    # Coordinate sweep on the four highest-scoring decoder settings; no held-out data.
    front = sorted(records, key=lambda r: r["mean"], reverse=True)[:4]
    for record in front:
        policy = Policy(**record["policy"])
        decoded = [decode_policy(d, policy) for d in data]
        for anchor, bleed, confidence, range_mode in itertools.product(
            (0, 4, 7),
            (0.0, 0.125, 0.25, 0.5, 1.0),
            (0.65, 0.85, 1.0),
            ("none", "reject", "correct"),
        ):
            variant = Policy(
                policy.frame,
                policy.onset,
                policy.minimum,
                anchor,
                bleed,
                confidence,
                range_mode,
                method=policy.method,
                gap=policy.gap,
            )
            trial(variant, decoded)
    if not slakh_only:
        # A fixed contextual threshold may be preferable to applying a weaker
        # note admission threshold to every highly contaminated guitar estimate.
        eligible = [
            r
            for r in records
            if r["policy"]["string_range"] == "none" and not r["policy"]["ensemble"]
        ]
        candidates: set[Policy] = set()
        ranked_fixed = sorted(eligible, key=lambda r: r["mean"], reverse=True)
        for record in ranked_fixed:
            policy = Policy(**record["policy"])
            # Irrelevant confidence settings otherwise repeat the same sweep.
            if not policy.bleed:
                policy = Policy(**(asdict(policy) | {"confidence": 1.0}))
            candidates.add(policy)
            if len(candidates) >= 8:
                break
        for policy in sorted(candidates, key=lambda p: repr(p)):
            for threshold in (0.25, 0.5, 1.0, 2.0):
                for lower, upper in ((0.0, threshold), (threshold, 1e9)):
                    trial(
                        Policy(
                            **(asdict(policy) | {"dominance_min": lower, "dominance_max": upper})
                        )
                    )
    if slakh_only:
        for ensemble in (0.25, 0.5, 0.75, 1.0):
            trial(Policy(ensemble=ensemble))
    ranked = sorted(
        records,
        key=lambda r: (
            r["mean"]
            - (0.005 if r["policy"]["dominance_min"] or r["policy"]["dominance_max"] < 1e9 else 0.0)
        ),
        reverse=True,
    )
    suffix = "slakh" if slakh_only else "all"
    write_json(
        folder / f"tuning-{suffix}.json",
        {"items": [row["id"] for row in rows], "ranked": ranked},
    )
    print(ranked[0], flush=True)


def select(folder: Path, *, human_focused: bool = False) -> None:
    """Select once on tuning data; no hard tuning or extra separator is presumed."""
    rows = load_items(folder, "tune")
    tuning_path = folder / "tuning-all.json"
    tuning = read_json(tuning_path)
    if tuning["items"] != [row["id"] for row in rows]:
        raise ValueError("Tuning rows changed")
    data = [dict(np.load(folder / "features" / (row["id"] + ".npz"))) for row in rows]
    baseline = next(record for record in tuning["ranked"] if Policy(**record["policy"]) == Policy())

    def offsets(policy: Policy) -> float:
        scores = [
            score(row["reference"], [asdict(n) for n in decode_policy(d, policy)])["offset"]["f1"]
            for row, d in zip(rows, data, strict=True)
        ]
        return grouped_mean(rows, scores)

    baseline_offset = offsets(Policy())
    ranked = tuning["ranked"]
    if human_focused:
        human_groups = [
            [i for i, row in enumerate(rows) if row["cohort"] == cohort]
            for cohort in ("egset12", "guitarset")
        ]

        def human_objective(record: dict[str, Any]) -> float:
            policy = Policy(**record["policy"])
            return float(
                np.mean([np.mean([record["items"][i] for i in group]) for group in human_groups])
            ) - (0.005 if policy.dominance_min or policy.dominance_max < 1e9 else 0.0)

        ranked = sorted(ranked, key=human_objective, reverse=True)
    seen: set[Policy] = set()
    considered = []
    for record in ranked:
        policy = Policy(**record["policy"])
        # Preserve pitch-shifted and alternate-tuning guitar possibilities by default.
        if policy.ensemble or policy.string_range != "none" or policy in seen:
            continue
        seen.add(policy)
        differences = [
            value - base for value, base in zip(record["items"], baseline["items"], strict=True)
        ]
        cohort_delta = {
            cohort: float(
                np.mean(
                    [
                        delta
                        for row, delta in zip(rows, differences, strict=True)
                        if row["cohort"] == cohort
                    ]
                )
            )
            for cohort in {row["cohort"] for row in rows}
        }
        if human_focused:
            if (
                min(cohort_delta[cohort] for cohort in ("egset12", "guitarset")) < -1e-9
                or cohort_delta["slakh"] < -0.025
            ):
                continue
        elif min(cohort_delta.values()) < -0.01:
            continue
        offset = offsets(policy)
        considered.append(
            {
                "policy": asdict(policy),
                "onset": record["mean"],
                "offset": offset,
                "delta": cohort_delta,
            }
        )
        if offset >= baseline_offset - 0.02:
            write_json(
                folder / ("selection-human.json" if human_focused else "selection.json"),
                {
                    "policy": asdict(policy),
                    "tuning_manifest_sha256": file_sha256(folder / "frozen.json"),
                    "tuning_scores_sha256": file_sha256(tuning_path),
                    "baseline": {"onset": baseline["mean"], "offset": baseline_offset},
                    "objective": "human domains" if human_focused else "all domains",
                    "selected": considered[-1],
                    "considered": considered,
                },
            )
            print(considered[-1], flush=True)
            return
    raise AssertionError("The baseline should satisfy the selection rule")


def evaluate(folder: Path, split: str, selection: Path, *, tag: str = "") -> None:
    selection_record = read_json(selection)
    if selection_record["tuning_manifest_sha256"] != file_sha256(folder / "frozen.json"):
        raise ValueError("Selection belongs to another frozen manifest")
    if selection_record["tuning_scores_sha256"] != file_sha256(folder / "tuning-all.json"):
        raise ValueError("Selection calculation differs from the saved tuning scores")
    policy = Policy(**selection_record["policy"])
    results = []
    for row in load_items(folder, split):
        path = folder / "features" / (row["id"] + ".npz")
        features = dict(np.load(path))
        receipt = read_json(path.with_suffix(".json"))
        prediction = decode_policy(features, policy)
        baseline = receipt["baseline"]
        if [asdict(n) for n in decode_policy(features, Policy())] != baseline:
            raise AssertionError("Cached baseline mismatch")
        estimated = [asdict(n) for n in prediction]
        other_reference = row.get("other_reference", [])
        backing = known_backing_energy(row) if "backing_sources" in row else {}
        results.append(
            {
                "id": row["id"],
                "cohort": row["cohort"],
                "cluster": row["cluster"],
                "player": row["player"],
                "baseline": score(row["reference"], baseline),
                "candidate": score(row["reference"], estimated),
                "clean": score(row["reference"], receipt["clean"]),
                "baseline_errors": attribute(
                    row["reference"], baseline, receipt["clean"], other_reference
                ),
                "candidate_errors": attribute(
                    row["reference"], estimated, receipt["clean"], other_reference
                ),
                "baseline_backing_dominant_extras": backing_dominant_extras(
                    row["reference"], baseline, receipt["clean"], backing
                )
                if backing
                else {},
                "candidate_backing_dominant_extras": backing_dominant_extras(
                    row["reference"], estimated, receipt["clean"], backing
                )
                if backing
                else {},
            }
        )
    suffix = f"-{tag}" if tag else ""
    write_json(folder / f"results-{split}{suffix}.json", results)
    groups = sorted({row["cohort"] for row in results})
    summary = []
    for group in ["all", *groups]:
        subset = [row for row in results if group == "all" or row["cohort"] == group]
        metrics = {}
        for method in ("baseline", "candidate", "clean"):
            metrics[method] = {
                endpoint: {
                    "mean": float(np.mean([row[method][endpoint]["f1"] for row in subset])),
                    "sd": float(np.std([row[method][endpoint]["f1"] for row in subset], ddof=1)),
                }
                for endpoint in ("onset", "offset")
            }
            metrics[method].update(
                {
                    field: sum(row[method][field] for row in subset)
                    for field in (
                        "octave_errors",
                        "pitch_class_errors",
                        "reference_count",
                        "estimate_count",
                    )
                }
            )
        summary.append(
            {
                "group": group,
                "count": len(subset),
                "paired_onset_interval": paired_interval(subset),
                "paired_onset_interval_97_5": paired_interval(subset, confidence=0.975),
                "metrics": metrics,
            }
        )
    write_json(folder / f"summary-{split}{suffix}.json", summary)


def verify_product(folder: Path, selection: Path) -> None:
    """Replay the shipped mixed-guitar decoder on every independent input."""
    policy = Policy(**read_json(selection)["policy"])
    model = BasicPitch()
    verified = []
    for row in load_items(folder, "test"):
        stem = competitors(row, folder)["guitar"]
        path = folder / "features" / (row["id"] + ".npz")
        features = dict(np.load(path))
        receipt = read_json(path.with_suffix(".json"))
        expected = decode_policy(features, policy)
        waveform = decode(stem)
        admitted: list[NoteSpan] = []
        actual = model.predict(
            waveform, family="guitar", guitar_from_mix=True, guitar_baseline=admitted
        )
        if admitted != expected:
            raise AssertionError(f"Product differs from frozen candidate: {row['id']}")
        old_admitted: list[NoteSpan] = []
        clean_admitted: list[NoteSpan] = []
        baseline = model.predict(waveform, family="guitar", guitar_baseline=old_admitted)
        clean = model.predict(
            decode(Path(row["clean"])), family="guitar", guitar_baseline=clean_admitted
        )
        if [asdict(n) for n in old_admitted] != receipt["baseline"] or [
            asdict(n) for n in clean_admitted
        ] != receipt["clean"]:
            raise AssertionError(f"Legacy guitar admission changed: {row['id']}")
        for before, after in (
            (admitted, actual),
            (old_admitted, baseline),
            (clean_admitted, clean),
        ):
            if [(n.pitch, n.start, n.score) for n in before] != [
                (n.pitch, n.start, n.score) for n in after
            ]:
                raise AssertionError("Release refinement changed note admission")
        verified.append(
            {
                "id": row["id"],
                "guitar_sha256": file_sha256(stem),
                "checkpoint_sha256": SHA256,
                "baseline_count": len(baseline),
                "candidate_count": len(actual),
                "isolated_count": len(clean),
                "exact_candidate_match": True,
                "isolated_default_unchanged": True,
                "cluster": row["cluster"],
                "cohort": row["cohort"],
                "baseline_release_changed": baseline != old_admitted,
                "candidate_release_changed": actual != admitted,
                "clean_release_changed": clean != clean_admitted,
                "baseline": score(row["reference"], [asdict(n) for n in baseline]),
                "candidate": score(row["reference"], [asdict(n) for n in actual]),
                "baseline_notes": [asdict(n) for n in baseline],
                "candidate_notes": [asdict(n) for n in actual],
            }
        )
        print(row["id"], flush=True)
    write_json(folder / "product-verification.json", verified)
    summary = []
    for group in ["all", *sorted({row["cohort"] for row in verified})]:
        subset = [row for row in verified if group == "all" or row["cohort"] == group]
        summary.append(
            {
                "group": group,
                "count": len(subset),
                "paired_onset_interval": paired_interval(subset),
                "paired_onset_interval_97_5": paired_interval(subset, confidence=0.975),
                "metrics": {
                    method: {
                        endpoint: {
                            "mean": float(np.mean([row[method][endpoint]["f1"] for row in subset])),
                            "sd": float(
                                np.std([row[method][endpoint]["f1"] for row in subset], ddof=1)
                            ),
                        }
                        for endpoint in ("onset", "offset")
                    }
                    for method in ("baseline", "candidate")
                },
            }
        )
    write_json(folder / "product-summary.json", summary)


def clean_diagnostic(folder: Path, split: str, selection: Path) -> None:
    """Decode the known target contribution with the same policy, for attribution only."""
    policy = Policy(**read_json(selection)["policy"])
    model = BasicPitch()
    results = []
    for row in load_items(folder, split):
        path = folder / "features" / (row["id"] + ".npz")
        candidate = [asdict(n) for n in decode_policy(dict(np.load(path)), policy)]
        target = Path(row["clean"])
        if file_sha256(target) != row["clean_sha256"]:
            raise ValueError(f"Clean target changed: {row['id']}")
        # This is an oracle diagnostic, not a change to the isolated product route.
        admitted: list[NoteSpan] = []
        model.predict(
            decode(target), family="guitar", guitar_from_mix=True, guitar_baseline=admitted
        )
        clean = [asdict(n) for n in admitted]
        backing = known_backing_energy(row) if "backing_sources" in row else {}
        results.append(
            {
                "id": row["id"],
                "cohort": row["cohort"],
                "clean_candidate": score(row["reference"], clean),
                "separated_candidate": score(row["reference"], candidate),
                "same_decoder_errors": attribute(
                    row["reference"], candidate, clean, row.get("other_reference", [])
                ),
                "same_decoder_backing_dominant_extras": backing_dominant_extras(
                    row["reference"], candidate, clean, backing
                )
                if backing
                else {},
            }
        )
        print(row["id"], flush=True)
    write_json(folder / f"clean-diagnostic-{split}.json", results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", choices=("tune", "test", "overlap"))
    parser.add_argument("--slakh-only", action="store_true")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--evaluate", choices=("test", "overlap"))
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--select-human", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--verify-product", action="store_true")
    parser.add_argument("--clean-diagnostic", choices=("test", "overlap"))
    parser.add_argument("--separate", action="store_true")
    parser.add_argument("--limit-seconds", type=int, default=3150)
    args = parser.parse_args()
    if args.separate:
        separate(args.folder, limit_seconds=args.limit_seconds)
    if args.cache:
        if args.cache == "test" and not (args.folder / "selection.json").is_file():
            parser.error("Freeze the tuning policy with --select before independent inference")
        model = BasicPitch()
        for row in load_items(args.folder, args.cache):
            if not args.slakh_only or row["cohort"] == "slakh":
                cache(row, args.folder, model)
                print(row["id"], flush=True)
    if args.tune:
        tune(args.folder, slakh_only=args.slakh_only)
    if args.select:
        select(args.folder)
    if args.select_human:
        select(args.folder, human_focused=True)
    if args.evaluate:
        if args.selection is None:
            parser.error("--evaluate requires a frozen --selection")
        evaluate(args.folder, args.evaluate, args.selection, tag=args.tag)
    if args.verify_product:
        if args.selection is None:
            parser.error("--verify-product requires a frozen --selection")
        verify_product(args.folder, args.selection)
    if args.clean_diagnostic:
        if args.selection is None:
            parser.error("--clean-diagnostic requires a frozen --selection")
        clean_diagnostic(args.folder, args.clean_diagnostic, args.selection)


if __name__ == "__main__":
    main()
