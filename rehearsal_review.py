"""Compare one take against a passage from a recording-timeline bundle."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample_poly

Audio = NDArray[np.float64]
Json = dict[str, Any]
METHOD = "broadband-onset-correlation-v1"


def read_json(path: Path) -> Json:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def reference_passage(manifest_path: Path, start: int, end: int) -> tuple[Audio, int, Json]:
    manifest = read_json(manifest_path)
    audio = manifest["audio"]
    timeline = manifest["timeline"]
    timeline_json = json.dumps(
        timeline, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    revision = hashlib.sha256(timeline_json.encode("utf-8")).hexdigest()
    if (
        manifest["schema_version"] != 1
        or timeline["coordinate_system"] != "prepared-audio-seconds"
        or manifest["timeline_revision"] != revision
    ):
        raise ValueError("Unsupported or mismatched recording-timeline manifest")
    relative = Path(audio["path"])
    parent = manifest_path.parent.resolve()
    path = (parent / relative).resolve(strict=True)
    if relative.is_absolute() or not path.is_relative_to(parent):
        raise ValueError("Reference audio must be inside the recording-timeline bundle")
    offset = float(manifest["source"]["trim_offset_seconds"])
    if not math.isfinite(offset) or offset < 0:
        raise ValueError("Invalid original recording trim offset")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != audio["sha256"]:
            raise ValueError("Reference audio SHA-256 does not match the manifest")
        stream.seek(0)
        with sf.SoundFile(stream) as recording:
            rate = int(recording.samplerate)
            if (rate, recording.frames, recording.channels) != (
                audio["sample_rate"],
                audio["frames"],
                audio["channels"],
            ):
                raise ValueError("Reference audio format does not match the manifest")
            if not 0 <= start < end <= recording.frames:
                raise ValueError("Passage sample bounds are outside the prepared reference")
            if end - start < 2 * rate:
                raise ValueError("Choose a passage of at least two seconds")
            recording.seek(start)
            frames: Audio = recording.read(end - start, dtype="float64", always_2d=True)
    provenance = {
        "manifest": str(manifest_path.resolve()),
        "recording_id": manifest["recording_id"],
        "audio_sha256": digest,
        "timeline_revision": revision,
        "sample_rate": rate,
        "start_sample": start,
        "end_sample_exclusive": end,
        "original_start_seconds": offset + start / rate,
        "original_end_seconds": offset + end / rate,
    }
    return frames, rate, provenance


def load_take(path: Path, rate: int) -> tuple[Audio, str]:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        raw: Audio
        raw, native_rate = sf.read(stream, dtype="float64", always_2d=True)
    if not len(raw) or not np.isfinite(raw).all():
        raise ValueError("Take contains no usable audio")
    if native_rate == rate:
        return raw, digest
    divisor = math.gcd(native_rate, rate)
    return resample_poly(raw, rate // divisor, native_rate // divisor, axis=0), digest


def onset_envelope(audio: Audio, rate: int, hop: int) -> Audio:
    power = np.mean(audio * audio, axis=1)
    rms = np.sqrt(np.maximum(uniform_filter1d(power, max(1, round(0.023 * rate))), 0))
    rms = rms[::hop]
    radius = max(1, round(0.015 * rate / hop))
    padded = np.pad(rms, radius, mode="edge")
    return np.maximum(padded[2 * radius :] - padded[: -2 * radius], 0)


def estimate_lag(
    reference: Audio, take: Audio, origin: int, search: int, separation: int
) -> tuple[int | None, float | None]:
    candidates: list[tuple[float, int]] = []
    for lag in range(-search, search + 1):
        offset = origin + lag
        start = max(0, -offset)
        end = min(len(reference), len(take) - offset)
        if end - start < 0.75 * len(reference):
            continue
        ref = reference[start:end] - np.mean(reference[start:end])
        excerpt = take[start + offset : end + offset]
        test = excerpt - np.mean(excerpt)
        scale = float(np.linalg.norm(ref) * np.linalg.norm(test))
        if scale > 1e-12:
            candidates.append((float(np.dot(ref, test) / scale), lag))
    if not candidates:
        return None, None
    score, lag = max(candidates)
    runner_up = max(
        (other for other, shift in candidates if abs(shift - lag) >= separation), default=-1.0
    )
    if score < 0.35 or score - runner_up < 0.06 or abs(lag) == search:
        return None, score
    return lag, score


def timing(
    reference: Audio, take: Audio, rate: int, nominal: int, manual: float | None
) -> tuple[int, Json]:
    hop = max(1, round(rate * 0.005))
    reference_onsets = onset_envelope(reference, rate, hop)
    take_onsets = onset_envelope(take, rate, hop)
    tolerance = max(1, round(0.05 * rate / hop))
    score = None
    if manual is None:
        search = max(1, round(0.75 * rate / hop))
        lag, score = estimate_lag(
            reference_onsets, take_onsets, round(nominal / hop), search, tolerance
        )
        if lag is None:
            raise ValueError(
                "Automatic alignment is inconclusive. Set --take-start and --delay-ms manually."
            )
        aligned = (round(nominal / hop) + lag) * hop
    else:
        aligned = nominal + round(manual * rate / 1000)

    search = max(1, round(0.12 * rate / hop))
    window = round(4 * rate / hop)
    min_length = round(2 * rate / hop)
    rows = []
    for left in range(0, len(reference_onsets), window):
        right = min(left + window, len(reference_onsets))
        if right - left < min_length:
            break
        anchor = round(aligned / hop) + left
        lag, strength = estimate_lag(
            reference_onsets[left:right], take_onsets, anchor, search, tolerance
        )
        rows.append(
            {
                "offset_seconds": left * hop / rate,
                "length_seconds": min((right - left) * hop, len(reference) - left * hop) / rate,
                "residual_ms": None
                if lag is None
                else (anchor - left + lag - aligned / hop) * hop * 1000 / rate,
                "onset_correlation": strength,
            }
        )
    errors = [abs(row["residual_ms"]) for row in rows if row["residual_ms"] is not None]
    summary = {
        "method": METHOD,
        "alignment_source": "automatic" if manual is None else "manual",
        "applied_delay_ms": (aligned - nominal) * 1000 / rate,
        "onset_correlation": score,
        "hop_ms": hop * 1000 / rate,
        "windows": rows,
        "supported_windows": len(errors),
        "median_absolute_residual_ms": float(np.median(errors)) if errors else None,
        "p90_absolute_residual_ms": float(np.percentile(errors, 90)) if errors else None,
    }
    return aligned, summary


def previous_review(path: Path, reference: Json, current: Json) -> Json:
    previous = read_json(path)
    keys = (
        "recording_id",
        "audio_sha256",
        "timeline_revision",
        "sample_rate",
        "start_sample",
        "end_sample_exclusive",
    )
    if previous["schema_version"] != 1 or any(
        previous["reference"][key] != reference[key] for key in keys
    ):
        raise ValueError("Previous review must use the same recording, timeline and passage")
    before = previous["timing"]
    if before["method"] != current["method"]:
        raise ValueError("Previous review uses a different timing method")
    old_windows = {row["offset_seconds"]: row for row in before["windows"]}
    old_errors = []
    new_errors = []
    for row in current["windows"]:
        old = old_windows.get(row["offset_seconds"])
        if (
            old is not None
            and old["length_seconds"] == row["length_seconds"]
            and old["residual_ms"] is not None
            and row["residual_ms"] is not None
        ):
            old_errors.append(abs(old["residual_ms"]))
            new_errors.append(abs(row["residual_ms"]))
    delta = None
    if old_errors:
        delta = {
            "median_absolute_residual_ms": float(np.median(new_errors) - np.median(old_errors)),
            "p90_absolute_residual_ms": float(
                np.percentile(new_errors, 90) - np.percentile(old_errors, 90)
            ),
        }
    return {
        "path": str(path.resolve()),
        "take": previous["take"],
        "arrangement": previous["arrangement"],
        "presets": previous["presets"],
        "next_change": previous["next_change"],
        "shared_supported_windows": len(old_errors),
        "current_minus_previous": delta,
    }


def report_markdown(report: Json) -> str:
    timing_data = report["timing"]
    lines = [
        "# Rehearsal review",
        "",
        "Listen to [reference](reference.wav) and [aligned take](aligned-take.wav).",
        "",
        f"- Arrangement revision {report['arrangement']}",
        f"- Presets {', '.join(report['presets'])}",
        (
            f"- Applied delay {timing_data['applied_delay_ms']:+.1f} ms "
            f"({timing_data['alignment_source']})"
        ),
        (
            f"- Supported acoustic windows {timing_data['supported_windows']} "
            f"of {len(timing_data['windows'])}"
        ),
    ]
    median = timing_data["median_absolute_residual_ms"]
    if median is not None:
        p90 = timing_data["p90_absolute_residual_ms"]
        lines.append(f"- Median absolute residual {median:.1f} ms and p90 {p90:.1f} ms")
    else:
        lines.append("- Residual timing had insufficient acoustic support.")
    previous = report["previous"]
    if previous is not None:
        lines.extend(["", "## Previous take", ""])
        lines.extend(
            [
                f"- Arrangement revision {previous['arrangement']}",
                f"- Presets {', '.join(previous['presets'])}",
                f"- Requested change {previous['next_change']}",
            ]
        )
        delta = previous["current_minus_previous"]
        if delta is not None:
            count = previous["shared_supported_windows"]
            median_delta = delta["median_absolute_residual_ms"]
            p90_delta = delta["p90_absolute_residual_ms"]
            lines.append(
                f"Change across {count} jointly supported windows: "
                f"median {median_delta:+.1f} ms, p90 {p90_delta:+.1f} ms."
            )
        else:
            lines.append("Timing comparison has zero jointly supported windows.")
    lines.extend(
        [
            "",
            "## Listening notes",
            "",
            report["listening_notes"] or "Pending listening review.",
            "",
            "## Next take",
            "",
            report["next_change"],
        ]
    )
    return "\n".join(lines) + "\n"


def review(args: argparse.Namespace) -> None:
    output: Path = args.output
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if not all(value.strip() for value in (args.arrangement, *args.preset, args.next_change)):
        raise ValueError("Arrangement, preset and next change must be nonblank")
    if not math.isfinite(args.take_start) or args.take_start < 0:
        raise ValueError("--take-start must be a finite nonnegative time")
    if args.delay_ms is not None and not math.isfinite(args.delay_ms):
        raise ValueError("--delay-ms must be finite")
    reference, rate, provenance = reference_passage(
        args.manifest, args.reference_start_sample, args.reference_end_sample
    )
    if not np.isfinite(reference).all():
        raise ValueError("Reference contains non-finite audio")
    take, take_hash = load_take(args.take, rate)
    nominal = round(args.take_start * rate)
    aligned, timing_data = timing(reference, take, rate, nominal, args.delay_ms)
    start = max(0, aligned)
    end = min(len(take), aligned + len(reference))
    if start >= end:
        raise ValueError("The take does not overlap the reference passage after alignment")
    excerpt = np.zeros((len(reference), take.shape[1]), dtype=np.float64)
    excerpt[start - aligned : end - aligned] = take[start:end]
    report = {
        "schema_version": 1,
        "reference": provenance,
        "take": {
            "path": str(args.take.resolve()),
            "sha256": take_hash,
            "nominal_start_seconds": args.take_start,
            "aligned_start_seconds": aligned / rate,
            "overlap_seconds": (end - start) / rate,
            "leading_padding_frames": start - aligned,
            "trailing_padding_frames": len(reference) - end + aligned,
        },
        "excerpts": {"reference": "reference.wav", "aligned_take": "aligned-take.wav"},
        "arrangement": args.arrangement,
        "presets": args.preset,
        "timing": timing_data,
        "listening_notes": args.notes,
        "next_change": args.next_change,
        "previous": previous_review(args.previous, provenance, timing_data)
        if args.previous
        else None,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rehearsal-", dir=output.parent) as temporary:
        staging = Path(temporary)
        sf.write(staging / "reference.wav", reference, rate, subtype="FLOAT")
        sf.write(staging / "aligned-take.wav", excerpt, rate, subtype="FLOAT")
        (staging / "review.md").write_text(report_markdown(report), encoding="utf-8")
        (staging / "review.json").write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        output.mkdir()
        published = []
        try:
            for name in ("reference.wav", "aligned-take.wav", "review.md", "review.json"):
                destination = output / name
                (staging / name).rename(destination)
                published.append(destination)
        except OSError:
            for destination in published:
                destination.unlink()
            output.rmdir()
            raise
    print(output / "review.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Recording-timeline manifest.json")
    parser.add_argument("--reference-start-sample", type=int, required=True)
    parser.add_argument("--reference-end-sample", type=int, required=True, help="Exclusive bound")
    parser.add_argument("--take", type=Path, required=True)
    parser.add_argument(
        "--take-start", type=float, default=0.0, help="Nominal take origin in seconds"
    )
    parser.add_argument("--delay-ms", type=float, help="Manual offset added to the nominal origin")
    parser.add_argument(
        "--arrangement", required=True, help="Revision identifier or file reference"
    )
    parser.add_argument(
        "--preset", required=True, action="append", help="Repeat for multiple presets"
    )
    parser.add_argument("--notes", help="Listening notes supplied by the reviewer")
    parser.add_argument(
        "--next-change", required=True, help="Change to try or check on the next take"
    )
    parser.add_argument("--previous", type=Path, help="Earlier review.json for the same passage")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    try:
        review(parser.parse_args())
    except (OSError, KeyError, TypeError, ValueError, OverflowError, sf.LibsndfileError) as error:
        print(f"rehearsal-review: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
