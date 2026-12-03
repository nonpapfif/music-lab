"""Measure and tune note decoding on paired live-condition audio."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import itertools
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, signal

from acoustic.features import RATE, Audio
from acoustic.media import decode
from acoustic.note_model import BasicPitch, NoteSpan
from acoustic.note_release import merge_weak_reentries, refine_synth_releases
from research.chord_accuracy import digest, write
from research.live_transcription_data import CONDITIONS, prepare
from research.transcription_gt.basic import SAMPLE_STEP, Settings, decode_frames
from research.transcription_gt.metrics import score

Record = dict[str, Any]
DEFAULTS = {
    "guitar": Settings(0.47, 0.70, 7),
    "keys": Settings(),
    "synth": Settings(0.20, 0.70, 10),
}
METHODS = ("raw", "floor", "harmonic", "late", "floor-late")
TRAIN_CONDITIONS = ("clean", "crowd", "live", "room")


def noise_features(power: Audio, local: Audio, stationary: Audio) -> dict[str, float]:
    energy = power.sum(axis=0)
    active = energy > max(float(np.max(energy)) * 0.003, 1e-12)
    band = slice(40, 186)
    band_energy = np.sum(power[band], axis=0)
    # Spectral leakage from a quiet, out-of-band tonal signal is not broadband noise.
    relative = np.where(
        band_energy >= 0.005 * energy,
        np.sum(np.minimum(power[band], local[band]), axis=0) / np.maximum(band_energy, 1e-12),
        0.0,
    )
    ratio = float(np.median(relative[active])) if active.any() else 0.0
    floor_ratio = float(np.sum(stationary) / max(float(np.mean(energy)), 1e-12))
    return {"broadband": ratio, "floor": floor_ratio}


def preprocessing(x: Audio) -> tuple[dict[str, Audio], dict[str, float]]:
    """Compare stationary noise, local broadband noise, and late-tail suppression."""
    spec, power, local, stationary = spectral_components(x)
    return {
        method: filtered_waveform(x, spec, power, local, stationary, method) for method in METHODS
    }, noise_features(power, local, stationary)


def spectral_components(x: Audio) -> tuple[Any, Audio, Audio, Audio]:
    _, _, spec = signal.stft(x, fs=RATE, nperseg=1024, noverlap=768)
    power = np.abs(spec) ** 2
    local = ndimage.median_filter(power, size=(9, 1))
    stationary = ndimage.median_filter(np.quantile(power, 0.20, axis=1), size=9)[:, None]
    return spec, power, local, stationary


def filtered_waveform(
    x: Audio, spec: Any, power: Audio, local: Audio, stationary: Audio, method: str
) -> Audio:
    if method == "raw":
        return x
    if method == "floor":
        noise, strength = stationary, 1.8
    elif method == "harmonic":
        noise, strength = local, 1.4
    elif method in ("late", "floor-late"):
        delayed = np.pad(power, ((0, 0), (5, 0)))[:, : power.shape[1]]
        late = signal.lfilter([0.12], [1, -0.88], delayed, axis=1)
        if method == "late":
            noise, strength = late, 0.35
        else:
            noise, strength = 1.8 * stationary + 0.35 * late, 1.0
    else:
        raise ValueError(f"Unknown preprocessing method: {method}")
    gain = np.sqrt(np.clip(1 - strength * noise / np.maximum(power, 1e-12), 0.04, 1))
    _, cleaned = signal.istft(spec * gain, fs=RATE, nperseg=1024, noverlap=768)
    return np.asarray(cleaned[: len(x)])


def corrected_selection(root: Path) -> Record:
    """Refresh detector features from audio only; retain all previously computed decoder scores."""
    manifest = json.loads((root / "tune-manifest.json").read_text())
    rows = json.loads((root / "tuning-rows.json").read_text())
    if {r["id"] for r in manifest} != {r["id"] for r in rows}:
        raise ValueError("Incomplete tuning rows")
    by_id = {r["id"]: r for r in manifest}
    for row in rows:
        item = by_id[row["id"]]
        path = Path(item["audio"])
        if digest(path) != item["audio_sha256"]:
            raise ValueError(f"Changed source: {path}")
        _, _, spec = signal.stft(decode(path), fs=RATE, nperseg=1024, noverlap=768)
        power = np.abs(spec) ** 2
        local = ndimage.median_filter(power, size=(9, 1))
        stationary = ndimage.median_filter(np.quantile(power, 0.20, axis=1), size=9)[:, None]
        row["features"] = noise_features(power, local, stationary)
    write(root / "tuning-rows-corrected.json", rows)
    return select(rows)


def activations(model: BasicPitch, x: Audio, family: str) -> tuple[Audio, Audio, list[NoteSpan]]:
    """Tap the actual production ONNX calls and preserve the original decoder output."""
    from acoustic.note_model import MARGIN

    class Capture:
        def __init__(self, session: Any):
            self.session = session
            self.notes: list[Audio] = []
            self.onsets: list[Audio] = []

        def run(self, outputs: Any, inputs: Any) -> Any:
            note, onset = self.session.run(outputs, inputs)
            self.notes.append(note[0, MARGIN:-MARGIN])
            self.onsets.append(onset[0, MARGIN:-MARGIN])
            return note, onset

    capture = Capture(model.session)
    session = model.session
    model.session = capture
    try:
        baseline = model.predict(x, family=family)
    finally:
        model.session = session
    count = int(np.ceil(len(x) / SAMPLE_STEP))
    return np.concatenate(capture.notes)[:count], np.concatenate(capture.onsets)[:count], baseline


def predictions(
    x: Audio, activity: Audio, attacks: Audio, settings: Settings, family: str, full: bool
) -> list[NoteSpan]:
    notes = decode_frames(activity, attacks, len(x), settings)
    if family != "synth" or not notes:
        return notes
    if full:
        return refine_synth_releases(x, notes, activity, attacks, SAMPLE_STEP / RATE)
    return merge_weak_reentries(notes, attacks, SAMPLE_STEP / RATE)


def onset(reference: list[Record], notes: list[NoteSpan], duration: float) -> float:
    # Avoid onset ambiguity for MIDI notes crossing the left edge of a cropped excerpt.
    ref = [n for n in reference if 0.10 <= n["start"] < duration]
    est = [n for n in notes if 0.10 <= n.start < duration]
    if not ref or not est:
        return 0.0
    mir = importlib.import_module("mir_eval.transcription")
    matches = mir.match_notes(
        np.asarray([[n["start"], n["end"]] for n in ref]),
        np.asarray([440 * 2 ** ((n["pitch"] - 69) / 12) for n in ref]),
        np.asarray([[n.start, n.end] for n in est]),
        np.asarray([440 * 2 ** ((n.pitch - 69) / 12) for n in est]),
        onset_tolerance=0.05,
        pitch_tolerance=50,
        offset_ratio=None,
    )
    return 2 * len(matches) / (len(ref) + len(est))


def prediction_hash(notes: list[NoteSpan]) -> str:
    serialized = json.dumps([asdict(n) for n in notes], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def selected_predictions(
    model: BasicPitch, x: Audio, family: str, chosen: Record
) -> tuple[list[NoteSpan], list[NoteSpan], dict[str, float], bool]:
    spec, power, local, stationary = spectral_components(x)
    features = noise_features(power, local, stationary)
    triggered = features[chosen["feature"]] > chosen["cutoff"] and chosen["gain"] > 0
    if not triggered:
        baseline = model.predict(x, family=family)
        return baseline, baseline, features, False
    method = chosen["method"]
    waveform = filtered_waveform(x, spec, power, local, stationary, method)
    activity, attacks, decoded = activations(model, waveform, family)
    baseline = decoded if method == "raw" else model.predict(x, family=family)
    candidate = predictions(
        waveform, activity, attacks, Settings(**chosen["settings"]), family, True
    )
    return baseline, candidate, features, True


def settings_grid(family: str) -> list[Settings]:
    return list(
        dict.fromkeys(
            [
                DEFAULTS[family],
                *(
                    Settings(frame, attack, minimum)
                    for frame, attack, minimum in itertools.product(
                        (0.20, 0.35, 0.47, 0.60), (0.35, 0.70), (4, 7, 10)
                    )
                ),
            ]
        )
    )


def tune_row(model: BasicPitch, row: Record, root: Path) -> Record:
    target = root / "tuning" / row["id"] / "result.json"
    if target.exists():
        return json.loads(target.read_text())
    path = Path(row["audio"])
    if digest(path) != row["audio_sha256"]:
        raise ValueError(f"Changed audio: {path}")
    x = decode(path)
    waveforms, features = preprocessing(x)
    family = row["target"]
    values: dict[str, dict[str, float]] = {}
    reference = row["reference"]
    duration = row["duration"]
    for method, waveform in waveforms.items():
        activity, attacks, baseline = activations(model, waveform, family)
        values[method] = {}
        base_prediction = predictions(waveform, activity, attacks, DEFAULTS[family], family, True)
        if base_prediction != baseline:
            raise ValueError(f"Decoder mismatch: {row['id']}/{method}")
        for settings in settings_grid(family):
            pred = predictions(waveform, activity, attacks, settings, family, False)
            values[method][settings.name] = onset(reference, pred, duration)
    record = {
        **{k: row[k] for k in ("id", "song", "group", "dataset", "target", "condition")},
        "features": features,
        "scores": values,
    }
    write(target, record)
    return record


def select(rows: list[Record]) -> Record:
    result = {}
    for target, default_settings in DEFAULTS.items():
        cohort = [r for r in rows if r["target"] == target]
        if not cohort:
            continue
        clean = [r for r in cohort if r["condition"] == "clean"]
        dirty = [r for r in cohort if r["condition"] != "clean"]
        default = default_settings.name
        candidates = []
        # Require exact clean routing preservation on tuning; compare gated candidates only.
        for feature in ("broadband", "floor"):
            threshold = max(r["features"][feature] for r in clean)
            for multiplier in (1.01, 1.15, 1.35):
                cutoff = threshold * multiplier
                for method, settings in itertools.product(METHODS, settings_grid(target)):
                    gains = [
                        (r["scores"][method][settings.name] - r["scores"]["raw"][default])
                        if r["features"][feature] > cutoff
                        else 0.0
                        for r in dirty
                    ]
                    candidates.append(
                        {
                            "method": method,
                            "settings": asdict(settings),
                            "feature": feature,
                            "cutoff": cutoff,
                            "gain": float(np.mean(gains)),
                            "triggered": sum(r["features"][feature] > cutoff for r in dirty),
                        }
                    )
        candidates.sort(key=lambda r: (r["gain"], -r["triggered"]), reverse=True)
        result[target] = {"selected": candidates[0], "candidates": candidates}
    return result


def test_row(model: BasicPitch, row: Record, root: Path, selection: Record) -> Record:
    target = root / "test" / row["id"] / "result.json"
    if target.exists():
        return json.loads(target.read_text())
    path = Path(row["audio"])
    if digest(path) != row["audio_sha256"]:
        raise ValueError(f"Changed audio: {path}")
    x = decode(path)
    family = row["target"]
    reference = [n for n in row["reference"] if n["start"] >= 0.10]
    chosen = selection[family]["selected"]
    baseline, predicted, features, triggered = selected_predictions(model, x, family, chosen)

    def evaluate(notes: list[NoteSpan]) -> Record:
        estimates = [asdict(n) for n in notes if n.start >= 0.10]
        return score(reference, estimates)

    base_score = evaluate(baseline)
    result = {
        **{k: row[k] for k in ("id", "song", "group", "dataset", "target", "condition")},
        "features": features,
        "triggered": triggered,
        "baseline": base_score,
        "candidate": evaluate(predicted) if triggered else base_score,
        "baseline_notes_sha256": prediction_hash(baseline),
        "candidate_notes_sha256": prediction_hash(predicted),
    }
    write(target, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "stage",
        choices=("prepare", "tune", "refresh-selection", "test", "verify-product"),
    )
    parser.add_argument("--dataset", choices=("guitarset", "slakh"))
    parser.add_argument("--adopted", nargs="*", choices=tuple(DEFAULTS), default=[])
    args = parser.parse_args()
    root = args.root
    if args.stage == "prepare":
        for stage, conditions in (("tune", TRAIN_CONDITIONS), ("test", CONDITIONS)):
            write(root / f"{stage}-manifest.json", prepare(root, stage, conditions))
        return
    if args.stage == "refresh-selection":
        prior = root / "selection.json"
        if not (root / "selection-before-band-guard.json").exists():
            write(root / "selection-before-band-guard.json", json.loads(prior.read_text()))
        write(prior, corrected_selection(root))
        return
    stage = "test" if args.stage == "verify-product" else args.stage
    manifest = json.loads((root / f"{stage}-manifest.json").read_text())
    if args.dataset is not None:
        if stage != "test":
            raise ValueError("Dataset sharding is only supported for frozen test inference")
        manifest = [r for r in manifest if r["dataset"] == args.dataset]
    model = BasicPitch()
    if args.stage == "verify-product":
        if not args.adopted:
            raise ValueError("Name the families adopted by the product commit")
        rows = []
        for item in manifest:
            if item["target"] not in args.adopted:
                continue
            previous = json.loads((root / "test" / item["id"] / "result.json").read_text())
            path = Path(item["audio"])
            if digest(path) != item["audio_sha256"]:
                raise ValueError(f"Changed source: {path}")
            actual = prediction_hash(model.predict(decode(path), family=item["target"]))
            expected = previous["candidate_notes_sha256"]
            if actual != expected:
                raise ValueError(f"Product predictions differ from frozen candidate: {item['id']}")
            rows.append({"id": item["id"], "prediction_sha256": actual})
            print(item["id"], flush=True)
        suffix = f"-{args.dataset}" if args.dataset else ""
        write(root / f"product-verification{suffix}.json", rows)
        return
    if stage == "tune":
        with (root / "tuning.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (root / "selection.json").exists():
                return
            rows = []
            for row in manifest:
                rows.append(tune_row(model, row, root))
                print(row["id"], flush=True)
            write(root / "tuning-rows.json", rows)
            write(root / "selection.json", select(rows))
    else:
        selection = json.loads((root / "selection.json").read_text())
        rows = []
        for row in manifest:
            rows.append(test_row(model, row, root, selection))
            print(row["id"], flush=True)
        suffix = f"-{args.dataset}" if args.dataset else ""
        write(root / f"test-rows{suffix}.json", rows)


if __name__ == "__main__":
    main()
