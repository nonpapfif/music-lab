"""Retrospective PCOM amp-only AU parity; never calls a hardware entry point."""

from __future__ import annotations

import argparse
import json
import plistlib
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard import load_plugin  # type: ignore[attr-defined]
from pedalboard.io import AudioFile

from quad_cortex.reamp_dataset import DIGITAL_ROUTE, AudioAsset, ReampDataset, inside, sha256
from research.qc_reamp_au import COMPONENTS, render
from research.qc_reamp_metrics import (
    RATE,
    Audio,
    _spectral_bands,
    aligned,
    compare,
    db,
    harmonics,
    rms,
)
from research.qc_reamp_run_nolly import NOLLY, au_request
from research.qc_reamp_run_pcom import FAMILIES, TIM_CATALOG_NAMES, base_request, mapping

TRAIN = ("low", "mid", "dark")
TEST = ("high", "bright")
POINTS = TRAIN + TEST
INPUTS = ("P1-8s-logic24", "P3-8s-logic24", "harmonic-probe-logic24")
NAMES = {name.lower().replace(" ", "-"): name for name in NOLLY} | {
    "cory-clean": "Cory Wong The Clean Machine",
    "cory-snob": "Cory Wong The Amp Snob",
    "cory-funk": "Cory Wong D.I. Funk Console",
} | TIM_CATALOG_NAMES
EDITOR_NAMES = NAMES | {
    "tim-roses": "Tim Henson Acoustic",
    "tim-cherubs-i": "Tim Henson Crunch Ch1",
    "tim-cherubs-ii": "Tim Henson Crunch Ch2",
    "tim-pink": "Tim Henson Lead",
}
BYPASS = {"Nolly": 298, "Cory Wong": 299, "Tim Henson": 228}
CENTERS = np.geomspace(80, 12000, 25)
CENTERS = np.sqrt(CENTERS[:-1] * CENTERS[1:])


def write_json(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def estimate_lag(qc: Audio, au: Audio, expected: int, radius: int = 96) -> int:
    """Positive lag means QC is later; never permit a polarity flip."""
    size = 1 << (len(qc) + len(au) - 2).bit_length()
    corr = np.fft.irfft(np.fft.rfft(qc, size) * np.conj(np.fft.rfft(au, size)), size)
    lags = np.arange(expected - radius, expected + radius + 1)
    return int(lags[np.argmax(corr[lags % size])])


def null_depth(qc: Audio, au: Audio) -> float:
    return -db(rms(qc / rms(qc) - au / rms(au)))


def band_delta(qc: Audio, au: Audio) -> Audio:
    """Signed 24-band normalized spectral deficit, with shared relative floor."""
    a, q = _spectral_bands(au / rms(au)), _spectral_bands(qc / rms(qc))
    floor = .001 * max(float(a.max()), float(q.max()))
    return np.asarray(20 * np.log10(np.maximum(q, floor) / np.maximum(a, floor)))


def fit_eq(pairs: list[tuple[Audio, Audio]]) -> list[float]:
    """Fixed post-EQ including raw gain; pairs must only contain training audio."""
    rows = [band_delta(q, a) + db(rms(q) / rms(a)) for q, a in pairs]
    return [float(value) for value in np.median(np.stack(rows), axis=0)]


def apply_eq(audio: Audio, gains: list[float]) -> Audio:
    """Offline zero-phase frequency response, with zero padding at both boundaries."""
    if len(gains) != len(CENTERS) or not np.isfinite(gains).all():
        raise ValueError("Expected 24 finite EQ gains")
    pad = RATE
    padded = np.pad(audio, pad)
    frequencies = np.fft.rfftfreq(len(padded), 1 / RATE)
    response = np.interp(np.log(np.maximum(frequencies, 1)), np.log(CENTERS), gains)
    filtered = np.fft.irfft(
        np.fft.rfft(padded) * 10 ** (response / 20), n=len(padded),
    )
    return np.asarray(filtered[pad:-pad])


def pair_metrics(qc: Audio, au: Audio, expected: int, probe: bool) -> dict[str, Any]:
    lag = estimate_lag(qc, au, expected)
    a, q = aligned(au, qc, lag)
    result: dict[str, Any] = compare(qc, au, lag)
    result.update(lag_frames=lag, expected_lag_frames=expected,
                  lag_at_search_edge=abs(lag - expected) == 96,
                  null_depth_db=null_depth(q, a),
                  correlation=float(np.dot(q, a) / (np.linalg.norm(q) * np.linalg.norm(a))))
    if probe:
        windows = []
        for i, level in enumerate((-50, -40, -30, -20)):
            start = round((.35 + 1.25 * i) * RATE)
            end = start + 38400
            qr, ar = q[start:end], a[start:end]
            hq, ha = harmonics(qr), harmonics(ar)
            strong = [k for k in hq if k.endswith("_dbc") and max(hq[k], ha[k]) >= -60.]
            windows.append(dict(
                input_peak_dbfs=level, qc=hq, candidate=ha,
                delta={k: hq[k] - ha[k] for k in hq},
                strong_harmonic_count=len(strong),
                strong_harmonic_mae_db=(
                    float(np.mean([abs(hq[k] - ha[k]) for k in strong])) if strong else None
                ),
                null_depth_db=null_depth(qr, ar),
            ))
        result["harmonics"] = windows
    return result


def plugin_for(family: str) -> str:
    return "Nolly" if family.startswith("nolly-") else str(FAMILIES[family][0])


def load_source(root: Path, dataset: ReampDataset) -> tuple[AudioAsset, dict[str, int]]:
    source = json.loads((root / "resume-20261205/logic-sweep-stimulus.json").read_text())
    asset = AudioAsset(Path(source["path"]), source["sha256"], source["frames"])
    audio = asset.read()[0]
    offsets: dict[str, int] = {}
    for key in INPUTS:
        declared = source["input_assets"][key]
        original = dataset.inputs[key]
        start = int(declared["logic_start_frame"])
        if (declared["sha256"] != original.sha256
            or not np.array_equal(audio[start:start + original.frames], original.read()[0])):
            raise ValueError(f"Composite does not match registered input: {key}")
        offsets[key] = start
    return asset, offsets


def qc_rows(dataset: ReampDataset, family: str, point: str) -> dict[str, str]:
    ids = [f"{family}-{point}-{key}" for key in INPUTS]
    rows = [dataset.renders[key] for key in ids]
    blocks = rows[0].blocks
    expected_plugin = "Archetype: Tim Henson X" if family.startswith("tim-") else None
    if (len(blocks) != 1 or blocks[0].name != NAMES[family]
        or any(row.kind != "verified_reamp" or row.blocks != blocks
               or row.capture.get("catalog_plugin") != expected_plugin
               or row.input_id != key for row, key in zip(rows, INPUTS, strict=True))):
        raise ValueError(f"Unexpected QC identity: {family}-{point}")
    expected_channel = {"Crunch Amp Ch1": "Channel I", "Crunch Amp Ch2": "Channel II"}.get(
        blocks[0].name
    )
    if expected_channel is not None and FAMILIES[family][3] != expected_channel:
        raise ValueError(f"Unexpected AU channel identity: {family}-{point}")
    for row in rows:
        path = inside(dataset.root, row.capture["readback_receipt"])
        if sha256(path) != row.capture["readback_receipt_sha256"]:
            raise ValueError(f"Readback receipt hash mismatch: {row.id}")
        receipt = json.loads(path.read_text())
        for snapshot in ("before", "after"):
            observed = receipt.get(snapshot)
            if (not isinstance(observed, list) or len(observed) != 1
                or not isinstance(observed[0], dict)
                or observed[0].get("name") != EDITOR_NAMES[family]
                or row.capture.get(snapshot) != observed):
                raise ValueError(f"Unexpected QC editor identity: {row.id}/{snapshot}")
    return dict(blocks[0].parameters)


def run(root: Path, out: Path) -> None:
    manifest = root / "digital-v1/manifest.json"
    dataset = ReampDataset(manifest)
    if dataset.measurement_route != DIGITAL_ROUTE or not dataset.timing_calibration:
        raise ValueError("Expected verified digital QC dataset with timing status")
    source, offsets = load_source(root, dataset)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "plan.json", dict(
        manifest=str(manifest), manifest_sha256=sha256(manifest),
        timing_calibration=dataset.timing_calibration, source=str(source.path),
        source_sha256=source.sha256, offsets=offsets, train=TRAIN, test=TEST,
        eq_centers_hz=CENTERS.tolist(), expected_lags=BYPASS, lag_search_radius=96,
    ))
    results: list[dict[str, Any]] = []
    corrections: dict[str, Any] = {}
    repeats: list[dict[str, Any]] = []
    for family in NAMES:
        run_family(dataset, source, offsets, out, family, results, corrections, repeats)
    write_json(out / "metrics.json", results)
    write_json(out / "qc_repeat.json", repeats)
    write_json(out / "corrections.json", corrections)


def run_family(
    dataset: ReampDataset, source: AudioAsset, offsets: dict[str, int], out: Path,
    family: str, results: list[dict[str, Any]], corrections: dict[str, Any],
    repeats: list[dict[str, Any]],
) -> None:
    params_by_point = {point: qc_rows(dataset, family, point) for point in POINTS}
    name = plugin_for(family)
    component = COMPONENTS / f"Archetype {name} X.component"
    info = plistlib.loads((component / "Contents/Info.plist").read_bytes())
    binary = component / "Contents/MacOS" / info["CFBundleExecutable"]
    plugin = load_plugin(str(component))
    base = base_request(plugin)
    folder = out / family
    folder.mkdir()
    write_json(folder / "plugin.json", dict(
        component=str(component), executable_sha256=sha256(binary),
        version=info["CFBundleShortVersionString"],
    ))
    qc: dict[str, dict[str, Audio]] = {}
    raw: dict[str, dict[str, Audio]] = {}

    def crop(wave: Audio, key: str) -> Audio:
        start = offsets[key]
        return wave[start:start + dataset.inputs[key].frames]

    def load_point(point: str, blend: int | None = None) -> dict[str, Audio]:
        params = params_by_point[point]
        if family.startswith("nolly-"):
            settings = au_request(NAMES[family], params, base)
        else:
            settings = mapping(plugin, family, params)
        if family == "tim-roses":
            settings["roses_amp_blend"] = 50 if blend is None else blend
        destination = folder / (point + (f"-blend-{blend}" if blend is not None else ""))
        receipt = render(dict(plugin=name, input_id="composite", input_sha256=source.sha256,
                              settings=settings), source, destination.with_suffix(".wav"))
        if receipt["mono_peak"] >= .999:
            raise ValueError(f"Clipped AU render: {destination}")
        write_json(destination.with_suffix(".json"), receipt | {"qc_parameters": params})
        with AudioFile(str(destination.with_suffix(".wav"))) as stream:
            wave = stream.read(stream.frames).flatten().astype(np.float64)
        if point not in qc:
            qc[point] = {key: dataset.read(f"{family}-{point}-{key}").flatten().astype(
                np.float64) for key in INPUTS}
        return {key: crop(wave, key) for key in INPUTS} | {"composite": wave}

    for point in TRAIN:
        raw[point] = load_point(point)
    training = raw.copy()
    blend_scores: dict[int, float] = {}
    blend_choice = None
    if family == "tim-roses":
        variants = {50: training}
        for blend in (0, 100):
            variants[blend] = {point: load_point(point, blend) for point in TRAIN}
        for blend, variant in variants.items():
            blend_scores[blend] = float(np.mean([
                compare(qc[p][key], variant[p][key], estimate_lag(
                    qc[p][key], variant[p][key], BYPASS[name]
                ))["spectral_band_mae_db"] for p in TRAIN for key in INPUTS[:2]
            ]))
        blend_choice = min(blend_scores, key=lambda b: blend_scores[b])
        training = variants[blend_choice]
    pairs = []
    for point in TRAIN:
        for key in INPUTS[:2]:
            q, a = qc[point][key], training[point][key]
            a, q = aligned(a, q, estimate_lag(q, a, BYPASS[name]))
            pairs.append((q, a))
    gains = fit_eq(pairs)
    correction = dict(amp=NAMES[family], plugin=name, train_points=TRAIN, test_points=TEST,
                      eq_centers_hz=CENTERS.tolist(), eq_gain_db=gains,
                      blend=blend_choice, training_blend_scores=blend_scores)
    corrections[family] = correction
    # Commit the fit to disk before loading any held-out QC waveforms.
    write_json(folder / "correction.json", correction)
    selected = training.copy()
    for point in TEST:
        raw[point] = load_point(point)
        selected[point] = (load_point(point, blend_choice)
                           if blend_choice is not None and blend_choice != 50 else raw[point])
    for point in POINTS:
        corrected = apply_eq(selected[point]["composite"], gains)
        for key in INPUTS:
            q = qc[point][key]
            probe = key == INPUTS[-1]
            neighbours = [p for p in POINTS if p != "mid"] if point == "mid" else ["mid"]
            edges = {p: pair_metrics(q, qc[p][key], 0, probe) for p in neighbours}
            row = dict(
                family=family, point=point, split="train" if point in TRAIN else "test",
                input=key, qc_sha256=dataset.renders[f"{family}-{point}-{key}"].audio.sha256,
                nominal=pair_metrics(q, raw[point][key], BYPASS[name], probe),
                corrected=pair_metrics(q, crop(corrected, key), BYPASS[name], probe),
                qc_neighbours=edges,
            )
            if blend_choice is not None:
                row["blend_only"] = pair_metrics(q, selected[point][key], BYPASS[name], probe)
            results.append(row)
    if family == "nolly-crunch":
        if qc_rows(dataset, family, "mid-repeat") != qc_rows(dataset, family, "mid"):
            raise ValueError("Repeat parameters changed")
        for key in INPUTS:
            repeat = dataset.read(f"{family}-mid-repeat-{key}").flatten().astype(np.float64)
            repeats.append(dict(family=family, input=key,
                                metrics=pair_metrics(qc["mid"][key], repeat, 0,
                                                     key == INPUTS[-1])))
    write_json(folder / "metrics.json", [row for row in results if row["family"] == family])
    print(f"Completed {family}", flush=True)


def screen(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    """Apply the frozen screening thresholds to exactly the held-out cells."""
    held = [row for row in rows if row["split"] == "test"]
    expected = {(point, key) for point in TEST for key in INPUTS}
    if len(held) != len(expected) or {(r["point"], r["input"]) for r in held} != expected:
        raise ValueError("Expected all six held-out cells of one amp")
    failures: list[str] = []
    waveform_failures: list[str] = []
    for row in held:
        label = f"{row['point']}/{row['input']}"
        score = row[mode]
        if score["null_depth_db"] < 20 or score["lag_at_search_edge"]:
            waveform_failures.append(f"{label}: null depth or boundary lag")
        if row["input"] == INPUTS[-1]:
            if [w["input_peak_dbfs"] for w in score["harmonics"]] != [-50, -40, -30, -20]:
                raise ValueError("Expected all four probe levels")
            for window in score["harmonics"]:
                level = window["input_peak_dbfs"]
                mae = window["strong_harmonic_mae_db"]
                if mae is not None and mae > 2:
                    failures.append(f"{label}/{level}: harmonics")
                if (max(window["qc"]["thd_db"], window["candidate"]["thd_db"]) >= -60
                    and abs(window["delta"]["thd_db"]) > 3):
                    failures.append(f"{label}/{level}: THD")
                if window["null_depth_db"] < 20:
                    waveform_failures.append(f"{label}/{level}: probe null")
        else:
            neighbour = min(n["spectral_band_mae_db"] for n in row["qc_neighbours"].values())
            spectral = score["spectral_band_mae_db"]
            if spectral > .5 or spectral >= neighbour:
                failures.append(f"{label}: spectral")
            if score["dynamics_envelope_mae_db"] > 1:
                failures.append(f"{label}: envelope")
    return dict(coarse_pass=not failures, waveform_pass=not failures and not waveform_failures,
                coarse_failures=failures, waveform_failures=waveform_failures)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qc_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.qc_root, args.output)


if __name__ == "__main__":
    main()
