"""Read-only real-target tone evaluation with frozen inputs and independent scores."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from guitar_tone_features import RATE, distance, profile
from guitar_tone_match import (
    WEIGHTS,
    Renderer,
    Settings,
    normalize,
    output_channels,
    prepare_di,
    read,
    sha,
    write,
)
from guitar_tone_match2 import Rig, RigRenderer
from guitar_tone_rigs import CabLibrary
from minifreak_lab.match_features import read_wav
from minifreak_lab.match_midi import read_midi

DURATION = 4.
FIT_START = 2.
TRANSFER_START = 14.
EARLIER_FIT = 8.


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def save(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def checked(path: str, digest: str) -> Path:
    file = Path(path)
    if sha(file) != digest:
        raise ValueError(f"Frozen input changed: {file}")
    return file


def spectral_transport(audio: np.ndarray) -> np.ndarray:
    """Long-term normalized power CDF on 1/24-octave bins (not search features)."""
    edges = 40 * 2 ** (np.arange(217) / 24)
    frames = np.lib.stride_tricks.sliding_window_view(audio, 4096, axis=-1)[:, ::960]
    power = np.square(np.abs(np.fft.rfft(frames * np.hanning(4096), axis=-1)))
    power = power.sum(axis=(0, 1))
    freq = np.fft.rfftfreq(4096, 1 / RATE)
    band = np.histogram(freq, bins=edges, weights=power)[0]
    if band.sum() <= 0:
        raise ValueError("Silent power spectrum")
    return np.asarray(np.cumsum(band / band.sum()))


def frame_db(audio: np.ndarray) -> np.ndarray:
    """20-ms broadband energy trajectory, centered by overall RMS."""
    n = RATE // 50
    frames = audio[:, : audio.shape[-1] // n * n].reshape(audio.shape[0], -1, n)
    power = np.mean(frames**2, axis=(0, 2))
    return np.asarray(np.maximum(10 * np.log10(np.maximum(power / power.mean(), 1e-8)), -50))


def dominant_peak(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dominant FFT peak, not a fundamental-frequency or note transcription."""
    n = 4096
    frames = np.lib.stride_tricks.sliding_window_view(audio, n, axis=-1)[:, ::960]
    power = np.square(np.abs(np.fft.rfft(frames * np.hanning(n), axis=-1))).sum(axis=0)
    freq = np.fft.rfftfreq(n, 1 / RATE)
    use = (freq >= 80) & (freq <= 5000)
    index = np.argmax(power[:, use], axis=1)
    level = power.sum(axis=1)
    return freq[use][index], level


def score(reference: np.ndarray, candidate: np.ndarray, *, aligned: bool) -> dict[str, float]:
    length = min(reference.shape[-1], candidate.shape[-1])
    a, b = reference[..., :length], candidate[..., :length]
    if length < RATE or min(np.mean(a**2), np.mean(b**2)) <= 1e-12:
        raise ValueError("Need one second of non-silent audio in both inputs")
    out = {"transport_octaves": float(np.sum(
        abs(spectral_transport(a) - spectral_transport(b))) / 24)}
    if aligned:
        x, y = frame_db(a), frame_db(b)
        out["trajectory_mae_db"] = float(np.mean(abs(x - y)))
        fa, la = dominant_peak(a)
        fb, lb = dominant_peak(b)
        active = la > la.max() * .001
        correct = (abs(1200 * np.log2(fa / fb)) <= 100) & (lb > lb.max() * .001)
        out["peak_agreement"] = float(np.mean(correct[active]))
    return out


def run_cli(module: str, args: list[str], log: Path) -> None:
    cmd = [sys.executable, "-B", "-m", module, *args]
    with log.open("x") as fd:
        print(json.dumps(cmd), file=fd, flush=True)
        subprocess.run(cmd, stdout=fd, stderr=subprocess.STDOUT, check=True)


def check_row(row: dict[str, Any]) -> None:
    for path, digest in row["inputs"].items():
        checked(path, digest)


def guitar_cli(row: dict[str, Any], root: Path, config: dict[str, Any]) -> None:
    check_row(row)
    dest = root / row["kind"] / row["id"]
    dest.mkdir(parents=True, exist_ok=True)
    common = [
        "--di", config["probe"], "--start", str(row["start"]), "--di-start", str(FIT_START),
        "--duration", str(DURATION), "--model", config["model"],
    ]
    if row["kind"] == "qc":
        common += ["--reference-di-sha256", sha(Path(config["p1"]))]
    for label, module, extra in (
        ("v1", "guitar_tone_match", ["--budget", "36"]),
        ("v2", "guitar_tone_match2", [
            "--cab-irs", config["cabs"], "--ridge", "strong", "--starts", "3", "--budget", "200",
        ]),
    ):
        if not (dest / label / "match.json").exists():
            run_cli(module, [row["source"], str(dest / label), *common, *extra],
                    dest / f"{label}.log")
    ref = read(Path(row["source"]), row["start"], DURATION)
    result = {label: score(ref, read(dest / label / "matched.wav", 0, DURATION), aligned=False)
              for label in ("v1", "v2")}
    result["default"] = score(ref, read(dest / "v1/default.wav", 0, DURATION), aligned=False)
    if row["kind"] == "song":
        result["qc_prior"] = score(
            ref, read(Path(row["prior_capture"]), FIT_START, DURATION), aligned=False)
    save(dest / "scores.json", result)


def render_settings(settings: dict[str, Any], version: str, di: np.ndarray,
                    ref: np.ndarray, library: CabLibrary) -> np.ndarray:
    if version == "v1":
        a = Renderer().render(di, Settings(**settings))
        return normalize(output_channels(a, ref), .1)
    return RigRenderer(library, ref).fixed(di, Rig(**settings))[1]


def fit_loss(settings: dict[str, Any], version: str, source: Path, probe: Path,
             library: CabLibrary) -> float:
    losses = []
    for start in (EARLIER_FIT, FIT_START):
        ref = read(source, start, DURATION)
        di = prepare_di(read(probe, start, DURATION))
        candidate = render_settings(settings, version, di, ref, library)
        losses.append(distance(profile(ref), profile(candidate), WEIGHTS))
    return float(np.mean(losses))


def earlier_transfer(row: dict[str, Any], root: Path, config: dict[str, Any]) -> None:
    """Score fixed prior receipts early; identical reference/clock to the final transfer."""
    check_row(row)
    dest = root / "qc" / row["id"]
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "earlier-transfer.json").exists() or (dest / "transfer.json").exists():
        return
    library = CabLibrary.load(Path(config["cabs"]))
    source = Path(row["source"])
    probe = Path(config["probe"])
    ref = read(source, TRANSFER_START + row["latency"], DURATION)
    di = prepare_di(read(Path(config["p1"]), TRANSFER_START - 1, DURATION + 1))
    default = normalize(output_channels(Renderer().factory_audio(di), ref), .1)[:, RATE:]
    result: dict[str, Any] = {"default": score(ref, default, aligned=True)}
    for version in ("v1", "v2"):
        settings = load(Path(row[f"prior_{version}"]))["matched"]
        audio = render_settings(settings, version, di, ref, library)[:, RATE:]
        result[version] = {"score": score(ref, audio, aligned=True),
                           "fit_loss": fit_loss(settings, version, source, probe, library)}
        write(dest / f"transfer-{version}-earlier.wav", audio)
    write(dest / "transfer-reference.wav", normalize(ref, .1))
    write(dest / "transfer-default.wav", default)
    save(dest / "earlier-transfer.json", result)


def transfer(row: dict[str, Any], root: Path, config: dict[str, Any]) -> None:
    """Reopen fixed 8-12s match and fresh 2-6s match; never search on transfer window."""
    check_row(row)
    dest = root / "qc" / row["id"]
    if (dest / "transfer.json").exists():
        return
    earlier_transfer(row, root, config)
    prior = load(dest / "earlier-transfer.json")
    library = CabLibrary.load(Path(config["cabs"]))
    p1 = Path(config["p1"])
    probe = Path(config["probe"])
    source = Path(row["source"])
    # Capture clock offset is from the previous DI-to-QC alignment, not the candidate.
    lag = row["latency"]
    ref = read(source, TRANSFER_START + lag, DURATION)
    # Include one second of real lead-in for all candidates (FX continuity).
    di = prepare_di(read(p1, TRANSFER_START - 1, DURATION + 1))
    result: dict[str, Any] = {"default": prior["default"]}
    for version in ("v1", "v2"):
        fresh = load(dest / version / "match.json")["matched"]
        # Predeclared two-window selection: mean of original search objective,
        # using only 2-6 and 8-12. Transfer metrics are never used for selection.
        fit = {"earlier": prior[version]["fit_loss"],
               "fresh": fit_loss(fresh, version, source, probe, library)}
        selected = min(fit, key=lambda name: (fit[name], name))
        audio = render_settings(fresh, version, di, ref, library)[:, RATE:]
        values = {"earlier": prior[version]["score"], "fresh": score(ref, audio, aligned=True)}
        write(dest / f"transfer-{version}-fresh.wav", audio)
        result[version] = {
            "earlier": values["earlier"], "fresh": values["fresh"],
            "selected": values[selected], "selection": selected, "fit_losses": fit,
        }
    save(dest / "transfer.json", result)


def synth_cli(row: dict[str, Any], root: Path, config: dict[str, Any]) -> None:
    check_row(row)
    dest = root / "synth" / row["id"]
    dest.mkdir(parents=True, exist_ok=True)
    source = Path(row["source"])
    midi = Path(row["midi"])
    audio, _ = read_wav(source, RATE)
    length = audio.shape[-1]
    # Old rehearsal bounces end exactly at the final MIDI event. Append a fixed
    # 0.5 s of silence only when necessary; exclude artificial tail from evaluation.
    end = read_midi(midi).duration_seconds
    frames = max(length, round((end + .5) * RATE))
    target = dest / "input.wav"
    if not target.exists():
        write(target, np.pad(audio, ((0, 0), (0, frames - length))))
    for name in ("full", "adaptive"):
        if not (dest / name / "manifest.json").exists():
            run_cli("minifreak_lab.matcher", [
                str(target), str(midi), str(dest / name), "--cache", str(root / "synth-cache"),
                "--factory-list", config["factory_list"], "--search-mode", name,
                "--blind-seed", "20261204",
            ], dest / f"{name}.log")
    result: dict[str, Any] = {}
    for name, mode, label in (("retrieval", "full", "A"), ("legacy", "full", "B"),
                              ("adaptive", "adaptive", "B")):
        report = load(dest / mode / "manifest.json")
        if report["status"] != "complete":
            raise ValueError(f"Invalid output: {dest / mode}: {report['status']}")
        candidate, _ = read_wav(dest / mode / f"{label}.wav", RATE)
        result[name] = score(audio, candidate[..., :length], aligned=True)
        result[name]["reload_score"] = report[label]["reference_score_median"]
        result[name]["source_preset"] = report["selected_source"]["source"]
    save(dest / "scores.json", result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("guitar", "transfer", "earlier-transfer", "synth"))
    parser.add_argument("--kind", choices=("qc", "song"))
    parser.add_argument("--item")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--manifest", default="frozen.json")
    a = parser.parse_args()
    config = load(a.root / a.manifest)
    check_row(config)
    rows = [r for r in config["rows"]
            if r["kind"] in (("synth",) if a.action == "synth" else ("qc", "song"))
            and (a.kind is None or a.kind == r["kind"]) and (a.item is None or a.item == r["id"])]
    if a.action in ("transfer", "earlier-transfer"):
        rows = [r for r in rows if r["kind"] == "qc"]
    failures = []
    for row in rows[a.shard::a.shards]:
        try:
            {"guitar": guitar_cli, "transfer": transfer, "earlier-transfer": earlier_transfer,
             "synth": synth_cli}[a.action](
                row, a.root, config)
            print("complete", a.action, row["id"], flush=True)
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
            print("failed", a.action, row["id"], repr(exc), flush=True)
            failures.append(row["id"])
    if failures:
        raise SystemExit(f"Failed items: {failures}")


if __name__ == "__main__":
    main()
