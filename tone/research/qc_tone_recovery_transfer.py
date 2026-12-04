"""Descriptive transfer to earlier full-chain targets; never synthesize a new QC phrase."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from guitar_fx import Audio
from guitar_tone_features import RATE, distance, profile
from guitar_tone_match import read, sha
from research.guitar_tone_evaluate import paired
from research.qc_tone_recovery import (
    HELD_AMPS,
    WEIGHTS,
    learned_weights,
    load_frozen,
    rank,
    save,
    wave,
)


def spectral_cdf(audio: Audio) -> np.ndarray:
    """1/24-octave power distribution, separate metric from lookup profile."""
    n = 4096
    frames = np.lib.stride_tricks.sliding_window_view(audio, n, axis=1)[:, ::960]
    power = np.sum(np.abs(np.fft.rfft(frames*np.hanning(n), axis=-1))**2, axis=(0, 1))
    freqs = np.fft.rfftfreq(n, 1/RATE)
    edges = 40*2**(np.arange(217)/24)
    hist, _ = np.histogram(freqs, bins=edges, weights=power)
    return np.asarray(np.cumsum(hist)/hist.sum())


def transfer(out: Path, experiment: Path) -> None:
    design, ds = load_frozen(out)
    rows = design["rows"]
    raw = {r["id"]: wave(ds, r) for r in rows}
    features = {k: profile(v) for k, v in raw.items()}
    train = [r for r in rows if r["amp"] not in HELD_AMPS]
    weights = learned_weights(train, features)
    # Full-chain historical targets have cabs; do not compare isolated amp-only PCOM.
    p3 = [r for r in rows if r["di"].startswith("P3") and r["domain"] != "pcom"]
    p1 = {(r["amp"], r["cab"], r["point"]): r for r in rows if r["di"].startswith("P1")}
    hist = experiment/"tone-real-targets"
    prior = experiment/"guitar-tone-match"
    prior2 = experiment/"guitar-tone-match-2"
    frozen = json.loads((hist/"frozen.json").read_text())
    split = json.loads((prior/"qc-transfer/split.json").read_text())
    items = []
    hashes: dict[str, str] = {}

    def checked(path: Path, start: float = 0., duration: float = 4.) -> Audio:
        hashes[str(path)] = sha(path)
        return read(path, start, duration)

    def score(query: Audio, target: Audio, baseline: dict[str, Audio],
              meta: dict[str, Any]) -> dict[str, Any]:
        target_profile, target_cdf = profile(target), spectral_cdf(target)

        def errors(audio: Audio) -> dict[str, float]:
            return {"profile": distance(target_profile, profile(audio), WEIGHTS),
                    "transport_octaves": float(np.sum(abs(target_cdf-spectral_cdf(audio)))/24)}

        predictions = {}
        for name, w in (("lookup", WEIGHTS), ("weighted", weights)):
            hit = rank(profile(query), p3, features, w)[0]
            other = p1[(hit["amp"], hit["cab"], hit["point"])]
            predictions[name] = errors(raw[other["id"]]) | {
                "selected": hit["id"], "evaluation_capture": other["id"],
                "amp": hit["amp"], "cab": hit["cab"], "dials": hit["dials"]}
        return meta | predictions | {k: errors(v) for k, v in baseline.items()}

    for row in frozen["rows"]:
        if row["kind"] != "qc":
            continue
        folder = hist/"qc"/row["id"]
        ref = checked(folder/"v2/reference.wav")
        target = checked(folder/"transfer-reference.wav")
        baseline = {name: checked(folder/f"transfer-{name}.wav")
                    for name in ("default", "v1-fresh", "v2-fresh")}
        items.append(score(ref, target, baseline, {"cohort": "final-balance-transfer",
            "id": row["id"], "cluster": row["cluster"], "prior_12": row["prior_12"]}))
    for row in split:
        for mode in ("normalized", "preserved"):
            folder = prior2/"runs-final/qc"/mode/row["id"]
            ref = checked(folder/"target.wav")
            baseline = {"v1": checked(prior/"qc-transfer"/mode/row["id"]/"matched.wav"),
                        "v2": checked(folder/"strong-3-200.wav")}
            items.append(score(ref, ref, baseline, {"cohort": "pr68-"+mode,
                "id": row["id"], "cluster": row["id"][:2], "truth": row["truth"]}))
    save(out/"transfer-items.json", items)
    save(out/"transfer-provenance.json", hashes)
    summary = {}
    for cohort in sorted({r["cohort"] for r in items}):
        group = [r for r in items if r["cohort"] == cohort]
        metrics: dict[str, Any] = {}
        for key in ("profile", "transport_octaves"):
            metrics[key] = {}
            for name in ("lookup", "weighted", "default", "v1-fresh", "v2-fresh", "v1", "v2"):
                if name not in group[0]:
                    continue
                values = [r[name][key] for r in group]
                metrics[key][name] = {"mean": float(np.mean(values)),
                    "std": float(np.std(values)), "weighted_gain": paired(
                        [r[name][key]-r["weighted"][key] for r in group],
                        [r["cluster"] for r in group])}
        if "truth" in group[0]:
            metrics["amp_exact"] = {name: sum(r[name]["amp"] == r["truth"]["amp"] for r in group)
                                    for name in ("lookup", "weighted")}
            metrics["cab_exact"] = {name: sum(r[name]["cab"] ==
                                            r["truth"]["cab"].removesuffix(" (M)") for r in group)
                                    for name in ("lookup", "weighted")}
        summary[cohort] = metrics | {"n": len(group)}
    save(out/"transfer-summary.json", summary)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("experiment", type=Path)
    a = p.parse_args()
    transfer(a.out, a.experiment)


if __name__ == "__main__":
    main()
