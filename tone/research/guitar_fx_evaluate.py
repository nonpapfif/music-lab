"""Render-labelled guitar effects benchmark; train/tune/test are disjoint by player."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pedalboard as pb
from pedalboard import Pedalboard  # type: ignore[attr-defined]
from pedalboard.io import AudioFile

from guitar_fx import (
    CLASSES,
    NUMERIC,
    SR,
    VERSION,
    Audio,
    delay_note,
    features,
    predict,
    read_audio,
    rules,
)

CASES = (
    "clean", "edge", "crunch", "high", "fuzz", "compressor", "chorus", "phaser", "flanger",
    "tremolo", "vibrato", "rotary", "delay", "delay", "delay", "room", "hall", "wah", "up", "down",
    "stack", "stack", "stack", "stack", "stack", "stack", "clean", "clean",
)
TOLERANCE = {
    "eq_tilt_db": 3, "low_cut_hz": 60, "high_cut_hz": 1200, "comp_ratio": 1.5,
    "mod_rate_hz": .5, "delay_ms": 30, "delay_feedback": .12, "delay_mix": .12,
    "reverb_decay_s": .5, "wah_rate_hz": .5, "pitch_semitones": .5,
}


def normalize(a: Audio, rms: float) -> Audio:
    return np.asarray(a * min(rms / max(float(np.sqrt(np.mean(a ** 2))), 1e-8),
                              .95 / max(float(np.abs(a).max()), 1e-8)), np.float32)


def render(dry: Audio, case: str, rng: np.random.Generator) -> tuple[Audio, dict[str, Any]]:
    choices = {
        "gain": "clean", "drive": "none", "eq": str(rng.choice(["dark", "flat", "bright"])),
        "cab": str(rng.choice(["dark", "open", "bright"])), "compression": "none",
        "modulation": "none", "delay": "none", "reverb": "none", "wah": "none", "pitch": "none",
    }
    labels: dict[str, Any] = dict(choices)
    if case in ("edge", "crunch", "high", "fuzz", "stack"):
        labels["gain"] = (str(rng.choice(["clean", "edge", "crunch", "high"]))
                          if case == "stack" else "high" if case == "fuzz" else case)
        labels["drive"] = ("fuzz" if case == "fuzz" else
                           {"clean": "none", "edge": "overdrive", "crunch": "distortion",
                            "high": "distortion"}[labels["gain"]])
    if case in ("chorus", "phaser", "flanger", "tremolo", "vibrato", "rotary"):
        labels["modulation"] = case
    if case == "stack":
        labels["modulation"] = str(rng.choice(
            ["none", "chorus", "phaser", "flanger", "tremolo", "vibrato", "rotary"]))
    if case == "compressor" or (case == "stack" and rng.random() < .6):
        labels["compression"] = "on"
    if case == "delay" or (case == "stack" and rng.random() < .6):
        labels["delay"] = "on"
    if case in ("room", "hall"):
        labels["reverb"] = case
    elif case == "stack":
        labels["reverb"] = str(rng.choice(["none", "room", "hall"]))
    if case == "wah":
        labels["wah"] = "on"
    if case in ("up", "down"):
        labels["pitch"] = case
    x = normalize(dry, float(rng.uniform(.07, .18)))
    t = np.arange(x.shape[-1]) / SR
    if labels["pitch"] != "none":
        semitones = 12 if labels["pitch"] == "up" else -12
        shifted = pb.PitchShift(semitones=semitones)(x, SR)
        x = np.asarray(.5 * shifted + .5 * x, np.float32)
        labels["pitch_semitones"] = semitones
    if labels["wah"] == "on":
        rate = float(rng.uniform(.4, 2.5))
        # Overlap-add swept resonant bandpass approximation.
        n = 1024
        hop = 256
        window = np.hanning(n)
        result = np.zeros_like(x)
        norm = np.zeros_like(x)
        f = np.fft.rfftfreq(n, 1/SR)
        for start in range(0, x.shape[1] - n, hop):
            center = 700 * 2 ** (1.2 * np.sin(2*np.pi*rate*t[start]))
            response = .15 + np.exp(-.5 * (np.log2(np.maximum(f, 20)/center)/.38)**2)
            z = np.fft.irfft(np.fft.rfft(x[:, start:start+n] * window)*response)
            result[:, start:start+n] += np.asarray(z * window, np.float32)
            norm[:, start:start+n] += np.asarray(window**2, np.float32)
        x = np.asarray(result / np.maximum(norm, .01), np.float32)
        labels["wah_rate_hz"] = rate
    if labels["compression"] == "on":
        ratio = float(rng.uniform(3, 9))
        x = pb.Compressor(threshold_db=-25, ratio=ratio, attack_ms=12, release_ms=90)(x, SR)
        x = normalize(x, .12)
        labels["comp_ratio"] = ratio
    if labels["drive"] == "overdrive":
        x = pb.Distortion(drive_db=float(rng.uniform(6, 12)))(x, SR)
    elif labels["drive"] == "distortion":
        db = (16, 25) if labels["gain"] == "crunch" else (30, 42)
        x = pb.Distortion(drive_db=float(rng.uniform(*db)))(x, SR)
    elif labels["drive"] == "fuzz":
        x = np.asarray(np.clip(x * rng.uniform(15, 35), -.8, .8), np.float32)
    tilt = float(rng.uniform(*{"dark": (-10, -5), "flat": (-2, 2),
                               "bright": (5, 10)}[labels["eq"]]))
    low = float(rng.uniform(60, 150))
    high = float(rng.uniform(*{"dark": (1800, 3500), "open": (3800, 6200),
                               "bright": (6800, 9500)}[labels["cab"]]))
    x = Pedalboard([pb.HighShelfFilter(cutoff_frequency_hz=1200, gain_db=tilt),
                       pb.HighpassFilter(cutoff_frequency_hz=low),
                       pb.LowpassFilter(cutoff_frequency_hz=high)])(x, SR)
    labels.update(eq_tilt_db=tilt, low_cut_hz=low, high_cut_hz=high)
    x = normalize(x, .12)
    mod = labels["modulation"]
    if mod != "none":
        rate = float(rng.uniform(.4, 3.5) if mod in ("chorus", "phaser", "flanger") else
                     rng.uniform(2, 7))
        labels["mod_rate_hz"] = rate
        if mod == "chorus":
            x = pb.Chorus(rate_hz=rate, depth=.65, centre_delay_ms=8, feedback=.15, mix=.55)(x, SR)
        elif mod == "phaser":
            x = pb.Phaser(rate_hz=rate, depth=.8, centre_frequency_hz=800,
                          feedback=.4, mix=.65)(x, SR)
        elif mod == "tremolo":
            x = np.asarray(x * (1 - .8 * (.5 + .5*np.sin(2*np.pi*rate*t))), np.float32)
        else:
            # Fractional modulated delay for flanger/vibrato/rotary approximations.
            y = []
            center, depth, mix = {"flanger": (3, 2.5, .55), "vibrato": (5, 2.5, 1.),
                                  "rotary": (6, 1.5, .85)}[mod]
            for phase in (0, np.pi) if mod == "rotary" else (0,):
                sine = np.sin(2*np.pi*rate*t + phase)
                indices = t*SR - SR*(center + depth*sine)/1000
                wet = np.interp(indices, t*SR, x[0], left=0)
                if mod == "rotary":
                    wet *= .65 + .35*sine
                y.append((1-mix)*x[0] + mix*wet)
            x = np.asarray(y, np.float32)
    if labels["delay"] == "on":
        ms = float(rng.uniform(100, 700))
        feedback, mix = float(rng.uniform(.15, .65)), float(rng.uniform(.15, .5))
        x = pb.Delay(delay_seconds=ms/1000, feedback=feedback, mix=mix)(x, SR)
        labels.update(delay_ms=ms, delay_feedback=feedback, delay_mix=mix)
    if labels["reverb"] != "none":
        # Synthetic diffuse impulse response with explicit exponential amplitude T60.
        decay = float(rng.uniform(.35, .9) if labels["reverb"] == "room" else rng.uniform(1.5, 3))
        labels["reverb_decay_s"] = decay
        samples = np.arange(round(SR*decay*1.3))/SR
        size = 1 << (x.shape[1]+len(samples)-1).bit_length()
        y = []
        wet_mix = float(rng.uniform(.15, .4))
        for channel in range(2):
            ir = rng.normal(size=len(samples))*10**(-3*samples/decay)
            ir[:round(SR*(.008 if labels["reverb"] == "room" else .04))] = 0
            ir /= np.sqrt(np.sum(ir**2))
            dry_channel = x[channel % len(x)]
            wet = np.fft.irfft(np.fft.rfft(dry_channel, size)*np.fft.rfft(ir, size))[:len(t)]
            y.append((1-wet_mix)*dry_channel + wet_mix*wet)
        x = np.asarray(y, np.float32)
    if rng.random() < .2 and x.shape[0] == 1:
        # Stereo widening with a delayed right channel, not labeled as modulation.
        shift = int(rng.uniform(.003, .02)*SR)
        x = np.stack([x[0], np.r_[np.zeros(shift, np.float32), x[0, :-shift]]])
    return normalize(x, float(rng.uniform(.06, .15))), labels


def collect(root: Path) -> list[dict[str, Any]]:
    manifest = json.loads((root/"data/guitarset/manifest.json").read_text())
    rows = []
    for i, item in enumerate(manifest):
        dry = read_audio(Path(item["path"]), 1, 8)
        # Tails are available to the analyzer, as they would be between isolated phrases.
        dry = np.pad(dry, ((0, 0), (0, 2*SR)))
        for j, case in enumerate(CASES):
            rng = np.random.default_rng(8221 + 100*i + j)
            audio, label = render(dry, case, rng)
            vector, measurements = features(audio)
            path = root/"renders"/f"{item['id']}-{j:02d}.wav"
            with AudioFile(str(path), "w", SR, audio.shape[0]) as f:
                f.write(audio)
            rows.append({"id": f"{item['id']}-{j:02d}", "source": item["id"], "case": case,
                         "split": item["split"], "path": str(path), "truth": label,
                         "features": vector, "measurements": measurements})
        print(item["id"], item["split"], flush=True)
    (root/"render_features.json").write_text(json.dumps(rows))
    return rows


def matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([r["features"] for r in rows])


def validate_split(rows: list[dict[str, Any]]) -> None:
    splits: dict[str, set[str]] = {"train": set(), "tune": set(), "test": set()}
    for row in rows:
        splits[row["split"]].add(row["source"])
    if any(not values for values in splits.values()):
        raise ValueError("All three data splits must be nonempty")
    if sum(map(len, splits.values())) != len(set.union(*splits.values())):
        raise ValueError("Source recordings overlap data splits")


def fit_model(rows: list[dict[str, Any]]) -> dict[str, Any]:
    validate_split(rows)
    train = [r for r in rows if r["split"] == "train"]
    tune = [r for r in rows if r["split"] == "tune"]
    x = matrix(train)
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .001)
    x = np.clip((x-mean)/scale, -8, 8)
    xt = np.clip((matrix(tune)-mean)/scale, -8, 8)
    a = np.c_[np.ones(len(x)), x]
    at = np.c_[np.ones(len(xt)), xt]
    distance = np.maximum(0., (xt**2).mean(axis=1)[:, None] + (x**2).mean(axis=1)[None, :]
                          - 2*(xt @ x.T)/x.shape[1])
    order = np.argsort(distance, axis=1)
    model: dict[str, Any] = {
        "version": VERSION, "mean": mean.tolist(), "scale": scale.tolist(),
        "features": x.tolist(), "heads": {}, "numeric": {}, "tuning": {},
    }
    rule_tune = [rules(row["measurements"]) for row in tune]
    for name in CLASSES:
        classes = sorted({r["truth"][name] for r in train})
        labels = np.asarray([classes.index(r["truth"][name]) for r in train], dtype=int)
        truth = np.asarray([classes.index(r["truth"][name]) for r in tune], dtype=int)
        counts = np.bincount(truth, minlength=len(classes))
        options: list[tuple[float, dict[str, Any]]] = []

        def score(pred: np.ndarray, truth: np.ndarray = truth,
                  counts: np.ndarray = counts, classes: list[str] = classes) -> float:
            # Macro recall, averaged only over represented tuning classes.
            valid = counts > 0
            return float(np.mean(np.bincount(truth[pred == truth], minlength=len(classes))[valid]
                                 / counts[valid]))

        rule_pred = np.asarray([classes.index(r[name]) for r in rule_tune], dtype=int)
        options.append((score(rule_pred), {"method": "rules"}))
        for k in (1, 5, 15):
            pred = np.asarray([np.argmax(np.bincount(labels[ids[:k]], minlength=len(classes)))
                               for ids in order])
            options.append((score(pred), {"method": "knn", "classes": classes, "k": k,
                                          "labels": labels.tolist()}))
        weights = (len(labels)/len(classes)/np.bincount(labels)[labels])**.5
        targets = np.eye(len(classes))[labels]
        for reg in (1., 10., 100.):
            w = np.linalg.solve((a.T*weights)@a + reg*np.eye(a.shape[1]),
                                (a.T*weights)@targets)
            options.append((score((at@w).argmax(axis=1)), {"method": "ridge",
                            "classes": classes, "weights": w.tolist(), "regularization": reg}))
        best = max(options, key=lambda option: option[0])
        model["heads"][name] = best[1]
        model["tuning"][name] = [{"method": h["method"], "k": h.get("k"),
                                  "regularization": h.get("regularization"), "macro_recall": s}
                                  for s, h in options]
        print(name, best[0], best[1]["method"], flush=True)
    for name in NUMERIC:
        idx = np.asarray([i for i, row in enumerate(train) if name in row["truth"]], dtype=int)
        it = np.asarray([i for i, row in enumerate(tune) if name in row["truth"]], dtype=int)
        v = np.asarray([train[i]["truth"][name] for i in idx])
        vt = np.asarray([tune[i]["truth"][name] for i in it])
        options = []
        rule_pred = np.clip([rule_tune[i][name] for i in it], v.min(), v.max())
        options.append((float(np.mean(np.abs(vt-rule_pred))), {"method": "rules"}))
        if name == "pitch_semitones":
            # Exact octave shift is the only supported interval. Use a class-derived value
            # if tuning supports this over free regression.
            class_only = dict(model, numeric={})
            pred = np.asarray([
                {"up": 12., "down": -12., "none": 0.}[
                    predict(tune[i]["features"], class_only, tune[i]["measurements"])[0]["pitch"]
                ] for i in it])
            options.append((float(np.mean(np.abs(vt-pred))), {"method": "octave_class"}))
        ids = np.argsort(distance[it][:, idx], axis=1)
        for k in (3, 10, 25):
            pred = v[ids[:, :k]].mean(axis=1)
            options.append((float(np.mean(np.abs(vt-pred))), {
                "method": "knn", "indices": idx.tolist(), "values": v.tolist(), "k": k}))
        for reg in (10., 100., 1000.):
            w = np.linalg.solve(a[idx].T @ a[idx] + reg*np.eye(a.shape[1]), a[idx].T @ v)
            pred = np.clip(at[it]@w, v.min(), v.max())
            options.append((float(np.mean(np.abs(vt-pred))), {"method": "ridge",
                            "weights": w.tolist(), "regularization": reg}))
        best = min(options, key=lambda option: option[0])
        model["numeric"][name] = dict(best[1], min=float(v.min()), max=float(v.max()))
        model["tuning"][name] = [{"method": h["method"], "k": h.get("k"),
                                  "regularization": h.get("regularization"), "mae": s}
                                  for s, h in options]
    return model


def evaluate(rows: list[dict[str, Any]], model: dict[str, Any], root: Path,
             tag: str = "test") -> dict[str, Any]:
    per: list[dict[str, Any]] = []
    for r in rows:
        baseline = rules(r["measurements"])
        trained, _ = predict(r["features"], model, r["measurements"])
        per.append({**{k: r.get(k) for k in ("id", "source", "case", "truth", "path")},
                    "rules": baseline, "trained": trained})
    (root/f"{tag}_items.json").write_text(json.dumps(per, indent=2))
    report: dict[str, Any] = {}
    for method in ("rules", "trained"):
        summary: dict[str, Any] = {}
        for name in CLASSES:
            applicable = [r for r in per if name in r["truth"]]
            if not applicable:
                continue
            cs = sorted({r["truth"][name] for r in applicable})
            by = {}
            for c in cs:
                subset = [r for r in applicable if r["truth"][name] == c]
                by[c] = {"n": len(subset), "recall": sum(
                    r[method][name] == c for r in subset)/len(subset)}
            summary[name] = {"accuracy": sum(r[method][name] == r["truth"][name]
                            for r in applicable)/len(applicable),
                            "macro_recall": float(np.mean([v["recall"] for v in by.values()])),
                            "per_class": by}
        for name, tol in TOLERANCE.items():
            family = NUMERIC[name][0]
            subset = [r for r in per if name in r["truth"]]
            if not subset:
                continue
            error = np.asarray([abs(r[method][name]-r["truth"][name]) for r in subset])
            correct = np.asarray(
                [r[method][family] == r["truth"][family] for r in subset], dtype=bool
            )
            summary[name] = {"n": len(subset), "mae": float(error.mean()),
                             "std_abs_error": float(error.std()), "tolerance": tol,
                             "within_tolerance": float((error <= tol).mean()),
                             "joint_family_and_tolerance": float(((error <= tol)&correct).mean())}
        summary["class_macro_mean"] = float(np.mean(
            [summary[k]["macro_recall"] for k in CLASSES if k in summary]))
        sources = sorted({r["source"] for r in per})
        spread = []
        for source in sources:
            hits = [r[method][k] == r["truth"][k] for r in per if r["source"] == source
                    for k in CLASSES if k in r["truth"]]
            spread.append(float(np.mean(hits)))
        summary["source_accuracy"] = {"mean": float(np.mean(spread)),
                                      "std": float(np.std(spread)), "min": min(spread),
                                      "max": max(spread),
                                      "per_source": dict(zip(sources, spread, strict=True))}
        report[method] = summary
    (root/f"{tag}_metrics.json").write_text(json.dumps(report, indent=2))
    return report


def score_note_values(root: Path) -> None:
    """Delay time is continuous; score derived note candidates at known source BPM."""
    items = json.loads((root/"test_items.json").read_text())
    tempos = {row["id"]: row["tempo_bpm"] for row in json.loads(
        (root/"data/guitarset/manifest.json").read_text())}
    rows = []
    for item in items:
        if item["truth"]["delay"] != "on":
            continue
        bpm = tempos[item["source"]]
        truth = delay_note(item["truth"]["delay_ms"], bpm)
        row = {"id": item["id"], "tempo_bpm": bpm, "truth": truth}
        for method in ("rules", "trained"):
            row[method] = (delay_note(item[method]["delay_ms"], bpm)
                           if item[method]["delay"] == "on" else "missed_delay")
        rows.append(row)
    report = {}
    for method in ("rules", "trained"):
        supported = [row for row in rows if row["truth"] is not None]
        report[method] = {
            "accuracy": sum(r[method] == r["truth"] for r in rows)/len(rows),
            "supported_note_accuracy": (sum(r[method] == r["truth"] for r in supported)
                                        / len(supported) if supported else None),
            "n": len(rows), "supported_notes_n": len(supported),
        }
    (root/"delay_note_metrics.json").write_text(json.dumps({"summary": report, "items": rows},
                                                           indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse", action="store_true")
    mode.add_argument("--score-files", action="store_true",
                      help="Score saved held-out WAVs with the frozen model; no fitting")
    args = parser.parse_args()
    root = args.root
    if args.score_files:
        rows = json.loads((root/"render_features.json").read_text())
        model = json.loads((root/"guitar_fx_model.json").read_text())
        test = []
        for row in rows:
            if row["split"] != "test":
                continue
            vector, measurement = features(read_audio(Path(row["path"]), 0, 10))
            test.append(dict(row, features=vector, measurements=measurement))
        result = evaluate(test, model, root, "test_files")
        print({k: v["class_macro_mean"] for k, v in result.items()})
        return
    rows = (json.loads((root/"render_features.json").read_text()) if args.reuse else collect(root))
    model = fit_model(rows)
    (root/"guitar_fx_model.json").write_text(json.dumps(model))
    test = [r for r in rows if r["split"] == "test"]
    result = evaluate(test, model, root)
    score_note_values(root)
    print({k: v["class_macro_mean"] for k, v in result.items()})


if __name__ == "__main__":
    main()
