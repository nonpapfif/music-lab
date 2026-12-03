"""Unseen real-QC Out 3 transfer test with documented final Bank 7 scenes."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from guitar_fx import Audio
from guitar_tone_features import distance, profile
from guitar_tone_match import (
    Renderer,
    Settings,
    estimate,
    from_estimates,
    normalize,
    output_channels,
    prepare_di,
    qc_candidates,
    read,
    search,
    sha,
    write,
)
from research.guitar_tone_evaluate import EVAL_WEIGHTS, paired, save
from research.guitar_tone_metrics import logmel


def freeze(root: Path, source: Path, di_dir: Path, labels: Path) -> None:
    out = root/"qc-transfer"
    out.mkdir(exist_ok=False)
    data = out/"data"
    data.mkdir()
    docs = source.parent/"bank7-final-master-6songs-out3-mono-2026-11-28.md"
    shutil.copy2(docs, data/docs.name)
    shutil.copy2(source/"scene-levels.csv", data/"scene-levels.csv")
    with (source/"scene-levels.csv").open(encoding="utf-8-sig") as f:
        scenes = {f"{r['slot']}-{r['scene']}": r for r in csv.DictReader(f)}
    p1 = next(di_dir.glob("P1 - *.wav"))
    probes = [next(di_dir.glob(f"P{n} - *.wav")) for n in (2, 5)]
    for p in probes:
        shutil.copy2(p, data/p.name)
    rows = []
    for i, (scene, truth) in enumerate(json.loads(labels.read_text()).items()):
        wav = source/"captures"/f"{scene}.wav"
        shutil.copy2(wav, data/wav.name)
        probe = probes[i % 2]
        rows.append({"id": scene, "source": str(wav), "source_sha256": sha(wav),
                     "reference": str(data/wav.name), "di_source": str(probe),
                     "di": str(data/probe.name), "di_sha256": sha(probe),
                     "original_di": str(p1), "original_di_sha256": sha(p1),
                     "start_s": 14., "duration_s": 4., "scene_csv": scenes[scene],
                     "truth": truth})
    save(out/"split.json", rows)
    save(out/"provenance.json", {"preset_document": str(docs), "preset_sha256": sha(docs),
                                "levels": str(source/"scene-levels.csv"),
                                "levels_sha256": sha(source/"scene-levels.csv"),
                                "labels_sha256": sha(labels),
                                "split_sha256": sha(out/"split.json"),
                                "test_only": True,
                                "capture_chain": "DI P1 -> QC In 1/Out 3 mono; master 50"})


def presence(s: Settings) -> dict[str, bool]:
    return dict(comp=bool(s.comp), drive=bool(s.drive), mod=bool(s.chorus_mix),
                delay=bool(s.delay_mix), reverb=bool(s.reverb_mix))


def parameter_errors(s: Settings, truth: dict[str, Any]) -> dict[str, Any]:
    predicted = presence(s)
    results: dict[str, Any] = {"switch_errors": {k: int(v != truth[k])
                                                for k, v in predicted.items()}}
    # Different amp/cab models and mixed effects have no physically equivalent dials.
    stock = qc_candidates(s)["blocks"]
    amp = next(r["name"] for r in stock if "settings" in r)
    results["stock_amp_name_match"] = amp == truth["amp"]
    cab = next(r["name"] for r in stock if "Mic proxy" in r.get("starting_targets", {}))
    results["stock_cab_name_match"] = cab == truth["cab"].removesuffix(" (M)")
    if "mic_types" in truth:
        results["single_mic_exact"] = truth["mic_types"] == [s.mic]
        if results["stock_cab_name_match"] and len(truth["mic_types"]) == 1:
            results["cab_position_nominal_error"] = abs(s.position*10-truth["cab_pos"])
            results["cab_distance_nominal_error"] = abs(s.distance*10-truth["cab_dist"])
    if amp == truth["amp"]:
        results["same_name_bass_treble_nominal_error"] = (
            abs(s.bass/10-truth["bass"])+abs(s.treble/10-truth["treble"]))/2
        if "amp_gain" in truth:
            results["same_name_gain_nominal_error"] = abs(s.gain/10-truth["amp_gain"])
    if truth["delay"] and predicted["delay"]:
        results["delay_time_abs_ms"] = abs(s.delay_ms-truth["delay_ms"])
        results["delay_feedback_abs_pp"] = abs(s.delay_feedback-truth["feedback"])
        results["delay_mix_abs_pp"] = abs(s.delay_mix-truth["delay_mix"])
    if truth["reverb"] and predicted["reverb"] and "reverb_decay" in truth:
        results["reverb_decay_abs_s"] = abs(s.reverb_decay-truth["reverb_decay"])
        results["reverb_mix_abs_pp"] = abs(s.reverb_mix-truth["reverb_mix"])
    return results


def run(root: Path, model_path: Path, mode: str, item: str | None) -> None:
    qc = root/"qc-transfer"
    provenance = json.loads((qc/"provenance.json").read_text())
    if sha(qc/"split.json") != provenance["split_sha256"]:
        raise ValueError("Frozen QC transfer split changed")
    rows = json.loads((qc/"split.json").read_text())
    if item:
        rows = [r for r in rows if r["id"] == item]
        if not rows:
            raise ValueError(f"Unknown item: {item}")
    selected = json.loads((root/"selected.json").read_text())
    weights = tuple(selected["weights"])
    model = json.loads(model_path.read_text())
    renderer = Renderer()
    for row in rows:
        dest = qc/mode/row["id"]
        dest.mkdir(parents=True, exist_ok=True)
        if (dest/"result.json").exists():
            continue
        path, start, duration = Path(row["reference"]), row["start_s"], row["duration_s"]
        if sha(path) != row["source_sha256"] or sha(Path(row["di"])) != row["di_sha256"]:
            raise ValueError(f"Frozen QC transfer audio changed: {row['id']}")
        ref = read(path, start, duration)
        di = prepare_di(read(Path(row["di"]), start, duration),
                        level=None if mode == "preserved" else .12)
        initial = from_estimates(estimate(path, start, duration, model))

        def render(audio: Audio, settings: Settings, ref: Audio = ref) -> Audio:
            return normalize(output_channels(renderer.render(audio, settings), ref), .1)

        before = render(di, initial)
        default = normalize(output_channels(renderer.factory_audio(di), ref), .1)
        best, _, trace = search(ref, di, initial, render, weights, selected["budget"])
        after = render(di, best)
        best = renderer.actual_settings(best)
        target, mel = profile(ref), logmel(ref)
        scores = {}
        for label, audio, settings in (("default", default, None),
                                       ("baseline", before, initial),
                                       ("matched", after, best)):
            scores[label] = {"distance": distance(target, profile(audio), EVAL_WEIGHTS),
                             "logmel_db": float(np.mean(np.abs(mel-logmel(audio)))),
                             "parameter_errors": parameter_errors(settings, row["truth"])
                             if settings else None}
            write(dest/f"{label}.wav", audio)
        write(dest/"reference.wav", normalize(ref, .1))
        write(dest/"di.wav", di)
        save(dest/"result.json", {"row": row, "mode": mode, "scores": scores,
                                  "initial": asdict(initial), "matched": asdict(best),
                                  "readbacks": renderer.readback, "trace": trace,
                                  "qc_candidate": qc_candidates(best, renderer.readback)})
        print(mode, row["id"], scores, flush=True)


def summarize(root: Path, mode: str) -> None:
    qc = root/"qc-transfer"
    rows = [json.loads(p.read_text()) for p in sorted((qc/mode).glob("*/result.json"))]
    expected = len(json.loads((qc/"split.json").read_text()))
    if len(rows) != expected:
        raise ValueError(f"Incomplete QC transfer {mode}: {len(rows)}/{expected}")
    cluster = [r["row"]["id"][:2] for r in rows]
    out: dict[str, Any] = {"n": len(rows)}
    for metric in ("distance", "logmel_db"):
        before = [r["scores"]["baseline"][metric] for r in rows]
        after = [r["scores"]["matched"][metric] for r in rows]
        default = [r["scores"]["default"][metric] for r in rows]
        out[metric] = dict(baseline=float(np.mean(before)), matched=float(np.mean(after)),
                           default=float(np.mean(default)),
                           gain=paired([b-a for a, b in zip(after, before, strict=True)], cluster),
                           vs_default=paired([b-a for a, b in zip(after, default, strict=True)],
                                             cluster))
    for name in ("baseline", "matched"):
        err = [r["scores"][name]["parameter_errors"] for r in rows]
        out[name+"_switch_errors"] = {k: float(np.mean([e["switch_errors"][k] for e in err]))
                                      for k in err[0]["switch_errors"]}
        out[name+"_stock_amp_exact"] = sum(int(e["stock_amp_name_match"]) for e in err)
        out[name+"_stock_cab_exact"] = sum(int(e["stock_cab_name_match"]) for e in err)
        mics = [e["single_mic_exact"] for e in err if "single_mic_exact" in e]
        out[name+"_mic_exact"] = {"n": len(mics), "correct": sum(mics)}
        out[name+"_conditional_numeric"] = {}
        for k in ("delay_time_abs_ms", "delay_feedback_abs_pp", "delay_mix_abs_pp",
                  "reverb_decay_abs_s", "reverb_mix_abs_pp",
                  "same_name_bass_treble_nominal_error", "same_name_gain_nominal_error",
                  "cab_position_nominal_error", "cab_distance_nominal_error"):
            values = [e[k] for e in err if k in e]
            out[name+"_conditional_numeric"][k] = {
                "n": len(values), "mae": float(np.mean(values)) if values else None}
    out["paired_switch_error_gain"] = {
        k: paired([r["scores"]["baseline"]["parameter_errors"]["switch_errors"][k] -
                   r["scores"]["matched"]["parameter_errors"]["switch_errors"][k]
                   for r in rows], cluster)
        for k in out["baseline_switch_errors"]}
    out["paired_numeric_common"] = {}
    for k in out["baseline_conditional_numeric"]:
        common = [r for r in rows if all(k in r["scores"][name]["parameter_errors"]
                                        for name in ("baseline", "matched"))]
        before = [r["scores"]["baseline"]["parameter_errors"][k] for r in common]
        after = [r["scores"]["matched"]["parameter_errors"][k] for r in common]
        out["paired_numeric_common"][k] = {"n": len(common)}
        if common:
            out["paired_numeric_common"][k].update(
                baseline=float(np.mean(before)), matched=float(np.mean(after)),
                gain=paired([b-a for a, b in zip(after, before, strict=True)],
                            [r["row"]["id"][:2] for r in common]))
    save(qc/f"{mode}-summary.json", out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("freeze", "run", "summary"))
    p.add_argument("--capture-root", type=Path)
    p.add_argument("--di-dir", type=Path)
    p.add_argument("--labels", type=Path, help="External capture-specific scene truth JSON")
    p.add_argument("--model", type=Path)
    p.add_argument("--mode", default="normalized", choices=("normalized", "preserved"))
    p.add_argument("--item")
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.root, a.capture_root, a.di_dir, a.labels)
    elif a.action == "run":
        run(a.root, a.model, a.mode, a.item)
    else:
        summarize(a.root, a.mode)


if __name__ == "__main__":
    main()
