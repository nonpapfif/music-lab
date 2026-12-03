"""Independent persisted-audio metrics for the different-DI tone benchmark."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pedalboard as pb

from guitar_fx import Audio
from guitar_tone_features import RATE, distance, profile
from guitar_tone_match import Renderer, Settings, estimate, from_estimates, normalize, read, write
from research.guitar_tone_evaluate import EVAL_WEIGHTS, paired, save


def logmel(audio: Audio) -> np.ndarray:
    """Multiresolution log-mel distribution, independent of the search loss.

    Frame quantiles compare tone without requiring the same note alignment.
    """
    x = audio.mean(axis=0)
    x = x/max(float(np.sqrt(np.mean(x*x))), 1e-8)
    results = []
    for n in (2048, 8192):
        frames = np.lib.stride_tricks.sliding_window_view(x, n)[::960]
        power = np.abs(np.fft.rfft(frames*np.hanning(n), axis=1))**2/(n*n)
        level = np.mean(frames**2, axis=1)
        active = level > level.max()*1e-3
        f = np.fft.rfftfreq(n, 1/RATE)
        mel = 2595*np.log10(1+f/700)
        edges = np.linspace(2595*np.log10(1+70/700), 2595*np.log10(1+12000/700), 34)
        filters = np.maximum(0., np.minimum(
            (mel[None, :]-edges[:-2, None])/(edges[1:-1, None]-edges[:-2, None]),
            (edges[2:, None]-mel[None, :])/(edges[2:, None]-edges[1:-1, None])))
        values = np.maximum(10*np.log10(np.maximum(power @ filters.T, 1e-12)), -65)
        results.append(np.quantile(values[active], [.2, .5, .8], axis=0).ravel())
    return np.asarray(np.concatenate(results), np.float64)


def score(root: Path, split: str) -> None:
    selected = json.loads((root/"selected.json").read_text())
    name = f"{selected['name']}-{selected['budget']}"
    items: list[dict[str, Any]] = []
    for p in sorted((root/split).glob("*/results.json")):
        r = json.loads(p.read_text())
        row = r["row"]
        folder = p.parent
        clean = read(Path(row["clean_mix_reference"]) if row["domain"] == "separated"
                     else folder/"reference.wav", 0., 4.)
        oracle = read(folder/"oracle-probe.wav", 0., 4.)
        replayed = read(folder/f"{name}.wav", 0., 4.)
        observed = read(folder/"target.wav", 0., 4.)
        reload_loss = distance(profile(observed), profile(replayed), tuple(selected["weights"]))
        original_loss = r["options"][name]["search_loss"]
        item: dict[str, Any] = {"id": row["id"], "domain": row["domain"],
                               "piece": row["piece"], "search_loss": original_loss,
                               "reload_search_loss": reload_loss,
                               "reload_drift": abs(reload_loss-original_loss)}
        for metric, target in (("clean_logmel_db", clean), ("oracle_logmel_db", oracle)):
            target_feature = logmel(target)
            item[metric] = {}
            for key, path in (("default", "factory-default.wav"),
                              ("baseline", "initial.wav"), ("matched", f"{name}.wav")):
                item[metric][key] = float(np.mean(np.abs(
                    logmel(read(folder/path, 0., 4.))-target_feature)))
        items.append(item)
    domains = sorted({r["domain"] for r in items})
    output: dict[str, Any] = {}
    for domain in ["all", *domains]:
        rows = [r for r in items if domain == "all" or r["domain"] == domain]
        output[domain] = {"reload_drift_mean": float(np.mean([r["reload_drift"] for r in rows])),
                          "reload_drift_max": float(max(r["reload_drift"] for r in rows))}
        clusters = [r["piece"] for r in rows]
        for metric in ("clean_logmel_db", "oracle_logmel_db"):
            scores = {k: float(np.mean([r[metric][k] for r in rows]))
                      for k in ("default", "baseline", "matched")}
            output[domain][metric] = scores | {
                "vs_baseline": paired([r[metric]["baseline"]-r[metric]["matched"]
                                       for r in rows], clusters),
                "vs_default": paired([r[metric]["default"]-r[metric]["matched"]
                                      for r in rows], clusters),
            }
    save(root/f"{split}-independent-items.json", items)
    save(root/f"{split}-independent-summary.json", output)


def parameter_summary(root: Path, split: str) -> None:
    """Report raw nominal dial errors and conditional support, not just group penalties."""
    selected = json.loads((root/"selected.json").read_text())
    key = f"{selected['name']}-{selected['budget']}"
    results = [json.loads(p.read_text()) for p in sorted((root/split).glob("*/results.json"))]
    groups = sorted({r["row"]["domain"] for r in results})
    out: dict[str, Any] = {}
    fields = {
        "gain": None, "bass": None, "treble": None,
        "position": None, "distance": None,
        "comp": "comp", "drive": "drive", "chorus_mix": "chorus_mix",
        "chorus_rate": "chorus_mix", "delay_mix": "delay_mix",
        "delay_ms": "delay_mix", "delay_feedback": "delay_mix",
        "reverb_mix": "reverb_mix", "reverb_decay": "reverb_mix",
    }
    for domain in ["all", *groups]:
        subset = [r for r in results if domain == "all" or r["row"]["domain"] == domain]
        out[domain] = {}
        for method in ("baseline", "matched"):
            pairs = [(r["initial"] if method == "baseline" else r["options"][key]["settings"],
                      r["truth"]) for r in subset]
            values: dict[str, Any] = {
                "n": len(pairs),
                "amp_exact": float(np.mean([s["amp"] == t["amp"] for s, t in pairs])),
                "mic_exact": float(np.mean([s["mic"] == t["mic"] for s, t in pairs])),
            }
            values["presence_accuracy"] = {field: float(np.mean([
                bool(s[field]) == bool(t[field]) for s, t in pairs]))
                for field in ("comp", "drive", "chorus_mix", "delay_mix", "reverb_mix")}
            values["dial_mae"] = {}
            for field, active in fields.items():
                errors = [abs(float(s[field])-float(t[field])) for s, t in pairs
                          if active is None or (s[active] and t[active])]
                values["dial_mae"][field] = {
                    "n": len(errors), "mae": float(np.mean(errors)) if errors else None}
            values["same_amp_dial_mae"] = {}
            for field in ("gain", "bass", "treble"):
                same_amp = [abs(s[field]-t[field]) for s, t in pairs if s["amp"] == t["amp"]]
                values["same_amp_dial_mae"][field] = {
                    "n": len(same_amp), "mae": float(np.mean(same_amp)) if same_amp else None}
            out[domain][method] = values
        common: dict[str, Any] = {}
        for field, active in fields.items():
            valid = [r for r in subset if active is None or
                     (r["truth"][active] and r["initial"][active] and
                      r["options"][key]["settings"][active])]
            before = [abs(float(r["initial"][field])-float(r["truth"][field])) for r in valid]
            after = [abs(float(r["options"][key]["settings"][field]) -
                         float(r["truth"][field])) for r in valid]
            common[field] = {"n": len(valid)}
            if valid:
                common[field].update(baseline=float(np.mean(before)),
                                     matched=float(np.mean(after)),
                                     paired_gain=paired([b-a for a, b in
                                                         zip(after, before, strict=True)],
                                                        [r["row"]["piece"] for r in valid]))
        out[domain]["common_support_dial_mae"] = common
    save(root/f"{split}-parameter-summary.json", out)


def recipe_baseline(root: Path, split: str, model_path: Path) -> None:
    """Secondary baseline: align the v2 projection with the existing QC recipe dial choices."""
    model = json.loads(model_path.read_text())
    selected = json.loads((root/"selected.json").read_text())
    selected_key = f"{selected['name']}-{selected['budget']}"
    host = Renderer()
    items = []
    for path in sorted((root/split).glob("*/results.json")):
        result = json.loads(path.read_text())
        row, folder = result["row"], path.parent
        ref_path, start = ((Path(row["separated"]), row["separated_start"])
                           if row["domain"] == "separated" else (folder/"reference.wav", 0.))
        e = estimate(ref_path, start, 4., model)
        initial = from_estimates(e)
        # Current guitar_chains: clean 2.5, edge 3.2, crunch 4.9, high 6.0;
        # bass 4.6, treble dark 3.9 / flat 5.2 / bright 6.6. Extra drive 3,
        # chorus mix 35%, reverb mix 12%, low/high cut copied from analyzer.
        q = replace(initial, gain={"clean": 25., "edge": 32., "crunch": 49.,
                                   "high": 60.}[e["gain"]], bass=46.,
                    treble={"dark": 39., "flat": 52., "bright": 66.}[e["eq"]],
                    drive=30. if initial.drive else 0.,
                    chorus_mix=35. if initial.chorus_mix else 0.,
                    reverb_mix=12. if initial.reverb_mix else 0.)
        probe = read(folder/"probe.wav", 0., 4.)
        rendered = host.render(probe, q)
        low = float(np.clip(e["low_cut_hz"], 20., 1000.))
        high = float(np.clip(e["high_cut_hz"], 1000., 12000.))
        rendered = normalize(pb.Pedalboard([pb.HighpassFilter(cutoff_frequency_hz=low),  # type: ignore[attr-defined]
                                             pb.LowpassFilter(cutoff_frequency_hz=high)])(
            rendered, RATE), .1)
        write(folder/"recipe-v2.wav", rendered)
        clean = read(Path(row["clean_mix_reference"]) if row["domain"] == "separated"
                     else folder/"reference.wav", 0., 4.)
        matched = read(folder/f"{selected_key}.wav", 0., 4.)
        items.append({"id": row["id"], "piece": row["piece"], "domain": row["domain"],
                      "clean_recipe": distance(profile(clean), profile(rendered), EVAL_WEIGHTS),
                      "clean_matched": distance(profile(clean), profile(matched), EVAL_WEIGHTS),
                      "mel_recipe": float(np.mean(np.abs(logmel(clean)-logmel(rendered)))),
                      "mel_matched": float(np.mean(np.abs(logmel(clean)-logmel(matched)))),
                      "settings": dict(result["initial"], gain=q.gain, bass=q.bass,
                                       treble=q.treble, drive=q.drive,
                                       chorus_mix=q.chorus_mix, reverb_mix=q.reverb_mix),
                      "low_cut_hz": low, "high_cut_hz": high})
    domains = sorted({r["domain"] for r in items})
    summary = {}
    for domain in ["all", *domains]:
        rows = [r for r in items if domain == "all" or r["domain"] == domain]
        groups = [r["piece"] for r in rows]
        summary[domain] = {
            metric: {"recipe": float(np.mean([r[metric+"_recipe"] for r in rows])),
                     "matched": float(np.mean([r[metric+"_matched"] for r in rows])),
                     "gain": paired([r[metric+"_recipe"]-r[metric+"_matched"]
                                     for r in rows], groups)} for metric in ("clean", "mel")
        }
    save(root/f"{split}-recipe-items.json", items)
    save(root/f"{split}-recipe-summary.json", summary)


def variation(root: Path, split: str) -> None:
    rows = [json.loads(p.read_text()) for p in sorted((root/split).glob("*/results.json"))]
    output = []
    for row in rows:
        r = row["row"]
        folder = root/split/r["id"]
        renderer = Renderer()
        audio = read(folder/"probe.wav", 0., 4.)
        old = read(folder/"oracle-probe.wav", 0., 4.)
        new = renderer.render(audio, Settings(**row["truth"]))
        output.append({"id": r["id"], "domain": r["domain"],
                       "same_instance": row["repeat_floor"],
                       "fresh_instance": distance(profile(old), profile(new), EVAL_WEIGHTS)})
        print(output[-1], flush=True)
    save(root/f"{split}-variation.json", output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=("tune", "test"))
    parser.add_argument("--variation", action="store_true")
    parser.add_argument("--recipe-baseline", type=Path, help="Frozen v2 model JSON")
    a = parser.parse_args()
    if a.variation:
        variation(a.root, a.split)
    elif a.recipe_baseline:
        recipe_baseline(a.root, a.split, a.recipe_baseline)
    else:
        score(a.root, a.split)
        parameter_summary(a.root, a.split)


if __name__ == "__main__":
    main()
