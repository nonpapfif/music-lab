"""Frozen different-DI guitar tone matching benchmark and paired receipts."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from guitar_tone_features import GROUPS, distance, profile
from guitar_tone_match import (
    AMPS,
    MICS,
    Renderer,
    Settings,
    estimate,
    from_estimates,
    normalize,
    prepare_di,
    read,
    search,
    sha,
    write,
)

# Tuning options frozen before any held-out evaluation.
WEIGHT_OPTIONS = {
    "balanced": (1., 1., 1., 1., 1.),
    "timbre": (4., 1.4, 1.2, .5, 1.),
}
EVAL_WEIGHTS = (2., 1., 1., 1., 1.)
BUDGETS = (36, 48)


def save(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2))


def sample_settings(rng: np.random.Generator, index: int) -> Settings:
    amp = AMPS[index % len(AMPS)]
    return Settings(
        amp=amp, gain=float(rng.integers(20, 81)), bass=float(rng.integers(25, 76)),
        treble=float(rng.integers(25, 76)), cab=amp,
        mic=str(rng.choice(MICS)), position=float(rng.uniform(.1, .85)),
        distance=float(rng.uniform(.05, .6)),
        comp=float(rng.integers(30, 86)) if index % 3 != 0 else 0.,
        drive=float(rng.integers(25, 81)) if index % 3 == 2 else 0.,
        chorus_mix=float(rng.integers(30, 61)) if index % 4 == 1 else 0.,
        chorus_rate=float(rng.uniform(.6, 3.2)),
        delay_mix=float(rng.integers(20, 56)) if index % 4 in (2, 3) else 0.,
        delay_ms=float(rng.uniform(120, 620)), delay_feedback=float(rng.integers(20, 56)),
        reverb_mix=float(rng.integers(20, 51)) if index % 4 in (1, 3) else 0.,
        reverb_decay=float(rng.uniform(1., 3.5)),
    )


def historical_settings(r: dict[str, Any]) -> Settings:
    """Representable subset only; historical input gain/dual cab/etc remain out of model."""
    v, all_v = r["readback"], r["all_parameters"]
    amp = v["amp_type"]
    # The original host's unlinked selector was acoustically ineffective in the
    # reproduced AU probe. Use the active linked family as a projection, not a second
    # independently identified cabinet label.
    cab = amp
    return Settings(
        amp=amp, gain=v[f"{amp.lower()}_amp_gain"], bass=v[f"{amp.lower()}_amp_bass"],
        treble=v[f"{amp.lower()}_amp_treble"], cab=cab,
        mic=all_v[f"{cab.lower()}_amp_cab_mic_l_type"],
        position=v["cab_l_position"], distance=v["cab_l_distance"],
        comp=v["compressor_compression"] if v["compressor_active"] else 0.,
        drive=v["overdrive_1_drive"] if v["overdrive_1_active"] else 0.,
        delay_mix=v["delay_2_mix"] if v["delay_2_active"] else 0.,
        delay_ms=v["delay_2_time"], delay_feedback=v["delay_2_feedback"],
        reverb_mix=v["reverb_mix"] if v["reverb_active"] else 0.,
        reverb_decay=float(v["reverb_decay"].rstrip("s")),
    )


def freeze(root: Path, prior: Path, techs: Path) -> None:
    gs = json.loads((prior/"data/guitarset/manifest.json").read_text())
    by_id = {r["id"]: r for r in gs}
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(20261203)
    for split, players, pieces in (
            ("tune", ("03", "02"), ("BN1-129-Eb", "Funk1-114-Ab")),
            ("test", ("04", "05"), ("Jazz1-130-D", "Rock1-130-A", "SS1-100-C#"))):
        pairs = [(players[0], players[1])]
        if split == "test":
            pairs.append((players[1], players[0]))
        for p, q in pairs:
            for piece in pieces:
                a = by_id[f"{p}_{piece}_comp"]
                b = by_id[f"{q}_{piece}_comp"]
                for config in range(2 if split == "tune" else 1):
                    index = len(rows) if split == "tune" else len(rows)-4
                    rows.append({"id": f"gs-{a['id']}-{config}", "split": split,
                                 "domain": "controlled", "piece": piece, "player": p,
                                 "probe_player": q, "source": a["path"], "probe": b["path"],
                                 "source_start": 1., "probe_start": 1.,
                                 "truth": asdict(sample_settings(rng, index))})
    # Reuse actual mix-and-separate receipts; choose every Nolly comp in frozen piece/player splits.
    separated = json.loads((prior/"round2/separated_features.json").read_text())
    for r in separated:
        if not r["case"].startswith("Nolly") or not r["source"].endswith("_comp"):
            continue
        p, rest = r["source"].split("_", 1)
        piece = rest.removesuffix("_comp")
        if p == "03" and piece in ("BN1-129-Eb", "Funk1-114-Ab"):
            split, q = "tune", "02"
        elif p in ("04", "05") and piece in ("Jazz1-130-D", "Rock1-130-A", "SS1-100-C#"):
            split, q = "test", "05" if p == "04" else "04"
        else:
            continue
        receipt = prior/"round2/au"/f"{r['case']}.json"
        rc = json.loads(receipt.read_text())
        clean = next(x["path"] for x in rc["rows"] if x["source"] == r["source"])
        rows.append({"id": r["id"], "domain": "separated", "split": split,
                     "piece": piece, "player": p, "probe_player": q,
                     "source": by_id[r["source"]]["path"],
                     "probe": by_id[f"{q}_{rest}"]["path"],
                     "source_start": 1., "probe_start": 1.,
                     "truth": asdict(historical_settings(rc)),
                     "separated": r["path"], "separated_start": r["start_s"],
                     "clean": clean, "clean_mix_reference": r["reference"],
                     "sep_si_sdr_db": r["si_sdr_db"], "receipt": str(receipt)})
    # Official TECHS P3 music has no duplicate takes. Reuse the independent structured
    # solo guitar P1/P2 corpus mirror for matched exercises with a different player.
    tech_rows = {r["id"]: r for r in json.loads(techs.read_text())}
    for i, piece in enumerate(("chords_Set1_maj", "chords_Set2_m7", "chords_Set3_dim",
                               "chords_Drop3_Maj7", "scales_A", "scales_E")):
        a = tech_rows[f"techs-P1_{piece}"]
        b = tech_rows[f"techs-P2_{piece}"]
        if i % 2:
            a, b = b, a
        onset_a = min(float(x["start"]) for x in a["reference"])
        onset_b = min(float(x["start"]) for x in b["reference"])
        rows.append({"id": a["id"], "domain": "techs", "split": "test",
                     "piece": piece, "player": a["player"], "probe_player": b["player"],
                     "source": a["source"], "probe": b["source"],
                     "source_start": max(0., onset_a-.02), "probe_start": max(0., onset_b-.02),
                     "source_url": a["source_url"], "source_labels": a["label"],
                     "probe_labels": b["label"], "truth": asdict(sample_settings(rng, i+1))})
    for r in rows:
        assert r["source"] != r["probe"]
        for field in ("source", "probe", "separated", "clean", "receipt",
                      "clean_mix_reference", "source_labels", "probe_labels"):
            if field in r:
                r[field+"_sha256"] = sha(Path(r[field]))
    assert not {r["piece"] for r in rows if r["split"] == "tune"} & {
        r["piece"] for r in rows if r["split"] == "test"}
    assert not {r[p] for r in rows if r["split"] == "tune" for p in ("player", "probe_player")} & {
        r[p] for r in rows if r["split"] == "test" for p in ("player", "probe_player")}
    dest = root/"split.json"
    if dest.exists():
        raise FileExistsError(dest)
    save(dest, rows)


def errors(s: Settings, t: Settings) -> dict[str, float]:
    """Normalized engineering dial errors, not an acoustic equivalence assertion."""
    def switch(a: float, b: float, ranges: list[tuple[float, float, float]]) -> float:
        if bool(a) != bool(b):
            return 1.
        if not a:
            return 0.
        return float(np.mean([abs(x-y)/scale for x, y, scale in ranges]))

    return {
        "amp_family": float(s.amp != t.amp),
        "gain": abs(s.gain-t.gain)/100,
        "eq": (abs(s.bass-t.bass)+abs(s.treble-t.treble))/200,
        "cab_mic": float(np.mean([s.cab != t.cab, s.mic != t.mic,
                                  abs(s.position-t.position), abs(s.distance-t.distance)])),
        "compression": switch(s.comp, t.comp, [(s.comp, t.comp, 100.)]),
        "drive": switch(s.drive, t.drive, [(s.drive, t.drive, 100.)]),
        "modulation": switch(s.chorus_mix, t.chorus_mix,
                             [(s.chorus_mix, t.chorus_mix, 100.),
                              (s.chorus_rate, t.chorus_rate, 4.)]),
        "delay": switch(s.delay_mix, t.delay_mix,
                        [(s.delay_mix, t.delay_mix, 100.), (s.delay_ms, t.delay_ms, 600.),
                         (s.delay_feedback, t.delay_feedback, 100.)]),
        "reverb": switch(s.reverb_mix, t.reverb_mix,
                         [(s.reverb_mix, t.reverb_mix, 100.),
                          (s.reverb_decay, t.reverb_decay, 4.)]),
    }


def run(root: Path, model_path: Path, split: str, item: str | None = None) -> None:
    model = json.loads(model_path.read_text())
    rows = [r for r in json.loads((root/"split.json").read_text()) if r["split"] == split]
    if item is not None:
        rows = [r for r in rows if r["id"] == item]
        if not rows:
            raise ValueError(f"Unknown item: {item}")
    budgets: tuple[int, ...]
    if split == "test":
        chosen = json.loads((root/"selected.json").read_text())
        if chosen["split_sha256"] != sha(root/"split.json"):
            raise ValueError("Frozen split changed after tuning")
        options = {chosen["name"]: tuple(chosen["weights"])}
        budgets = (chosen["budget"],)
    else:
        options, budgets = WEIGHT_OPTIONS, BUDGETS
    renderer = Renderer()
    for row in rows:
        out = root/split/row["id"]
        out.mkdir(parents=True, exist_ok=True)
        if (out/"results.json").exists():
            continue
        for field in ("source", "probe", "separated", "clean_mix_reference"):
            if field in row and sha(Path(row[field])) != row[field+"_sha256"]:
                raise ValueError(f"Frozen audio hash mismatch: {row['id']} / {field}")
        truth = Settings(**row["truth"])
        di = prepare_di(read(Path(row["probe"]), row["probe_start"], 3.), 1.)
        if row["domain"] == "separated":
            ref_path, ref_start = Path(row["separated"]), row["separated_start"]
            reference = read(ref_path, ref_start, 4.)
            clean = read(Path(row["clean_mix_reference"]), 0., 4.)
        else:
            source = prepare_di(read(Path(row["source"]), row["source_start"], 3.), 1.)
            clean = renderer.render(source, truth)
            save(out/"truth-readback.json", renderer.readback)
            truth = renderer.actual_settings(truth)
            ref_path, ref_start = out/"reference.wav", 0.
            write(ref_path, clean)
            reference = read(ref_path, 0., 4.)
        write(out/"probe.wav", di)
        write(out/"target.wav", normalize(reference, .1))
        oracle = renderer.render(di, truth)
        oracle_repeat = renderer.render(di, truth)
        write(out/"oracle-probe.wav", oracle)
        target_profile, clean_profile, oracle_profile = (
            profile(reference), profile(clean), profile(oracle))
        initial = from_estimates(estimate(ref_path, ref_start, 4., model))
        start_audio = renderer.render(di, initial)
        default = renderer.factory_audio(di)
        write(out/"initial.wav", start_audio)
        write(out/"factory-default.wav", default)

        def measure(audio: np.ndarray, settings: Settings | None,
                    target_profile: dict[str, np.ndarray] = target_profile,
                    clean_profile: dict[str, np.ndarray] = clean_profile,
                    oracle_profile: dict[str, np.ndarray] = oracle_profile,
                    truth: Settings = truth) -> dict[str, Any]:
            p = profile(audio)
            return {
                "target_distance": distance(target_profile, p, EVAL_WEIGHTS),
                "clean_distance": distance(clean_profile, p, EVAL_WEIGHTS),
                "oracle_distance": distance(oracle_profile, p, EVAL_WEIGHTS),
                "clean_groups": {g: float(np.mean(np.abs(clean_profile[g]-p[g]))) for g in GROUPS},
                "errors": errors(settings, truth) if settings else None,
            }

        results = {
            "row": row, "truth": asdict(truth), "initial": asdict(initial),
            "factory_default": measure(default, None),
            "baseline": measure(start_audio, initial),
            "oracle": measure(oracle, truth),
            "repeat_floor": distance(oracle_profile, profile(oracle_repeat), EVAL_WEIGHTS),
            "options": {},
        }
        @lru_cache(maxsize=48)
        def cached(s: Settings, di: np.ndarray = di) -> np.ndarray:
            return renderer.render(di, s)

        def render_cached(_: np.ndarray, settings: Settings,
                          cached: Any = cached) -> np.ndarray:
            return np.asarray(cached(settings), np.float32)

        for name, weights in options.items():
            best, best_audio, trace = search(reference, di, initial, render_cached,
                                             weights, max(budgets))
            save(out/f"{name}-trace.json", trace)
            for budget in budgets:
                winner = min(trace[:budget], key=lambda r: r["loss"])
                setting = Settings(**winner["settings"])
                audio = renderer.render(di, setting)
                actual = renderer.actual_settings(setting)
                key = f"{name}-{budget}"
                results["options"][key] = (measure(audio, actual) |
                                            {"settings": asdict(actual),
                                             "search_loss": winner["loss"],
                                             "evaluations": len(trace[:budget])})
                write(out/f"{key}.wav", audio)
            print(split, row["id"], name, results["options"][f"{name}-{max(budgets)}"],
                  flush=True)
        save(out/"results.json", results)
        cached.cache_clear()


def paired(values: list[float], clusters: list[str]) -> dict[str, Any]:
    """Cluster bootstrap on musical exercise/piece, not independent candidate renders."""
    x = np.asarray(values)
    unique = sorted(set(clusters))
    groups = [x[np.asarray(clusters) == c] for c in unique]
    rng = np.random.default_rng(20261203)
    indices = rng.integers(len(groups), size=(5000, len(groups)))
    sums = np.asarray([g.sum() for g in groups])
    sizes = np.asarray([g.size for g in groups])
    boot = sums[indices].sum(axis=1)/sizes[indices].sum(axis=1)
    return {"mean": float(x.mean()), "std": float(x.std()), "n": len(x),
            "clusters": len(unique), "ci95": np.quantile(boot, [.025, .975]).tolist()}


def summarize(root: Path, split: str, select: bool) -> None:
    rows = [json.loads(p.read_text()) for p in sorted((root/split).glob("*/results.json"))]
    expected = [r for r in json.loads((root/"split.json").read_text()) if r["split"] == split]
    if len(rows) != len(expected):
        raise ValueError(f"Incomplete {split}: {len(rows)}/{len(expected)}")
    options = sorted(rows[0]["options"])
    summary: dict[str, Any] = {}
    domains = sorted({r["row"]["domain"] for r in rows})
    for name in options:
        summary[name] = {}
        for domain in ["all", *domains]:
            subset = [r for r in rows if domain == "all" or r["row"]["domain"] == domain]
            groups = [r["row"]["piece"] for r in subset]
            entry: dict[str, Any] = {}
            for metric in ("target_distance", "clean_distance", "oracle_distance"):
                before = [r["baseline"][metric] for r in subset]
                after = [r["options"][name][metric] for r in subset]
                default = [r["factory_default"][metric] for r in subset]
                entry[metric] = {"baseline": float(np.mean(before)),
                                 "matched": float(np.mean(after)),
                                 "default": float(np.mean(default)),
                                 "paired_gain": paired([b-a for a, b in
                                                        zip(after, before, strict=True)], groups),
                                 "paired_vs_default": paired([b-a for a, b in
                                                              zip(after, default, strict=True)],
                                                             groups)}
            entry["errors"] = {g: {
                "baseline": float(np.mean([r["baseline"]["errors"][g] for r in subset])),
                "matched": float(np.mean([r["options"][name]["errors"][g] for r in subset])),
                "paired_gain": paired([r["baseline"]["errors"][g] -
                                       r["options"][name]["errors"][g] for r in subset], groups),
            } for g in subset[0]["baseline"]["errors"]}
            entry["variation_floor"] = float(np.mean([r["repeat_floor"] for r in subset]))
            entry["oracle_clean_distance"] = float(np.mean([
                r["oracle"]["clean_distance"] for r in subset]))
            summary[name][domain] = entry
    save(root/f"{split}-summary.json", summary)
    if select:
        if split != "tune":
            raise ValueError("Selection is tuning-only")
        # Independent fixed metric: oracle distance isolates the different-DI confound for
        # controllable renders; clean distance for separated (historical proxy not exact).
        scores = {key: float(np.mean([
            summary[key]["controlled"]["oracle_distance"]["matched"],
            summary[key]["separated"]["clean_distance"]["matched"],
        ])) for key in options}
        # Choose smallest score; use smaller render budget for ties.
        chosen = min((k for k in scores if int(k.rsplit("-", 1)[1]) >= 36),
                     key=lambda k: (scores[k], int(k.rsplit("-", 1)[1])))
        name, budget = chosen.rsplit("-", 1)
        save(root/"selected.json", {"name": name, "weights": WEIGHT_OPTIONS[name],
                                    "budget": int(budget), "tuning_scores": scores,
                                    "tune_summary_sha256": sha(root/"tune-summary.json"),
                                    "split_sha256": sha(root/"split.json")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("freeze", "tune", "test", "summarize-tune",
                                         "summarize-test"))
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--techs", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--item", help="Run an explicitly selected frozen item")
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze(args.root, args.prior, args.techs)
    elif args.mode.startswith("summarize"):
        split = args.mode.removeprefix("summarize-")
        summarize(args.root, split, split == "tune")
    else:
        run(args.root, args.model, args.mode, args.item)


if __name__ == "__main__":
    main()
