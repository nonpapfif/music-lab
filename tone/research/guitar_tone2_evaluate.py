"""Frozen evaluation of multi-family guitar tone matching without hardware access."""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from guitar_fx import Audio
from guitar_tone_features import GROUPS, distance, profile
from guitar_tone_match import (
    Renderer,
    Settings,
    estimate,
    from_estimates,
    normalize,
    output_channels,
    prepare_di,
    read,
    search,
    sha,
    write,
)
from guitar_tone_match2 import (
    RIDGES,
    Rig,
    RigRenderer,
    chorus,
    from_v1,
    qc_candidates2,
    search2,
    to_v1,
)
from guitar_tone_rigs import (
    CAB_PREFIXES,
    FAMILIES,
    AmpHost,
    CabLibrary,
    PostHost,
    amp_values,
    cab_values,
    configure,
    eq_values,
    mic_raw_value,
    neutral_values,
    render,
)
from research.guitar_tone_di_audit import verify_pair
from research.guitar_tone_evaluate import EVAL_WEIGHTS, errors, paired, save
from research.guitar_tone_metrics import logmel

OPTIONS = tuple(itertools.product(RIDGES, (1, 3), (120, 200)))
RUNS = "runs-final"
TECHS = ("chords_Drop3_m7", "chords_Set1_min", "chords_Set2_Maj7", "chords_Set3_maj",
         "chords_Set4_aug", "chords_Set4_min", "scales_C", "scales_Gb")
MICS = ("Dynamic 57", "Dynamic 421", "Condenser 184", "Condenser 414", "Ribbon 121",
        "Ribbon 160")


def freeze_ext(root: Path, prior: Path) -> None:
    gs_path = prior.parent/"guitar-fx/data/guitarset/manifest.json"
    techs_path = prior.parent/"tab-strings/independent/manifest.json"
    gs = {r["id"]: r for r in json.loads(gs_path.read_text())}
    techs = {r["id"]: r for r in json.loads(techs_path.read_text())}
    rows: list[dict[str, Any]] = []
    for p, q in ((0, 1), (1, 2), (2, 3), (4, 5), (5, 4)):
        tuning = p < 4
        pieces = ("BN1-129-Eb", "Funk1-114-Ab") if tuning else (
            "Jazz1-130-D", "Rock1-130-A", "SS1-100-C#")
        for piece in pieces:
            for part in ("comp", "solo") if tuning else ("solo",):
                a, b = (gs[f"{player:02}_{piece}_{part}"] for player in (p, q))
                rows.append(dict(id=a["id"], piece=piece, split="tune" if tuning else "test",
                                 domain="controlled", player=p, probe_player=q,
                                 source=a["path"], probe=b["path"], source_sha256=a["sha256"],
                                 probe_sha256=b["sha256"], source_start=1., probe_start=1.))
    for i, piece in enumerate(TECHS):
        a, b = (techs[f"techs-P{p}_{piece}"] for p in ((1, 2) if i%2 == 0 else (2, 1)))
        rows.append(dict(id=a["id"], piece=piece, split="test", domain="techs",
                         player=a["player"], probe_player=b["player"],
                         source=a["source"], probe=b["source"],
                         source_sha256=a["source_sha256"], probe_sha256=b["source_sha256"],
                         source_start=max(0., min(r["start"] for r in a["reference"])-.02),
                         probe_start=max(0., min(r["start"] for r in b["reference"])-.02)))
    rng = np.random.default_rng(20261204)
    families = list(FAMILIES)
    cabs = [f"{key}:{cab}" for key, values in CAB_PREFIXES.items() for cab in values]
    for split in ("tune", "test"):
        order = list(rng.permutation(families))
        subset = [r for r in rows if r["split"] == split]
        for i, row in enumerate(subset):
            family = str(order[i%12])
            f = FAMILIES[family]
            own = "none" if f.amp == "Roses" else f"{f.plugin}:{f.amp}"
            # Exactly half cross-plugin; others own cabinet (including no cabinet).
            cab = (str(rng.choice([c for c in cabs if not c.startswith(f.plugin+":")]))
                   if i%2 else own)
            gains = np.zeros(9)
            if i%2:
                gains[rng.choice(9, size=3, replace=False)] = rng.uniform(-6, 6, size=3)
            truth = Rig(family=family, cab=cab,
                        mic=str(rng.choice(MICS)) if cab != "none" else "none",
                        position=float(rng.uniform(.1, .85)) if cab != "none" else 0.,
                        distance=float(rng.uniform(.05, .6)) if cab != "none" else 0.,
                        gain=float(rng.integers(20, 81)), bass=float(rng.integers(25, 76)),
                        treble=float(rng.integers(25, 76)), eq=tuple(gains),
                        comp=float(rng.integers(30, 81)) if i%3 == 1 else 0.,
                        drive=float(rng.integers(25, 76)) if i%3 == 2 else 0.,
                        chorus_mix=35. if i%4 == 1 else 0.,
                        delay_mix=35. if i%4 == 2 else 0.,
                        delay_ms=float(rng.uniform(120, 620)),
                        reverb_mix=25. if i%4 == 3 else 0.,
                        reverb_decay=float(rng.uniform(1., 3.5)))
            row["truth"] = asdict(truth)
            for key in ("source", "probe"):
                if sha(Path(row[key])) != row[key+"_sha256"]:
                    raise ValueError(f"Frozen source checksum mismatch: {row['id']}")
            if (row["source"] == row["probe"] or row["source_sha256"] == row["probe_sha256"]
                    or row["player"] == row["probe_player"]):
                raise ValueError(f"Non-independent DI pair: {row['id']}")
    assert sum(r["split"] == "tune" for r in rows) == 12
    assert sum(r["split"] == "test" for r in rows) == 14
    path = root/"ext-split.json"
    if path.exists():
        raise FileExistsError(path)
    save(path, rows)
    qc = prior/"qc-transfer/split.json"
    qc_provenance = json.loads((qc.parent/"provenance.json").read_text())
    if sha(qc) != qc_provenance["split_sha256"]:
        raise ValueError("PR55 QC split checksum mismatch")
    hashes = {str(p): sha(p) for p in (path, prior/"revision2/split.json", qc,
                                      gs_path, techs_path, root/"PLAN.md")}
    save(root/"split-hashes.json", hashes)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (root/"FROZEN.md").write_text(
        f"# Frozen evaluation design\n\n{datetime.now(UTC).isoformat()}\n\n"
        f"Code commit: `{commit}`. No v2 test result exists.\n\n"
        "Gates G1–G7: unchanged PLAN.md section 5.4. Positive gain means "
        "PR55 minus v2 for distances, v2 minus PR55 for accuracy.\n\n"
        "T1/T2 selection only, 12 configurations: flat/strong(16)/weak(1), "
        "1/3 starts, 120/200 renders. Equal weight of controlled/TECHS oracle "
        "and separated clean distance; mean nine-group error tie-break.\n\n"
        + "\n".join(f"- `{v}`  `{k}`" for k, v in hashes.items())+"\n")


def check_frozen(root: Path) -> None:
    for path, digest in json.loads((root/"split-hashes.json").read_text()).items():
        if sha(Path(path)) != digest:
            raise ValueError(f"Frozen input changed: {path}")


def truth_render(audio: Audio, rig: Rig, amps: AmpHost, post: PostHost
                 ) -> tuple[Audio, dict[str, Any]]:
    """Independent in-plugin truth: never uses a measured IR or model EQ."""
    f = FAMILIES[rig.family]
    plugin = amps.plugin(f.plugin)
    values = amp_values(plugin, rig)
    values.update(eq_values(f.plugin, f.amp, rig.eq, rig.hpf, rig.lpf, plugin))
    same = rig.cab != "none" and rig.cab.split(":")[0] == f.plugin
    if same:
        cab = rig.cab.split(":")[1]
        if f.plugin == "tim" and f.amp != cab:
            raise ValueError("Tim truth needs same-family own cabinet")
        values.update(cab_values(f.plugin, cab, rig.mic, rig.position, rig.distance))
    actual = configure(plugin, values)
    result = render(plugin, audio, actual)
    receipt: dict[str, Any] = {"amp": actual}
    if same:
        receipt["mic_raw"] = mic_raw_value(plugin, values)
    if rig.cab != "none" and not same:
        key, cab = rig.cab.split(":")
        cabinet = amps.plugin(key)
        values = neutral_values(cabinet) | cab_values(
            key, cab, rig.mic, rig.position, rig.distance, select_amp=True)
        actual_cab = configure(cabinet, values)
        result = render(cabinet, result, actual_cab)
        receipt["cab"] = actual_cab
        receipt["mic_raw"] = mic_raw_value(cabinet, values)
    result = post.render(result, replace(rig, eq=(0.,)*9))
    receipt["post"] = post.readback
    return normalize(chorus(result, rig), .1), receipt


def actual_truth(rig: Rig, receipt: dict[str, Any]) -> Rig:
    """Use the source's actual in-plugin dial readbacks as ground-truth labels."""
    f = FAMILIES[rig.family]
    amp = receipt["amp"]
    cab = receipt.get("cab", amp)
    post = receipt["post"]
    def generic_tone(name: str) -> float:
        v = float(amp[name])
        return v/.24+50. if f.amp == "Funk" else v
    prefix = (f.amp.lower()+"_amp_eq_" if f.plugin == "nolly" else
              CAB_PREFIXES[f.plugin][f.amp]+"_eq_" if f.plugin == "cory" else
              f.amp.lower()+"_eq_")
    bands = (("65_hz", "125_hz", "250_hz", "500_hz", "1_khz", "2_khz",
              "4_khz", "8_khz", "16_khz") if f.plugin == "cory" else
             tuple(f"band_{i}" for i in range(1, 10)))
    rig = replace(rig, gain=float(amp[f.gain]), bass=generic_tone(f.bass),
                  treble=generic_tone(f.treble), comp=float(amp[f.comp+"_compression"]),
                  drive=float(amp[f.drive+"_drive"]),
                  eq=tuple(float(amp[prefix+b]) for b in bands))
    if rig.cab != "none":
        rig = replace(rig, mic_raw=receipt.get("mic_raw"),
                      position=float(cab["cab_l_position"]),
                      distance=float(cab["cab_l_distance"]))
    if post:
        rig = replace(rig, delay_ms=float(post["delay_2_time"]),
                      delay_mix=float(post["delay_2_mix"]),
                      delay_feedback=float(post["delay_2_feedback"]),
                      reverb_mix=float(post["reverb_mix"]),
                      reverb_decay=float(post["reverb_decay"].rstrip("s")))
    return rig


def verify_prior(prior: Path, folder: Path, files: tuple[str, ...]) -> None:
    manifest = json.loads((prior/"artifacts-sha256.json").read_text())
    for name in files:
        path = folder/name
        expected = manifest.get(str(path.relative_to(prior)))
        if not expected or sha(path) != expected:
            raise ValueError(f"PR55 persisted artifact checksum mismatch: {path}")


def measure(target: Audio, clean: Audio, oracle: Audio, audio: Audio,
            settings: Rig | None, truth: Rig | None) -> dict[str, Any]:
    p, c = profile(audio), profile(clean)
    result: dict[str, Any] = {
        "target_distance": distance(profile(target), p, EVAL_WEIGHTS),
        "clean_distance": distance(c, p, EVAL_WEIGHTS),
        "oracle_distance": distance(profile(oracle), p, EVAL_WEIGHTS),
        "clean_groups": {g: float(np.mean(abs(c[g]-p[g]))) for g in GROUPS},
        "logmel_db": float(np.mean(abs(logmel(clean)-logmel(audio)))),
    }
    if settings and truth:
        result["settings"] = asdict(settings)
        result["truth"] = asdict(truth)
        result["errors"] = errors(to_v1(settings), to_v1(truth))
        result["exact"] = {"family": settings.family == truth.family,
                           "plugin": FAMILIES[settings.family].plugin ==
                           FAMILIES[truth.family].plugin,
                           "cab": settings.cab == truth.cab, "mic": settings.mic == truth.mic}
        result["eq_mae_db"] = float(np.mean(abs(np.asarray(settings.eq)-truth.eq)))
        result["position_error"] = abs(settings.position-truth.position)
        result["distance_error"] = abs(settings.distance-truth.distance)
    return result


def option_name(ridge: str, starts: int, budget: int) -> str:
    return f"{ridge}-{starts}-{budget}"


def run_item(root: Path, prior: Path, source_set: str, row: dict[str, Any],
             library: CabLibrary, model_path: Path, options: list[tuple[str, int, int]],
             asset_hash: str, mode: str = "") -> None:
    dest = root/RUNS/source_set/mode/row["id"]
    if (dest/"results.json").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    model = json.loads(model_path.read_text())
    before: dict[str, Any]
    truth: Rig | None
    if source_set == "qc":
        old = prior/"qc-transfer"/mode/row["id"]
        verify_prior(prior, old, ("result.json", "matched.wav", "baseline.wav", "default.wav"))
        original, probe = Path(row["original_di"]), Path(row["di"])
        if sha(Path(row["reference"])) != row["source_sha256"]:
            raise ValueError("QC reference hash mismatch")
        if sha(original) != row["original_di_sha256"] or sha(probe) != row["di_sha256"]:
            raise ValueError("QC DI hash mismatch")
        dur, start = row["duration_s"], row["start_s"]
        level = None if mode == "preserved" else .12
        source_di = prepare_di(read(original, start, dur), level=level)
        di = prepare_di(read(probe, start, dur), level=level)
        truth = None
        ref_path = Path(row["reference"])
        target = clean = oracle = read(ref_path, start, dur)
        initial = from_v1(from_estimates(estimate(ref_path, start, dur, model)))
        previous = json.loads((old/"result.json").read_text())
        old_audio = read(old/"matched.wav", 0., dur)
        before = measure(target, clean, oracle, old_audio, None, None)
        before["qc_parameters"] = previous["scores"]["matched"]["parameter_errors"]
        if abs(before["clean_distance"]-previous["scores"]["matched"]["distance"]) > 1e-5:
            raise ValueError("PR55 QC score mismatch")
        original_hash, probe_hash = row["original_di_sha256"], row["di_sha256"]
    else:
        original, probe = Path(row["source"]), Path(row["probe"])
        original_hash, probe_hash = row["source_sha256"], row["probe_sha256"]
        if row["player"] == row["probe_player"]:
            raise ValueError("Source/probe player mismatch")
        if sha(original) != original_hash or sha(probe) != probe_hash:
            raise ValueError("Frozen DI checksum mismatch")
        for field in ("separated", "clean_mix_reference", "clean", "receipt"):
            if field in row and sha(Path(row[field])) != row[field+"_sha256"]:
                raise ValueError(f"Frozen separated source changed: {field}")
        source_di = prepare_di(read(original, row["source_start"], 3.), 1.)
        di = prepare_di(read(probe, row["probe_start"], 3.), 1.)
        if source_set in ("t1", "h1"):
            old = prior/"revision2"/row["split"]/row["id"]
            verify_prior(prior, old, ("results.json", "probe.wav", "oracle-probe.wav",
                                      "balanced-36.wav", "initial.wav", "factory-default.wav",
                                      "target.wav"))
            if row["domain"] != "separated":
                verify_prior(prior, old, ("reference.wav",))
            previous = json.loads((old/"results.json").read_text())
            if previous["row"] != row:
                raise ValueError("PR55 result/split mismatch")
            truth = from_v1(Settings(**previous["truth"]))
            initial = from_v1(Settings(**previous["initial"]))
            target = (read(Path(row["separated"]), row["separated_start"], 4.)
                      if row["domain"] == "separated" else read(old/"reference.wav", 0., 4.))
            clean = (read(Path(row["clean_mix_reference"]), 0., 4.)
                     if row["domain"] == "separated" else target)
            oracle = read(old/"oracle-probe.wav", 0., 4.)
            di = read(old/"probe.wav", 0., 4.)
            before = measure(target, clean, oracle, read(old/"balanced-36.wav", 0., 4.),
                             from_v1(Settings(**previous["options"]["balanced-36"]["settings"])),
                             truth)
            for key in ("target_distance", "clean_distance", "oracle_distance"):
                if abs(before[key]-previous["options"]["balanced-36"][key]) > 1e-5:
                    raise ValueError(f"PR55 {key} mismatch: {row['id']}")
        else:
            truth = Rig(**(row["truth"] | {"eq": tuple(row["truth"]["eq"])}))
            if (dest/"truth-readback.json").exists() and (dest/"oracle.wav").exists():
                clean = read(dest/"reference.wav", 0., 4.)
                oracle = read(dest/"oracle.wav", 0., 4.)
                truth_receipt = json.loads((dest/"truth-readback.json").read_text())
                for filename, digest in truth_receipt.get("audio_hashes", {}).items():
                    if sha(dest/filename) != digest:
                        raise ValueError("Persisted independent truth audio changed")
                tr = truth_receipt["source"]
            else:
                amps, post = AmpHost(), PostHost()
                clean, tr = truth_render(source_di, truth, amps, post)
                oracle, oracle_readback = truth_render(di, truth, amps, post)
                save(dest/"truth-readback.json", {"source": tr, "oracle": oracle_readback})
                del amps, post
            truth = actual_truth(truth, tr)
            target = clean
            if not (dest/"reference.wav").exists():
                write(dest/"reference.wav", clean)
            initial = from_v1(from_estimates(estimate(dest/"reference.wav", 0., 4., model)))
            before = {}
    expected_di = (prepare_di(read(probe, row["start_s"], row["duration_s"]),
                              level=None if mode == "preserved" else .12)
                   if source_set == "qc" else
                   prepare_di(read(probe, row["probe_start"], 3.), 1.))
    if not (dest/"probe.wav").exists():
        write(dest/"probe.wav", di)
    audit = verify_pair(original, probe, original_hash, probe_hash, dest/"probe.wav",
                        expected_di, source_di)
    for label, data in (("target", target), ("clean", clean), ("oracle", oracle)):
        if not (dest/f"{label}.wav").exists():
            write(dest/f"{label}.wav", data)
    if source_set in ("t2", "h2"):
        v1 = Renderer()

        def v1_render(audio: Audio, setting: Settings) -> Audio:
            return normalize(output_channels(v1.render(audio, setting), target), .1)

        start = to_v1(initial)
        baseline_audio = v1_render(di, start)
        default_audio = normalize(output_channels(v1.factory_audio(di), target), .1)
        if source_set == "h2":
            best, _, _ = search(target, di, start, v1_render, budget=36)
            old_audio = v1_render(di, best)
            before = measure(target, clean, oracle, old_audio,
                             from_v1(v1.actual_settings(best)), truth)
            write(dest/"pr55.wav", old_audio)
        else:
            # T2 selection uses oracle distance; PR55 matched is only required on H2.
            before = measure(target, clean, oracle, baseline_audio, initial, truth)
        del v1
    else:
        baseline_audio = read(old/"baseline.wav" if source_set == "qc" else old/"initial.wav",
                              0., 4.)
        default_audio = read(old/"default.wav" if source_set == "qc" else
                             old/"factory-default.wav", 0., 4.)
    result: dict[str, Any] = {
        "row": row, "audit": audit, "prior": before, "initial": asdict(initial),
        "prior_basis": "v1 estimate (tuning only)" if source_set == "t2" else "PR55 matched",
        "asset_sha256": asset_hash, "model_sha256": sha(model_path),
        "plugin_hashes": library.metadata["plugin_hashes"],
        "truth": asdict(truth) if truth else row["truth"],
        "baseline": measure(target, clean, oracle, baseline_audio, initial, truth),
        "default": measure(target, clean, oracle, default_audio, None, truth),
        "options": {},
    }
    renderer = RigRenderer(library, target, cache=len(options) > 1)
    for ridge, starts, budget in options:
        name = option_name(ridge, starts, budget)
        partial = dest/f"{name}.json"
        if partial.exists():
            result["options"][name] = json.loads(partial.read_text())
            continue
        best_rig, audio, trace = search2(target, di, initial, renderer, RIDGES[ridge],
                                         starts, budget)
        report = measure(target, clean, oracle, audio, best_rig, truth)
        _, repeated = renderer.fixed(di, best_rig)
        report.update(settings=asdict(best_rig), reload_drift=abs(trace[-1]["loss"]-
                      trace[-1]["model_loss"]), au_renders=trace[-1]["au_renders"],
                      repeat_floor=distance(profile(audio), profile(repeated), EVAL_WEIGHTS))
        if source_set == "qc":
            from guitar_tone_match import AMPS
            from quad_cortex.qc_catalog import CHAINS
            from research.guitar_tone_qc import parameter_errors

            projection = to_v1(best_rig)
            if projection.amp in AMPS:
                diagnostic = parameter_errors(replace(projection, cab=projection.amp), row["truth"])
            else:
                diagnostic = {
                    "switch_errors": {k: int(bool(getattr(best_rig, field)) != row["truth"][k])
                                      for k, field in (("comp", "comp"), ("drive", "drive"),
                                                       ("mod", "chorus_mix"),
                                                       ("delay", "delay_mix"),
                                                       ("reverb", "reverb_mix"))},
                    "stock_amp_name_match": False, "stock_cab_name_match": False}
            cab = projection.cab
            diagnostic["stock_cab_name_match"] = (
                cab in AMPS and CHAINS[AMPS.index(cab)][1] ==
                row["truth"]["cab"].removesuffix(" (M)"))
            for field in ("cab_position_nominal_error", "cab_distance_nominal_error"):
                diagnostic.pop(field, None)
            report["qc_parameters"] = diagnostic
            sheet = prior.parent/"qc-device-sheet"
            report["qc_candidate"] = qc_candidates2(best_rig, sheet)
            report["qc_sheet_sha256"] = sha(sheet/"QC_4.1.1_Plugins.csv")
        write(dest/f"{name}.wav", audio)
        save(dest/f"{name}-trace.json", trace)
        save(partial, report)
        result["options"][name] = report
        print(source_set, mode, row["id"], name, report["clean_distance"], flush=True)
    if source_set in ("h1", "h2", "qc"):
        _, starts, budget = options[0]
        rig, audio, trace = search2(target, di, initial, renderer, float("inf"),
                                    starts, budget, restricted=True)
        result["ablation"] = measure(target, clean, oracle, audio, rig, truth)
        write(dest/"ablation.wav", audio)
        save(dest/"ablation-trace.json", trace)
    save(dest/"results.json", result)


def rows_for(root: Path, prior: Path, name: str) -> list[dict[str, Any]]:
    if name == "qc":
        return list(json.loads((prior/"qc-transfer/split.json").read_text()))
    path = prior/"revision2/split.json" if name in ("t1", "h1") else root/"ext-split.json"
    split = "tune" if name.startswith("t") else "test"
    return [r for r in json.loads(path.read_text()) if r["split"] == split]


def select(root: Path, prior: Path) -> None:
    all_results = []
    for name in ("t1", "t2"):
        for row in rows_for(root, prior, name):
            all_results.append(json.loads((root/RUNS/name/row["id"]/"results.json").read_text()))
    scores = {}
    for ridge, starts, budget in OPTIONS:
        name = option_name(ridge, starts, budget)
        oracle = [r["options"][name]["oracle_distance"] for r in all_results
                  if r["row"]["domain"] != "separated"]
        clean = [r["options"][name]["clean_distance"] for r in all_results
                 if r["row"]["domain"] == "separated"]
        param = [v for r in all_results for v in r["options"][name]["errors"].values()]
        scores[name] = dict(score=float((np.mean(oracle)+np.mean(clean))/2),
                            parameter_error=float(np.mean(param)),
                            ridge=ridge, starts=starts, budget=budget)
    assets = {r["asset_sha256"] for r in all_results}
    models = {r["model_sha256"] for r in all_results}
    if len(assets) != 1 or len(models) != 1:
        raise ValueError("Tuning receipts mix incompatible measured assets or models")
    best = min(scores, key=lambda k: (scores[k]["score"], scores[k]["parameter_error"]))
    out = root/"selected.json"
    if out.exists():
        raise FileExistsError(out)
    save(out, scores[best] | {"option": best, "scores": scores,
                              "split_sha256": sha(root/"split-hashes.json"),
                              "asset_sha256": assets.pop(), "model_sha256": models.pop()})


def summarize(root: Path, prior: Path) -> None:
    selected = json.loads((root/"selected.json").read_text())
    option = selected["option"]
    summary: dict[str, Any] = {}
    all_audits: list[dict[str, Any]] = []
    table = ["| Set | Item | PR55 profile | v2 profile | PR55 logmel | v2 logmel | "
             "Ablation profile | v2 reload drift | AU renders |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, mode in (("h1", ""), ("h2", ""), ("qc", "normalized"), ("qc", "preserved")):
        results = [json.loads((root/RUNS/name/mode/r["id"]/"results.json").read_text())
                   for r in rows_for(root, prior, name)]
        clusters = [r["row"]["id"].split("-")[0] if name == "qc" else r["row"]["piece"]
                    for r in results]
        metrics: dict[str, Any] = {}
        after = [r["options"][option] for r in results]
        all_audits.extend(r["audit"] for r in results)
        for metric in ("target_distance", "clean_distance", "oracle_distance", "logmel_db"):
            values = [r[metric] for r in after]
            metrics[metric] = {"v2": float(np.mean(values)), "v2_sd": float(np.std(values))}
            for method in ("prior", "baseline", "default", "ablation"):
                before = [r[method][metric] for r in results]
                metrics[metric][method] = {
                    "mean": float(np.mean(before)), "sd": float(np.std(before)),
                    "gain": paired([b-a for b, a in zip(before, values, strict=True)], clusters)}
        def compare(low: list[float], high: list[float], higher_better: bool = False,
                    cluster_names: list[str] = clusters
                    ) -> dict[str, Any]:
            sign = -1 if higher_better else 1
            return {"prior": float(np.mean(low)), "v2": float(np.mean(high)),
                    "prior_sd": float(np.std(low)), "v2_sd": float(np.std(high)),
                    "gain": paired([sign*(b-a) for b, a in zip(low, high, strict=True)],
                                   cluster_names)}
        for group in GROUPS:
            metrics[group] = compare([r["prior"]["clean_groups"][group] for r in results],
                                     [r["clean_groups"][group] for r in after])
        metrics["non_envelope"] = compare(
            [float(np.mean([r["prior"]["clean_groups"][g] for g in GROUPS[1:]]))
             for r in results],
            [float(np.mean([r["clean_groups"][g] for g in GROUPS[1:]])) for r in after])
        for key in ("reload_drift", "repeat_floor", "au_renders"):
            values = [r[key] for r in after]
            metrics[key] = dict(mean=float(np.mean(values)), sd=float(np.std(values)),
                                max=max(values))
        ablation_renders = [json.loads((root/RUNS/name/mode/r["row"]["id"]/
                                       "ablation-trace.json").read_text())[-1]["au_renders"]
                            for r in results]
        metrics["ablation_au_renders"] = dict(mean=float(np.mean(ablation_renders)),
                                               sd=float(np.std(ablation_renders)),
                                               max=max(ablation_renders))
        if name != "qc":
            metrics["errors"] = {}
            for group in after[0]["errors"]:
                metrics["errors"][group] = compare(
                    [r["prior"]["errors"][group] for r in results],
                    [r["errors"][group] for r in after])
            metrics["mean_error"] = compare(
                [float(np.mean(list(r["prior"]["errors"].values()))) for r in results],
                [float(np.mean(list(r["errors"].values()))) for r in after])
            metrics["exact"] = {key: compare(
                [float(r["prior"]["exact"][key]) for r in results],
                [float(r["exact"][key]) for r in after], higher_better=True)
                for key in ("family", "plugin", "cab", "mic")}
            metrics["presence"] = {field: compare(
                [float(bool(r["prior"]["settings"][field]) == bool(r["truth"][field]))
                 for r in results],
                [float(bool(r["settings"][field]) == bool(r["truth"][field]))
                 for r in after], higher_better=True)
                for field in ("comp", "drive", "chorus_mix", "delay_mix", "reverb_mix")}
            metrics["common_support_dial_mae"] = {}
            for field, active in (("gain", None), ("bass", None), ("treble", None),
                                  ("position", None), ("distance", None), ("comp", "comp"),
                                  ("drive", "drive"), ("chorus_mix", "chorus_mix"),
                                  ("chorus_rate", "chorus_mix"), ("delay_mix", "delay_mix"),
                                  ("delay_ms", "delay_mix"), ("delay_feedback", "delay_mix"),
                                  ("reverb_mix", "reverb_mix"), ("reverb_decay", "reverb_mix")):
                indices = [i for i, r in enumerate(results) if not active or
                           (r["truth"][active] and r["prior"]["settings"][active]
                            and after[i]["settings"][active])]
                before = [abs(float(results[i]["prior"]["settings"][field])-
                              float(results[i]["truth"][field])) for i in indices]
                current = [abs(float(after[i]["settings"][field])-
                               float(results[i]["truth"][field])) for i in indices]
                metrics["common_support_dial_mae"][field] = (
                    dict(prior=float(np.mean(before)), v2=float(np.mean(current)),
                         gain=paired([b-a for b, a in zip(before, current, strict=True)],
                                     [clusters[i] for i in indices]))
                    if indices else {"n": 0})
            metrics["same_family_dial_mae"] = {}
            for label, candidates in (("prior", [r["prior"] for r in results]), ("v2", after)):
                indices = [i for i, r in enumerate(candidates)
                           if r["settings"]["family"] == results[i]["truth"]["family"]]
                metrics["same_family_dial_mae"][label] = {
                    field: {"n": len(indices), "mae": float(np.mean([
                        abs(candidates[i]["settings"][field]-results[i]["truth"][field])
                        for i in indices])) if indices else None}
                    for field in ("gain", "bass", "treble")}
            if name == "h2":
                indices = [i for i, r in enumerate(results)
                           if r["truth"].get("mic_raw") is not None]
                metrics["raw_mic_member_exact"] = {
                    "n": len(indices),
                    "v2": float(np.mean([after[i]["settings"]["cab"] == results[i]["truth"]["cab"]
                                         and after[i]["settings"]["mic"] ==
                                         results[i]["truth"]["mic"]
                                         and after[i]["settings"]["mic_raw"] ==
                                         results[i]["truth"]["mic_raw"] for i in indices])),
                    "prior": None, "basis": "AU raw member; PR55 did not record raw member labels"}
            for key in ("eq_mae_db", "position_error", "distance_error"):
                metrics[key] = compare([r["prior"][key] for r in results],
                                       [r[key] for r in after])
        else:
            metrics["presence_error"] = {key: compare(
                [float(r["prior"]["qc_parameters"]["switch_errors"][key]) for r in results],
                [float(r["qc_parameters"]["switch_errors"][key]) for r in after])
                for key in ("comp", "drive", "mod", "delay", "reverb")}
            for key in ("stock_amp_name_match", "stock_cab_name_match"):
                metrics[key] = compare(
                    [float(r["prior"]["qc_parameters"][key]) for r in results],
                    [float(r["qc_parameters"][key]) for r in after], higher_better=True)
        name_mode = name+mode
        summary[name_mode] = metrics
        for result, score in zip(results, after, strict=True):
            table.append(f"| {name_mode} | {result['row']['id']} | "
                         f"{result['prior']['clean_distance']:.4f} | "
                         f"{score['clean_distance']:.4f} | "
                         f"{result['prior']['logmel_db']:.3f} | {score['logmel_db']:.3f} | "
                         f"{result['ablation']['clean_distance']:.4f} | "
                         f"{score['reload_drift']:.4f} | {score['au_renders']} |")
    h1, h2 = summary["h1"], summary["h2"]
    gates = {
        "G1": h1["clean_distance"]["prior"]["gain"]["ci95"][0] > 0,
        "G2": h1["logmel_db"]["prior"]["gain"]["ci95"][0] > 0,
        "G3": h1["non_envelope"]["gain"]["ci95"][1] >= 0,
        "G4": h1["mean_error"]["v2"] < .344 and h1["exact"]["family"]["v2"] >= .5,
        "G5": all(h2["exact"][k]["gain"]["ci95"][0] > 0 for k in ("cab", "mic")),
        "G6": all(summary["qc"+mode][k]["prior"]["gain"]["ci95"][0] > 0
                  for mode in ("normalized", "preserved")
                  for k in ("clean_distance", "logmel_db")),
        "G7": False,
    }
    audits_ok = len(all_audits) == 56 and all(
        Path(a["original"]).resolve() != Path(a["probe"]).resolve()
        and a["original_sha256"] != a["probe_sha256"]
        and a["probe_max_abs_error"] < 2e-7 and a["original_max_abs_difference"] > 2e-7
        for a in all_audits)
    replay_path = root/"v1-replay-comparison.json"
    if replay_path.exists():
        replays = json.loads(replay_path.read_text())
        gates["G7"] = audits_ok and all(
            replays[mode]["receipt_byte_equal"] and all(replays[mode]["wav_hash_equal"].values())
            for mode in ("own", "library"))
    save(root/"summary.json", summary | {"gates": gates,
                                         "di_audit": {"n": len(all_audits), "passed": audits_ok}})
    (root/"per-item.md").write_text("\n".join(table)+"\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("command", choices=("freeze-ext", "tune", "select", "test-pr55",
                                           "test-ext", "qc", "summarize"))
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--cab-irs", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--item")
    parser.add_argument("--mode", choices=("normalized", "preserved"), default="normalized")
    args = parser.parse_args()
    if args.command == "freeze-ext":
        freeze_ext(args.root, args.prior)
        return
    check_frozen(args.root)
    if args.command == "select":
        select(args.root, args.prior)
        return
    if args.command == "summarize":
        summarize(args.root, args.prior)
        return
    if not args.cab_irs or not args.model:
        parser.error("Rendering requires --cab-irs and --model")
    asset_hash = sha(args.cab_irs)
    library = CabLibrary.load(args.cab_irs)
    if args.command == "tune":
        names: tuple[str, ...] = ("t1", "t2")
        options = list(OPTIONS)
    else:
        names = ({"test-pr55": "h1", "test-ext": "h2", "qc": "qc"}[args.command],)
        chosen = json.loads((args.root/"selected.json").read_text())
        if chosen["split_sha256"] != sha(args.root/"split-hashes.json"):
            raise ValueError("Selection split changed")
        if chosen["asset_sha256"] != asset_hash or chosen["model_sha256"] != sha(args.model):
            raise ValueError("Selected asset or model checksum mismatch")
        options = [(chosen["ridge"], chosen["starts"], chosen["budget"])]
    found = False
    for name in names:
        for row in rows_for(args.root, args.prior, name):
            if args.item and row["id"] != args.item:
                continue
            found = True
            run_item(args.root, args.prior, name, row, library, args.model, options, asset_hash,
                     args.mode if name == "qc" else "")
    if not found:
        raise ValueError(f"Unknown item: {args.item}")


if __name__ == "__main__":
    main()
