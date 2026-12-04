"""Supplementary frozen comparison of old renders and blinded real-song auditions."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np

from guitar_tone_features import RATE
from guitar_tone_match import (
    Renderer,
    normalize,
    output_channels,
    prepare_di,
    read,
    sha,
    write,
)
from guitar_tone_rigs import CabLibrary
from minifreak_lab.match_features import read_wav
from minifreak_lab.match_midi import read_midi
from minifreak_lab.match_render import MiniFreakRenderer, RenderConfig, write_raw_wav
from research.tone_real_targets import (
    DURATION,
    FIT_START,
    check_row,
    load,
    render_settings,
    save,
    score,
)


def audio(path: str) -> np.ndarray:
    return np.asarray(read_wav(Path(path), RATE)[0])


def historical_freeze(root: Path, previous: Path) -> None:
    """Freeze paths/hashes before scoring, using only the published test cohorts."""
    rows: list[dict[str, Any]] = []
    prior = previous / "guitar-tone-match/revision2/test"
    current = previous / "guitar-tone-match-2/runs-final"
    for cohort in ("h1", "h2"):
        for dest in sorted((current / cohort).iterdir()):
            item = load(dest / "results.json")["row"]
            v1 = prior / dest.name / "balanced-36.wav" if cohort == "h1" else dest / "pr55.wav"
            v2 = dest / "strong-3-200.wav"
            paths = [v1, v2, dest / "clean.wav", dest / "oracle.wav"]
            rows.append({
                "kind": "guitar", "id": dest.name, "cohort": cohort,
                "cluster": item["piece"], "domain": item["domain"],
                "v1": str(v1), "v2": str(v2), "clean": str(paths[2]), "oracle": str(paths[3]),
                "inputs": {str(p): sha(p) for p in paths},
            })
    synth = previous / "synth-search"
    for dest in sorted((synth / "eval/test/balanced-72").glob("*/result.json")):
        adaptive = load(dest)
        ident = adaptive["id"]
        legacy = load(synth / "eval/test/legacy-24" / ident / "result.json")
        reference = synth / "data/renders" / ident / "target.wav"
        takes_by_method = {
            "retrieval": adaptive["a"]["takes"], "legacy": legacy["b"]["takes"],
            "adaptive": adaptive["b"]["takes"],
        }
        hashes = {r["wav"]: r["wav_sha256"] for takes in takes_by_method.values() for r in takes}
        hashes[str(reference)] = sha(reference)
        rows.append({
            "kind": "synth", "id": ident, "cluster": ident, "cohort": "edited-plugin",
            "clean": str(reference), "inputs": hashes,
            "candidates": {
                name: [r["wav"] for r in takes] for name, takes in takes_by_method.items()
            },
        })
    file = root / "historical-frozen.json"
    if file.exists():
        raise FileExistsError(file)
    save(file, rows)


def historical_score(root: Path) -> None:
    rows = load(root / "historical-frozen.json")
    for row in rows:
        check_row(row)
        ref = audio(row["clean"])
        if row["kind"] == "guitar":
            oracle = audio(row["oracle"])
            row["scores"] = {
                key: {"clean": score(ref, audio(row[key]), aligned=False),
                      "oracle": score(oracle, audio(row[key]), aligned=True)}
                for key in ("v1", "v2")
            }
        else:
            row["scores"] = {}
            for key, takes in row["candidates"].items():
                measures = [score(ref, audio(path), aligned=True) for path in takes]
                row["scores"][key] = {
                    field: float(np.mean([r[field] for r in measures])) for field in measures[0]
                }
    save(root / "historical-scores.json", rows)


def prior_qc(root: Path, previous: Path) -> None:
    """Rescore the previously published real-gt 8–12 s WAVs without rerendering."""
    config = load(root / "frozen.json")
    check_row(config)
    old = previous / "real-gt"
    hashes = load(old / "PROVENANCE.json")["artifact_sha256"]
    rows = []
    for row in config["rows"]:
        if row["kind"] != "qc":
            continue
        check_row(row)
        a = read(Path(row["source"]), 8., DURATION)
        candidates = {
            "v1": old / "tone-v1" / row["id"] / "matched.wav",
            "v2": old / "tone-v2" / row["id"] / "matched.wav",
            "default": old / "tone-v1" / row["id"] / "default.wav",
        }
        for p in candidates.values():
            expected = hashes.get(str(p.relative_to(old)), hashes.get(str(p)))
            if expected != sha(p):
                raise ValueError(f"Previous audio hash mismatch: {p}")
        rows.append({
            "id": row["id"], "cluster": row["cluster"], "prior_12": row["prior_12"],
            "scores": {k: score(a, audio(str(p)), aligned=False) for k, p in candidates.items()},
            "inputs": {str(p): sha(p) for p in candidates.values()},
        })
    save(root / "prior-qc-scores.json", rows)


def level_match(audios: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Identical RMS and common peak headroom; never independently peak-limit."""
    normalized = {}
    for key, audio in audios.items():
        mono = audio.mean(axis=0, keepdims=True)
        rms = float(np.sqrt(np.mean(mono**2)))
        if rms < 1e-8:
            raise ValueError(f"Silent audition: {key}")
        normalized[key] = mono / rms
    level = min(.1, .9 / max(float(np.max(abs(a))) for a in normalized.values()))
    return {key: a * level for key, a in normalized.items()}


def blind_song(root: Path, item: str | None = None) -> None:
    config = load(root / "frozen.json")
    check_row(config)
    library = CabLibrary.load(Path(config["cabs"]))
    p1 = Path(config["p1"])
    di = prepare_di(read(p1, FIT_START - 1, DURATION + 1))
    captures = {r["id"]: r for r in config["rows"] if r["kind"] == "qc"}
    songs = [r for r in config["rows"] if r["kind"] == "song"]
    for i, row in enumerate(songs):
        if item and row["id"] != item:
            continue
        check_row(row)
        capture = captures[row["prior_scene"]]
        check_row(capture)
        dest = root / "song" / row["id"]
        if (dest / "same-di-scores.json").exists():
            continue
        ref = read(Path(row["source"]), row["start"], DURATION).mean(axis=0, keepdims=True)
        qc = read(Path(row["prior_capture"]), FIT_START + capture["latency"], DURATION)
        default = normalize(output_channels(Renderer().factory_audio(di), ref), .1)[:, RATE:]
        matched = load(dest / "v2/match.json")["matched"]
        candidate = render_settings(matched, "v2", di, ref, library)[:, RATE:]
        audios = level_match({
            "reference": ref, "default": default, "qc_prior": qc, "v2": candidate
        })
        order = ["default", "qc_prior", "v2"]
        random.Random(20261204 + i).shuffle(order)
        key = dict(zip(("A", "B", "C"), order, strict=True))
        blind = root / "blind" / f"{i+1:02d}"
        blind.mkdir(parents=True, exist_ok=False)
        write(blind / "reference.wav", audios["reference"])
        for label, name in key.items():
            write(blind / f"{label}.wav", audios[name])
        save(dest / "blind-key.json", {"mapping": key, "blind": str(blind), "row": row["id"]})
        save(dest / "same-di-scores.json", {
            name: score(audios["reference"], audios[name], aligned=False) for name in key.values()
        })


def wasure_prior(root: Path) -> None:
    """Replay the actual saved user brass patch on the earlier approximate chorus MIDI."""
    config = load(root / "frozen-wasure.json")
    check_row(config)
    row = next(r for r in config["rows"] if r["id"] == "wasure-chorus-stem")
    check_row(row)
    target = audio(row["source"])
    midi = Path(row["midi"])
    phrase = read_midi(midi)
    tail = max(.5, target.shape[-1] / RATE - phrase.duration_seconds)
    dest = root / "wasure-user-prior"
    dest.mkdir(exist_ok=False)
    patch = Path(config["user_prior"]["brass"])
    with MiniFreakRenderer(midi_path=midi, config=RenderConfig(tail_seconds=tail)) as renderer:
        rendered = renderer.render_candidate(patch)
        write_raw_wav(dest / "brass.wav", rendered.audio, rendered.sample_rate)
        save(dest / "receipt.json", {
            "source": str(patch), "source_sha256": sha(patch),
            "midi": str(midi), "midi_sha256": sha(midi), "reference": row["source"],
            "plugin_identity": renderer.plugin_identity,
            "score": score(target, rendered.audio, aligned=True),
            "basis": "Fresh software replay of a user-authored patch, approximate archived MIDI",
        })


def synth_repeats(root: Path) -> None:
    """Withheld-metric sensitivity to the plugin's independent reload takes."""
    rows = []
    for manifest in ("frozen.json", "frozen-wasure.json"):
        if not (root / manifest).is_file():
            continue
        config = load(root / manifest)
        check_row(config)
        for row in config["rows"]:
            if row["kind"] != "synth":
                continue
            check_row(row)
            dest = root / "synth" / row["id"]
            ref = audio(row["source"])
            report: dict[str, Any] = {
                "id": row["id"], "domain": row["domain"], "cluster": row["cluster"],
                "scores": {}, "takes": {}, "status": {}, "factory": {},
            }
            for mode in ("full", "adaptive"):
                file = dest / mode / "manifest.json"
                if not file.is_file():
                    report["status"][mode] = "missing"
                    continue
                match = load(file)
                report["status"][mode] = match["status"]
                if match["status"] != "complete":
                    continue
                report["factory"][mode] = match["selected_source"]["source_sha256"]
                for label in ("A", "B"):
                    variant = ("retrieval" if mode == "full" else "retrieval-adaptive") \
                        if label == "A" else ("legacy" if mode == "full" else "adaptive")
                    takes = []
                    for take in match[label]["fresh_reloads"]:
                        file = dest / mode / take["file"]
                        if sha(file) != take["sha256"]:
                            raise ValueError(f"Reload audio changed: {file}")
                        takes.append(score(ref, audio(str(file)), aligned=True))
                    report["takes"][variant] = takes
                    report["scores"][variant] = {
                        key: float(np.mean([x[key] for x in takes])) for key in takes[0]
                    }
            rows.append(report)
    save(root / "synth-repeat-scores.json", rows)


def plugin_oracles(root: Path) -> None:
    """Measure software replay floor from archived companion patch and MIDI bytes."""
    config = load(root / "plugin-oracle-frozen.json")
    check_row(config)
    results = []
    for row in config["rows"]:
        check_row(row)
        ref = audio(row["source"])
        midi = Path(row["midi"])
        preset = Path(row["preset"])
        tail = max(.5, ref.shape[-1] / RATE - read_midi(midi).duration_seconds)
        dest = root / "plugin-oracles" / row["id"]
        dest.mkdir(parents=True, exist_ok=False)
        takes: list[dict[str, Any]] = []
        with MiniFreakRenderer(midi_path=midi, config=RenderConfig(tail_seconds=tail)) as host:
            for i in range(2):
                rendered = host.render_candidate(preset)
                file = dest / f"take-{i+1}.wav"
                write_raw_wav(file, rendered.audio, rendered.sample_rate)
                takes.append({"file": str(file), "sha256": sha(file),
                              "score": score(ref, rendered.audio, aligned=True)})
        results.append({
            "id": row["id"], "receipt_match": row["companion_patch_receipt_match"],
            "preset": str(preset), "preset_sha256": sha(preset),
            "midi_sha256": sha(midi), "takes": takes,
            "mean": {key: float(np.mean([r["score"][key] for r in takes]))
                     for key in takes[0]["score"]},
        })
    save(root / "plugin-oracle-scores.json", results)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("historical-freeze", "historical-score", "prior-qc",
                                     "blind", "wasure-prior", "synth-repeats", "plugin-oracles"))
    p.add_argument("--previous", type=Path)
    p.add_argument("--item")
    a = p.parse_args()
    if a.action in ("historical-freeze", "prior-qc"):
        if a.previous is None:
            p.error("--previous is required")
        if a.action == "historical-freeze":
            historical_freeze(a.root, a.previous)
        else:
            prior_qc(a.root, a.previous)
    elif a.action == "historical-score":
        historical_score(a.root)
    elif a.action == "wasure-prior":
        wasure_prior(a.root)
    elif a.action == "synth-repeats":
        synth_repeats(a.root)
    elif a.action == "plugin-oracles":
        plugin_oracles(a.root)
    else:
        blind_song(a.root, a.item)


if __name__ == "__main__":
    main()
