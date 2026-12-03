"""Fresh AU control configurations to increase parameter-identification coverage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard import load_plugin  # type: ignore[attr-defined]
from pedalboard.io import AudioFile

from research.guitar_fx_evaluate import normalize
from research.guitar_fx_round2_data import (
    AU_RATE,
    DURATION,
    GUARD,
    NAMES,
    configure,
    truth_for,
    values_for,
    write,
)
from research.guitar_fx_round3 import assess, fit, measure, with_gain_probe

COUNTS = {"train": 18, "tune": 10, "test": 12}


def render_grid(output: Path, prior: Path, split: str, name: str,
                seed_offset: int = 0) -> None:
    out = output/"renders"
    out.mkdir(exist_ok=True, parents=True)
    plugin: Any = load_plugin(f"/Library/Audio/Plug-Ins/Components/Archetype {name} X.component")
    manifest = json.loads((prior/"data/guitarset/manifest.json").read_text())
    ids = sorted({r["player"] for r in manifest if r["split"] == split})
    sources = [r for player in ids for r in
               sorted([s for s in manifest if s["player"] == player], key=lambda s: s["id"])[:4]]
    inputs = []
    for item in sources:
        with AudioFile(item["path"]).resampled_to(AU_RATE) as source:
            source.seek(2*AU_RATE)
            dry = source.read(3*AU_RATE)
        dry = normalize(dry, .12)
        inputs.append(np.pad(np.repeat(dry, 2, axis=0), ((0, 0), (0, 2*AU_RATE))))
    joined = np.concatenate(inputs, axis=1)
    for case in range(COUNTS[split]):
        key = f"grid3-{name.replace(' ', '_')}-{split}-{case:02d}"
        receipt = out/f"{key}.json"
        if receipt.exists():
            continue
        seed = 20261203+10000*NAMES.index(name)+1000*list(COUNTS).index(split)+case+seed_offset
        rng = np.random.default_rng(seed)
        flags = tuple(int(v) for v in rng.integers(0, 2, 5))
        if name == "Cory Wong" and case%3 < 2:
            flags = flags[:2]+(1,)+flags[3:]
        requested = values_for(plugin, name, flags, rng)
        actual = configure(plugin, requested)
        truth = truth_for(name, actual)
        params = {k: str(getattr(plugin, k)) for k in plugin.parameters}
        processed = plugin(joined, AU_RATE, reset=True)
        rows = []
        for i, item in enumerate(sources):
            start = i*(DURATION+GUARD)*AU_RATE
            audio = normalize(processed[:, start:start+DURATION*AU_RATE], .1)
            dest = out/f"{key}-{item['id']}.wav"
            write(dest, audio, AU_RATE)
            rows.append(measure({"id": dest.stem, "source": item["id"], "split": split,
                                 "case": key, "domain": "au_grid", "plugin": name,
                                 "path": str(dest), "truth": truth,
                                 "tempo_bpm": item["tempo_bpm"]}))
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(json.dumps({"seed": seed, "requested": requested, "readback": actual,
                                         "all_parameters": params, "rows": rows}))
        temporary.replace(receipt)
        print(key, len(rows), flush=True)


def read_grid(output: Path, split: str) -> list[dict[str, Any]]:
    rows = []
    paths = sorted((output/"renders").glob(f"grid3-*-{split}-*.json"))
    if len(paths) != len(NAMES)*COUNTS[split]:
        raise ValueError("Incomplete fresh AU configuration grid")
    expected = {"train": 12, "tune": 4, "test": 8}[split]
    seen = set()
    for path in paths:
        receipt = json.loads(path.read_text())
        current = receipt["rows"]
        if len(current) != expected:
            raise ValueError(f"Incomplete AU receipt: {path}")
        for row in current:
            if row["split"] != split or row["id"] in seen:
                raise ValueError(f"Duplicate or wrong-split AU row: {row['id']}")
            seen.add(row["id"])
        rows.extend(current)
    return rows


def main(root: Path, prior: Path, stage: str, plugin: str | None) -> None:
    out = root/"au-grid"
    out.mkdir(exist_ok=True)
    if stage in COUNTS:
        for name in (plugin,) if plugin else NAMES:
            render_grid(out, prior, stage, name)
        return
    v2 = with_gain_probe(json.loads((prior/"round2/models/selected-model.json").read_text()))
    if stage == "fit":
        train = json.loads((root/"features-train.json").read_text())+read_grid(out, "train")
        tune = json.loads((root/"features-tune.json").read_text())+read_grid(out, "tune")
        model = fit(train, tune, v2)
        (out/"detail-model.json").write_text(json.dumps(model))
        (out/"selected-model.json").write_text(json.dumps(dict(v2, detail=model)))
        assess(out, tune, v2, model, "tune")
    elif stage == "score":
        model = json.loads((out/"detail-model.json").read_text())
        assess(out, read_grid(out, "test"), v2, model, "fresh-test")
        rows = json.loads((root/"features-test.json").read_text())
        tempos = {r["id"]: r["tempo_bpm"] for r in json.loads(
            (prior/"data/guitarset/manifest.json").read_text())}
        for row in rows:
            row["tempo_bpm"] = tempos[row["source"]]
        assess(out, rows, v2, model, "prior-test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("stage", choices=(*COUNTS, "fit", "score"))
    parser.add_argument("--plugin", choices=NAMES)
    args = parser.parse_args()
    main(args.root, args.prior, args.stage, args.plugin)
