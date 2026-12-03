"""Read-only AU knob sensitivity on one tuning DI; no inference labels are added."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from guitar_tone_features import GROUPS, distance, profile
from guitar_tone_match import AMPS, MICS, Renderer, Settings, prepare_di, read, write
from research.guitar_tone_evaluate import EVAL_WEIGHTS, save


def run(root: Path) -> None:
    manifest = json.loads((root/"split.json").read_text())
    item = next(r for r in manifest if r["split"] == "tune" and r["domain"] == "controlled")
    di = prepare_di(read(Path(item["probe"]), item["probe_start"], 3.), 1.)
    out = root/"characterization"
    out.mkdir(exist_ok=False)
    host = Renderer()
    neutral = Settings(amp="Clean", cab="Clean")
    baseline = host.render(di, neutral)
    base_profile = profile(baseline)
    cases = []
    for amp in AMPS:
        for gain in (20., 50., 80.):
            cases.append((f"{amp}-gain-{gain:g}", replace(neutral, amp=amp, cab=amp, gain=gain)))
        for key in ("bass", "treble"):
            for value in (25., 75.):
                cases.append((f"{amp}-{key}-{value:g}",
                              replace(neutral, amp=amp, cab=amp, **{key: value})))  # type: ignore[arg-type]
    for cab in AMPS:
        for mic in MICS:
            cases.append((f"{cab}-{mic}", replace(neutral, amp=cab, cab=cab, mic=mic)))
    cases += [
        ("mic-outward", replace(neutral, position=.85)),
        ("mic-distant", replace(neutral, distance=.7)),
        ("compressor", replace(neutral, comp=70.)),
        ("overdrive", replace(neutral, drive=70.)),
        ("chorus", replace(neutral, chorus_mix=50., chorus_rate=2.4)),
        ("delay-180", replace(neutral, delay_mix=40., delay_ms=180.)),
        ("delay-550", replace(neutral, delay_mix=40., delay_ms=550.)),
        ("reverb-1.2", replace(neutral, reverb_mix=40., reverb_decay=1.2)),
        ("reverb-3.0", replace(neutral, reverb_mix=40., reverb_decay=3.)),
    ]
    rows: list[dict[str, Any]] = []
    write(out/"neutral.wav", baseline)
    for name, settings in cases:
        audio = host.render(di, settings)
        p = profile(audio)
        row = {"name": name, "settings": asdict(host.actual_settings(settings)),
               "all_readbacks": host.readback,
               "distance_to_neutral": distance(p, base_profile, EVAL_WEIGHTS),
               "groups": {g: float(np.mean(np.abs(p[g]-base_profile[g]))) for g in GROUPS},
               "crest_db": float(20*np.log10(np.quantile(np.abs(audio), .999) /
                                            np.sqrt(np.mean(audio**2)))),
               "high_to_low_db": float(10*(p["envelope"][8:11].mean() -
                                           p["envelope"][2:5].mean())),
               "dynamic_range_proxy": p["dynamics"].tolist()}
        rows.append(row)
        write(out/f"{name}.wav", audio)
        print(name, row["distance_to_neutral"], row["crest_db"], row["high_to_low_db"], flush=True)
    save(out/"measurements.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
