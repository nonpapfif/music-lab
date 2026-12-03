"""Measure cabinet-grid resolution, EQ model, and amplifier-family differences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from guitar_tone_match import read, write
from guitar_tone_rigs import (
    DISTANCES,
    FAMILIES,
    POSITIONS,
    AmpHost,
    cab_impulse,
    cab_values,
    configure,
    eq_measure,
    neutral_values,
)
from research.guitar_tone2_characterize import score


def run(di_path: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    di = read(di_path, 0., 4.)
    host = AmpHost()
    plugin = host.plugin("nolly")
    configure(plugin, neutral_values(plugin))
    cache: dict[tuple[float, float], np.ndarray] = {}

    def ir(p: float, d: float) -> np.ndarray:
        if (p, d) not in cache:
            response, _ = cab_impulse(plugin, cab_values(
                "nolly", "Crunch", "Dynamic 57", p, d, select_amp=True))
            cache[p, d] = response
        return cache[p, d]

    def spectrum(a: np.ndarray) -> np.ndarray:
        f = np.fft.rfftfreq(8192, 1/48000)
        return np.asarray(20*np.log10(np.maximum(abs(np.fft.rfft(a, 8192)), 1e-8))[
            (f >= 80) & (f <= 14000)])

    records: list[dict[str, Any]] = []
    for pos, dist in ((POSITIONS, DISTANCES),
                      (tuple(np.linspace(0., 1., 11)), tuple(np.linspace(0., 1., 7))),
                      (tuple(np.linspace(0., 1., 21)), tuple(np.linspace(0., 1., 13)))):
        # Fixed evenly distributed midpoint samples, including both boundaries' neighborhoods.
        rows: list[dict[str, Any]] = []
        for u, v in ((.5, .5), (.5, 1.5), (1.5, .5), (1.5, 1.5),
                     (2.5, 2.5), (3.5, 1.5), (4.5, .5), (4.5, 2.5)):
            i = min(int(u/5*(len(pos)-1)), len(pos)-2)
            j = min(int(v/3*(len(dist)-1)), len(dist)-2)
            p, d = (pos[i]+pos[i+1])/2, (dist[j]+dist[j+1])/2
            true = spectrum(ir(p, d))
            errors = [float(np.mean(np.abs(true-spectrum(ir(a, b)))))
                      for a in (pos[i], pos[i+1]) for b in (dist[j], dist[j+1])]
            rows.append(dict(position=p, distance=d, corner_errors_db=errors,
                             nearest_grid_error_db=min(errors)))
        result: dict[str, Any] = dict(position_grid=pos, distance_grid=dist, rows=rows,
                      max_db=max(r["nearest_grid_error_db"] for r in rows))
        records.append(result)
        print("Grid", len(pos), len(dist), result["max_db"], flush=True)
        if result["max_db"] <= 1.:
            break
    (out/"grid.json").write_text(json.dumps(records, indent=2))
    slopes, hp, lp, eq = eq_measure(plugin)
    np.savez(out/"eq.npz", slopes=slopes, hp=hp, lp=lp)
    (out/"eq.json").write_text(json.dumps(eq, indent=2))
    print("EQ", eq, flush=True)
    family_rows: list[dict[str, Any]] = []
    for gain in (25., 55., 85.):
        audios = {}
        for family in FAMILIES:
            rig = SimpleNamespace(family=family, gain=gain, bass=50., treble=50.,
                                  comp=0., drive=0.)
            audio = host.render(di, rig)
            audios[family] = audio
            write(out/f"{family.replace(':', '-')}-{gain:.0f}.wav", audio)
        for a, b in (("cory:Funk", "cory:Clean"), ("cory:Snob", "cory:Snob+drive"),
                     ("tim:Cherubs I", "tim:Cherubs II"), ("tim:Roses", "tim:Cherubs I")):
            family_rows.append(dict(gain=gain, a=a, b=b, distance=score(audios[a], audios[b])))
        print("Families", family_rows[-4:], flush=True)
    (out/"families.json").write_text(json.dumps(family_rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("di", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.di, args.output)
