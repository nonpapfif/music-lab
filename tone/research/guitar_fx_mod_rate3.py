"""Final modulation-rate ablation: stereo phase and moving comb-filter cues."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from guitar_fx import SR, Audio, read_audio
from guitar_fx_detail import evaluate_detail
from research.guitar_fx_au_grid3 import read_grid, render_grid
from research.guitar_fx_round2_fit import domain_weights, solve
from research.guitar_fx_round3 import (
    baseline,
    score_numeric,
    validate_training_players,
    with_gain_probe,
)


def modulation_features(audio: Audio) -> tuple[np.ndarray, list[float]]:
    """Modulation spectra of cepstrum, inter-channel phase and instantaneous frequency."""
    n, hop = 2048, 240
    window = np.hanning(n)
    x = audio.mean(axis=0)
    if np.mean(x*x) < .01*np.mean(audio*audio):
        x = audio[0]
    stft = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, n)[::hop]*window)
    power = np.abs(stft)**2
    total = power.sum(axis=1)
    active = total > max(float(total.max())*.001, 1e-12)
    logp = np.log(np.maximum(power/np.maximum(total[:, None], 1e-12), 1e-9))
    cepstrum = np.fft.irfft(logp, n, axis=1)
    tracks: list[np.ndarray] = []
    for lo, hi in ((.5, 1.5), (1.5, 3), (3, 6), (6, 12), (12, 24)):
        cut = cepstrum[:, round(lo*SR/1000):round(hi*SR/1000)]
        # Follow a moving comb notch without depending on the level of the dry note.
        tracks.extend((np.max(abs(cut), axis=1), np.mean(cut**2, axis=1),
                       np.argmax(abs(cut), axis=1).astype(float)))
    # Local instantaneous spectral frequency, using phase rather than FFT-bin resolution.
    residual = np.angle(stft[1:]*stft[:-1].conj()
                        * np.exp(-2j*np.pi*np.arange(stft.shape[1])*hop/n))
    freq = np.fft.rfftfreq(n, 1/SR)
    for lo, hi in ((60, 300), (300, 600), (600, 1200), (1200, 2400), (2400, 6000)):
        mask = (freq >= lo) & (freq < hi)
        p = np.sqrt(power[1:, mask]*power[:-1, mask])
        weight = p/np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        phase = residual[:, mask]
        tracks.extend((np.r_[0., np.sum(weight*phase, axis=1)],
                       np.r_[0., np.sum(weight*abs(phase), axis=1)]))
    mono_tracks = len(tracks)
    if len(audio) == 2:
        st = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(
            audio, n, axis=1)[:, ::hop]*window, axis=2)
        side = abs(st[0]-st[1])**2
        mid = abs(st[0]+st[1])**2
        cross = st[0]*st[1].conj()
        for lo, hi in ((60, 300), (300, 600), (600, 1200), (1200, 2400), (2400, 6000)):
            mask = (freq >= lo) & (freq < hi)
            side_energy = side[:, mask].sum(axis=1)
            mid_energy = mid[:, mask].sum(axis=1)
            ratio = side_energy/np.maximum(side_energy+mid_energy, 1e-12)
            c = cross[:, mask].sum(axis=1)
            total_cross = abs(cross[:, mask]).sum(axis=1)
            tracks.extend((ratio, np.real(c)/np.maximum(total_cross, 1e-12),
                           np.imag(c)/np.maximum(total_cross, 1e-12)))
        corr = np.fft.irfft(cross/np.maximum(abs(cross), 1e-8), n, axis=1)
        radius = round(.015*SR)
        lag = np.c_[corr[:, -radius:], corr[:, :radius+1]]
        tracks.extend((lag.argmax(axis=1).astype(float)-radius, lag.max(axis=1)))
    else:
        tracks.extend(np.zeros(len(total)) for _ in range(17))

    grid = np.arange(len(total))
    rates = np.fft.rfftfreq(2048, hop/SR)
    band = (rates >= .3) & (rates <= 10)
    rates = rates[band]
    spectra = []
    result = []
    for track in tracks:
        z = np.interp(grid, grid[active], track[active])
        trend = grid-grid.mean()
        z = z-z.mean()-trend*(trend@z)/max(trend@trend, 1.)
        p = abs(np.fft.rfft(z*np.hanning(len(z)), 2048))[band]**2
        p /= max(float(p.sum()), 1e-12)
        spectra.append(p)
        result.extend([float(rates[p.argmax()]), float(p.max()), float(np.std(z))])
        for lo, hi in ((.3, .75), (.75, 1.25), (1.25, 2), (2, 3), (3, 5), (5, 10.1)):
            result.append(float(p[(rates >= lo) & (rates < hi)].sum()))
    spectra_array = np.asarray(spectra)
    direct = []
    for indices in (slice(0, 15), slice(15, mono_tracks), slice(mono_tracks, None),
                    slice(0, mono_tracks), slice(None)):
        pooled = spectra_array[indices].mean(axis=0)
        direct.append(float(rates[pooled.argmax()]))
        result.extend([direct[-1], float(pooled.max())])
        # Retain the detailed pooled power envelope instead of just a strongest peak.
        for lo in np.arange(.3, 10., .25):
            result.append(float(pooled[(rates >= lo) & (rates < lo+.25)].sum()))
    return np.asarray(result), direct


def collect(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for i, row in enumerate(rows):
        if "mod_rate_hz" not in row["truth"] or "error" in row:
            continue
        audio = read_audio(Path(row["path"]), row.get("start_s", 0), 4)
        x, direct = modulation_features(audio)
        result.append(dict(row, mod_features=x.tolist(), mod_direct=direct))
        if len(result)%100 == 0:
            print("modulation measurements", len(result), "/", i+1, flush=True)
    return result


def select(train: list[dict[str, Any]], tune: list[dict[str, Any]],
           v2: dict[str, Any], prior: dict[str, Any]
           ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    name = "mod_rate_hz"
    w = domain_weights(train)
    y = np.asarray([r["truth"][name] for r in train])
    old = [baseline(r, v2) for r in tune]
    v2_guess = np.asarray([p[name] for p in old])
    grid_guess = np.asarray([evaluate_detail(r["features"], r["extra"], r["measurements"],
                                             p, prior)[name]
                             for r, p in zip(tune, old, strict=True)])
    candidates: list[dict[str, Any]] = [
        {"method": "v2", "score": score_numeric(tune, name, v2_guess)},
        {"method": "grid", "score": score_numeric(tune, name, grid_guess)},
    ]
    records: list[tuple[float, dict[str, Any]]] = [
        (float(r["score"]), r) for r in candidates]
    for i in range(5):
        estimates = np.asarray([r["mod_direct"][i] for r in tune])
        head = {"method": "direct", "index": i}
        records.append((score_numeric(tune, name, estimates), head))
    for block in ("new", "combined"):
        def matrix(rows: list[dict[str, Any]], selected: str = block) -> np.ndarray:
            return np.asarray([r["mod_features"] if selected == "new" else
                               r["features"]+r["extra"]+r["mod_features"] for r in rows])

        a, b = matrix(train), matrix(tune)
        mu = np.average(a, axis=0, weights=w)
        sigma = np.maximum(np.sqrt(np.average((a-mu)**2, axis=0, weights=w)), .001)
        a, b = (np.clip((v-mu)/sigma, -8, 8) for v in (a, b))
        centers = a[np.random.default_rng(1932).choice(len(a), min(256, len(a)), replace=False)]
        for method, gamma in (("ridge", 0.), ("kernel", .25), ("kernel", 1.), ("kernel", 4.)):
            if method == "kernel":
                def kernel(v: np.ndarray, g: float = gamma,
                           c: np.ndarray = centers) -> np.ndarray:
                    return np.asarray(np.exp(-g*np.maximum(
                        (v**2).mean(axis=1)[:, None]+(c**2).mean(axis=1)[None, :]
                        -2*v@c.T/v.shape[1], 0)))
                za, zb = kernel(a), kernel(b)
            else:
                za, zb = a, b
            for reg in ((3., 30., 300.) if method == "ridge" else (.1, 1., 10.)):
                f, g = np.c_[np.ones(len(za)), za], np.c_[np.ones(len(zb)), zb]
                coef = solve(f, y, w, reg)
                guess = np.clip(g@coef, y.min(), y.max())
                head = {"method": method, "block": block, "mean": mu.tolist(),
                        "scale": sigma.tolist(), "weights": coef.tolist(),
                        "min": float(y.min()), "max": float(y.max()), "reg": reg}
                if method == "kernel":
                    head.update(gamma=gamma, centers=centers.tolist())
                records.append((score_numeric(tune, name, guess), head))
    best = min(records, key=lambda r: r[0])
    return best[1], [{"score": score, **{k: v for k, v in head.items() if k not in
                                       ("mean", "scale", "weights", "centers")}}
                     for score, head in records]


def main(root: Path, prior: Path) -> None:
    out = root/"mod-rate"
    out.mkdir(exist_ok=True)
    data = {}
    for split in ("train", "tune"):
        cache = out/f"{split}.json"
        if not cache.exists():
            rows = json.loads((root/f"features-{split}.json").read_text())
            rows.extend(read_grid(root/"au-grid", split))
            cache.write_text(json.dumps(collect(rows)))
        data[split] = json.loads(cache.read_text())
    validate_training_players(data["train"]+data["tune"])
    v2 = with_gain_probe(json.loads((prior/"round2/models/selected-model.json").read_text()))
    grid = json.loads((root/"au-grid/detail-model.json").read_text())
    model, trials = select(data["train"], data["tune"], v2, grid)
    (out/"model.json").write_text(json.dumps(model))
    (out/"tuning-trials.json").write_text(json.dumps(trials, indent=2))
    print("selected", {k: v for k, v in model.items() if k not in
                       ("mean", "scale", "weights", "centers")}, flush=True)


def rate_prediction(row: dict[str, Any], model: dict[str, Any], fallback: float) -> float:
    method = model["method"]
    if method in {"v2", "grid"}:
        return fallback
    if method == "direct":
        return float(row["mod_direct"][model["index"]])
    raw = np.asarray(row["mod_features"] if model["block"] == "new" else
                     row["features"]+row["extra"]+row["mod_features"])
    z = np.clip((raw-model["mean"])/model["scale"], -8, 8)
    if method == "kernel":
        centers = np.asarray(model["centers"])
        z = np.exp(-np.mean((centers-z)**2, axis=1)*model["gamma"])
    return float(np.clip(np.r_[1., z]@np.asarray(model["weights"]),
                         model["min"], model["max"]))


def score_rate(rows: list[dict[str, Any]], v2: dict[str, Any], grid: dict[str, Any],
               rate: dict[str, Any], output: Path) -> None:
    labeled = [r for r in rows if "mod_rate_hz" in r["truth"]]
    measured = collect(labeled)
    items = []
    for row in measured:
        old = baseline(row, v2)
        updated = evaluate_detail(row["features"], row["extra"], row["measurements"], old, grid)
        value = rate_prediction(row, rate, updated["mod_rate_hz"])
        items.append({"id": row["id"], "domain": row["domain"], "source": row["source"],
                      "path": row["path"], "start_s": row.get("start_s", 0),
                      "truth": row["truth"]["mod_rate_hz"],
                      "v2": old["mod_rate_hz"], "grid": updated["mod_rate_hz"], "rate": value,
                      "v2_active": old["presence_modulation"] == "on",
                      "grid_active": updated["presence_modulation"] == "on"})
    result: dict[str, Any] = {}
    for domain in sorted({r["domain"] for r in labeled}):
        domain_items = [r for r in items if r["domain"] == domain]
        total = sum(r["domain"] == domain for r in labeled)
        result[domain] = {}
        for name in ("v2", "grid", "rate"):
            errors = np.asarray([abs(r[name]-r["truth"]) for r in domain_items])
            active = np.asarray([r["v2_active" if name == "v2" else "grid_active"]
                                 for r in domain_items])
            result[domain][name] = {"n": total, "n_predicted": len(errors),
                                    "mae": float(errors.mean()), "sd": float(errors.std()),
                                    "within_0_5_hz": float(np.sum(errors <= .5))/total,
                                    "joint": float(np.sum((errors <= .5) & active))/total}
    output.with_suffix(".json").write_text(json.dumps(result, indent=2))
    output.with_name(output.name+"-items.json").write_text(json.dumps(items, indent=2))


def test(root: Path, prior: Path) -> None:
    from research.guitar_fx_real_evaluate import real_row
    from research.guitar_fx_round3 import measure

    out = root/"mod-rate"
    selected = json.loads((out/"model.json").read_text())
    if selected["method"] in {"v2", "grid"}:
        raise ValueError("No new rate head selected")
    v2 = with_gain_probe(json.loads((prior/"round2/models/selected-model.json").read_text()))
    grid = json.loads((root/"au-grid/detail-model.json").read_text())
    fresh = out/"fresh"
    render_grid(fresh, prior, "test", "Cory Wong", seed_offset=410000)
    rows = [row for file in sorted((fresh/"renders").glob("*.json"))
            for row in json.loads(file.read_text())["rows"]]
    score_rate(rows, v2, grid, selected, out/"fresh-rate-test")
    repeat = json.loads((root/"features-test.json").read_text())
    repeat.extend(read_grid(root/"au-grid", "test"))
    for domain, folder in (("egfx", root/"data/egfx/official"),
                           ("idmt", root/"data/idmt/sample")):
        for item in json.loads((folder/"manifest.json").read_text()):
            row = real_row(item, domain)
            if "mod_rate_hz" in row["truth"]:
                repeat.append(measure(row))
    score_rate(repeat, v2, grid, selected, out/"repeat-rate-test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        test(args.root, args.prior)
    else:
        main(args.root, args.prior)
