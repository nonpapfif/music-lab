import numpy as np
from scipy import ndimage, signal

from improv.theory import need

RATE = 400


def onsets(x: np.ndarray, sr: int) -> tuple[dict[str, np.ndarray], float]:
    hop, out = sr // RATE, {}
    filters = {
        "kick": signal.butter(4, 120, "lowpass", fs=sr, output="sos"),
        "snare": signal.butter(4, (180, 2500), "bandpass", fs=sr, output="sos"),
    }
    for name, sos in filters.items():
        env = np.abs(signal.sosfiltfilt(sos, x))
        env = env[: len(x) // hop * hop].reshape(-1, hop).mean(1)
        env = ndimage.gaussian_filter1d(np.log1p(env / (env.max() * 0.01)), 2)
        out[name] = ndimage.gaussian_filter1d(np.maximum(np.diff(env, prepend=env[0]), 0), 3)
    return out, sr / hop


def at(o: np.ndarray, fr: float, t: np.ndarray) -> np.ndarray:
    return np.interp(t * fr - 0.5, np.arange(len(o)), o, left=0, right=0)


def shift(o: np.ndarray, fr: float, period: float, origin: float, n: int) -> tuple[float, ...]:
    offsets = np.linspace(-period / 2, period / 2, 200, endpoint=False)
    score = at(o, fr, origin + period * np.arange(n) + offsets[:, None]).sum(1)
    return offsets[np.argmax(score)], score.max() / (score.mean() or 1), score.max()


def local(o: np.ndarray, fr: float, period: float, origin: float, n: int) -> tuple[float, ...]:
    fits = [(*shift(o, fr, period * s, origin, n), s) for s in np.linspace(0.98, 1.02, 41)]
    return max(fits, key=lambda f: f[2])


def chroma(x: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    f, _, z = signal.stft(x, sr, nperseg=16384, noverlap=8192)
    keep = (f >= 30) & (f <= 400)
    pcs = np.round(12 * np.log2(f[keep] / 440) + 69).astype(int) % 12
    return np.eye(12)[pcs].T @ np.abs(z[keep]), sr / 8192


def sync(
    drums: np.ndarray,
    mix: np.ndarray,
    sr: int,
    chart: dict,
    length: float | None = None,
    bass: np.ndarray | None = None,
) -> tuple[list, dict]:
    bars, meter = chart["bars"], chart["meter"]
    env, fr = onsets(drums.mean(1) if drums.ndim > 1 else drums, sr)
    o = env["kick"] + env["snare"]
    end = len(o) / fr
    t = (np.arange(len(o)) + 0.5) / fr
    periods = 60 / chart["tempo"] * np.linspace(0.98, 1.02, 401)
    period = periods[np.argmax([abs(o @ np.exp(-2j * np.pi * t / p)) for p in periods])]
    phase = shift(o, fr, period, 0, int(end / period))[0] % period
    grid = phase + period * np.arange(int((end - phase) / period))
    wide = {k: ndimage.maximum_filter1d(v, int(0.2 * fr)) for k, v in env.items()}
    kick, snare = (at(wide[k], fr, grid) for k in ("kick", "snare"))
    beats = np.concatenate([[0], np.cumsum([b.get("meter", meter) for b in bars])])

    def lead(k0: int) -> float:
        at_bars = beats[:-1] + k0
        at_bars = at_bars[at_bars < len(grid)]
        return kick[at_bars].mean() / kick.mean() - snare[at_bars].mean() / snare.mean()

    loud = np.abs(mix).max(1) if mix.ndim > 1 else np.abs(mix)
    heard = np.flatnonzero(loud > loud.max() * 0.01)
    first, last = heard[0] / sr, (heard[-1] + 1) / sr
    last = min(last, first + length) if length else last
    bar = meter * period

    def fit(k0: int) -> float:
        cands = (phase + k0 * period) % bar + bar * np.arange(-1, int(end / bar) + 1)
        cands = cands[cands >= first - bar]
        miss = cands + beats[-1] * period - last
        return cands[np.argmin(np.where(miss > 0, 3 * miss, -miss))]

    down, match = max(range(meter), key=lead), None
    if bass is not None:
        cr, cfr = chroma(bass.mean(1) if bass.ndim > 1 else bass, sr)
        total = np.concatenate([np.zeros((12, 1)), np.cumsum(cr, 1)], 1)
        spans = []
        for i, b in enumerate(bars):
            marks = [c[1] - 1 for c in b["chords"]] + [b.get("meter", meter)]
            spans += [
                (beats[i] + m0, beats[i] + m1, need(c[0]).bass)
                for c, m0, m1 in zip(b["chords"], marks, marks[1:])
                if c[0] != "N.C."
            ]

        floor = 0.1 * cr.sum(0).max()

        def agree(k0: int) -> float:
            st = fit(k0)
            hits = []
            for m0, m1, pc in spans:
                i0, i1 = (np.clip(round((st + m * period) * cfr), 0, cr.shape[1]) for m in (m0, m1))
                got = total[:, i1] - total[:, i0]
                hits.append(i1 > i0 and got.sum() > floor * (i1 - i0) and np.argmax(got) == pc)
            return float(np.mean(hits))

        scores = [agree(k) for k in range(meter)]
        top = max(scores)
        if sum(abs(x - top) < 1e-9 for x in scores) == 1:
            down = scores.index(top)
        match = round(scores[down], 3)
    start = fit(down)
    starts = start + beats * period
    windows = []
    for t0 in np.arange(start, starts[-1], 15.0):
        k = np.ceil((t0 - start) / period)
        d, c, _ = shift(o, fr, period, start + k * period, int(min(15, starts[-1] - t0) / period))
        windows.append({"t": round(t0, 2), "residual_ms": round(d * 1000, 1) if c > 1.3 else None})
    drift = any(w["residual_ms"] and abs(w["residual_ms"]) > 40 for w in windows)
    anchors = {1: starts[0], len(bars) + 1: starts[-1]}
    if any("meter" in b for b in bars):
        anchors |= {n + 1: s for n, s in enumerate(starts)}
    if drift:
        runs = [i for i, b in enumerate(bars) if i == 0 or b["section"] != bars[i - 1]["section"]]
        for i0, i1 in zip(runs, [*runs[1:], len(bars)]):
            n = int(beats[i1] - beats[i0])
            d, c, _, scale = local(o, fr, period, starts[i0], n)
            if c > 1.3 and abs(d) < 0.1 and starts[i1] - starts[i0] >= 4:
                anchors[i0 + 1] = starts[i0] + d
                if i1 == len(bars):
                    anchors[i1 + 1] = starts[i0] + d + n * period * scale
    report = {
        "chart_tempo": chart["tempo"],
        "tempo": round(60 / period, 3),
        "phase": round(phase, 4),
        "downbeat_position": down + 1,
        "bar1": round(start, 4),
        "bass_match": match,
        "windows": windows,
        "section_anchors": drift,
        "chart_length": round(beats[-1] * period, 2),
        "audio_first_sound": round(first, 2),
        "audio_last_sound": round(last, 2),
        "reference_length": length,
    }
    return [[n, round(float(s), 4)] for n, s in sorted(anchors.items())], report
