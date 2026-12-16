import numpy as np
from scipy import signal

from acoustic.clock_features import RATE
from acoustic.live_onsets import robust_grid
from improv.sync import chroma
from improv.theory import need


def repair(beats: np.ndarray) -> tuple[np.ndarray, list]:
    gaps = np.diff(beats)
    med = np.array([np.median(gaps[max(0, i - 8) : i + 9]) for i in range(len(gaps))])
    bad = abs(gaps / med - 1) > 0.25
    out, fixed, i = [beats[0]], [], 0
    while i < len(gaps):
        j = i
        while bad[i] and j + 1 < len(gaps) and bad[j + 1]:
            j += 1
        a, b = beats[i], beats[j + 1]
        if bad[i]:
            n = max(1, round((b - a) / med[i]))
            out += np.linspace(a, b, n + 1)[1:].tolist()
            fixed.append([round(float(a), 4), round(float(b), 4), j - i + 2, n + 1])
        else:
            out.append(b)
        i = j + 1
    return np.array(out), fixed


def live(mix: np.ndarray, bass: np.ndarray, sr: int, chart: dict) -> tuple[list, dict]:
    bars, meter = chart["bars"], chart["meter"]
    mono = mix.mean(1) if mix.ndim > 1 else mix
    grid = robust_grid(signal.resample_poly(mono.astype(np.float64), RATE, sr), meter)
    if grid is None:
        raise SystemExit("live: no beat grid")
    beats, fixed = repair(np.array([*grid[4]["observed_pickup_beats"], *grid[1]]))
    gap, idx = float(np.median(np.diff(beats))), np.arange(len(beats))

    def at(k: float) -> float:
        return float(np.interp(k, idx, beats) + min(k, 0) * gap + max(k - idx[-1], 0) * gap)

    cr, cfr = chroma(bass.mean(1) if bass.ndim > 1 else bass, sr)
    total = np.concatenate([np.zeros((12, 1)), np.cumsum(cr, 1)], 1)
    floor = 0.1 * cr.sum(0).max()
    spans, starts = [], [0]
    for i, b in enumerate(bars):
        marks = [c[1] - 1 for c in b["chords"]] + [b.get("meter", meter)]
        spans += [
            (i, starts[i] + m0, starts[i] + m1, need(c[0]).bass)
            for c, m0, m1 in zip(b["chords"], marks, marks[1:])
            if c[0] != "N.C."
        ]
        starts.append(starts[i] + b.get("meter", meter))

    def agree(k: int, sel: list, origin: int) -> float:
        hits = []
        for _, m0, m1, pc in sel:
            i0, i1 = (
                int(np.clip(round(at(k + m - origin) * cfr), 0, cr.shape[1])) for m in (m0, m1)
            )
            got = total[:, i1] - total[:, i0]
            hits.append(i1 > i0 and got.sum() > floor * (i1 - i0) and np.argmax(got) == pc)
        return float(np.mean(hits)) if hits else 0.0

    k = k0 = max(range(4 * meter), key=lambda n: agree(n, spans, 0))
    runs = [i for i, b in enumerate(bars) if i == 0 or b["section"] != bars[i - 1]["section"]]
    anchors, sections = [], []
    for i0, i1 in zip(runs, [*runs[1:], len(bars)]):
        sel = [s for s in spans if i0 <= s[0] < i1]
        base = k
        d = max(
            range(-(meter // 2), meter - meter // 2),
            key=lambda d: (agree(base + d, sel, starts[i0]), -abs(d)),
        )
        k += d
        match = round(agree(k, sel, starts[i0]), 3)
        sections.append({"section": bars[i0]["section"], "bar": i0 + 1, "offset": d})
        sections[-1]["bass_match"] = match
        for i in range(i0, i1):
            anchors.append([i + 1, round(at(k), 4)])
            k += bars[i].get("meter", meter)
    anchors.append([len(bars) + 1, round(at(k), 4)])
    report = {
        "chart_tempo": chart["tempo"],
        "tempo": round(60 / gap, 3),
        "bar1": anchors[0][1],
        "bass_match": round(agree(k0, spans, 0), 3),
        "method": "live",
        "beats": len(beats),
        "first_beat": k0,
        "sections": sections,
        "repaired": fixed,
    }
    return anchors, report
