from pathlib import Path

import soundfile as sf

from improv.theory import (
    BASS,
    block_path,
    boxes,
    chord_scale,
    detours,
    fill,
    grips,
    need,
    place,
    positions,
    walk,
)


def bar_time(anchors: list[list[float]], bar: float) -> float:
    pts = sorted(anchors)
    i = min(max(sum(x <= bar for x, _ in pts) - 1, 0), len(pts) - 2)
    (x0, y0), (x1, y1) = pts[i], pts[i + 1]
    return y0 + (bar - x0) * (y1 - y0) / (x1 - x0)


def backing(paths: dict[str, Path], out: Path, skip: str = "guitar") -> None:
    reads = [sf.read(p) for name, p in paths.items() if name != skip]
    subtype = "DOUBLE" if out.suffix == ".wav" else "PCM_24"
    sf.write(out, sum(d for d, _ in reads), reads[0][1], subtype=subtype)


def build(chart: dict, anchors: list, home: int = 4) -> dict:
    bars, entries = chart["bars"], []
    starts = [bar_time(anchors, n) for n in range(1, len(bars) + 2)]
    for bar, a, b in zip(bars, starts, starts[1:]):
        spb = (b - a) / chart["meter"]
        entries += [
            (s, bar["key"], a + (n - 1) * spb, spb, bar["section"]) for s, n in bar["chords"]
        ]
    path = block_path(entries[0][1], home, [e[0] for e in entries])
    bpath = block_path(entries[0][1], home, [e[0] for e in entries], open=BASS)
    chords, last = [], dict.fromkeys((1, 2, 3, 4), 0)
    for i, ((symbol, key, start, spb, sec), nxt) in enumerate(zip(entries, [*entries[1:], None])):
        end = nxt[2] if nxt else starts[-1]
        frets = [f for _, f in boxes(entries[0][1])[path[i]]]
        beats, tgt = (end - start) / spb, nxt[0] if nxt else symbol
        opts = detours(symbol, nxt[0], beats, spb, key) if nxt else []
        bf = [f for _, f in boxes(entries[0][1], open=BASS)[bpath[i]]]
        win, walks = (min(bf), max(bf)), {}
        for n in last:
            walks[n] = place(walk(symbol, tgt, beats, n, key), win, last[n])
            last[n] = BASS[walks[n][-1][0]] + walks[n][-1][1]
        ends = nxt is None or nxt[4] != sec
        tail = place(fill(symbol, tgt, key, 0), win, last[1]) if ends and beats >= 2 else None
        row = {
            "symbol": symbol,
            "start": start,
            "key": key,
            "end": end,
            "landing": need(nxt[0]).third if nxt else None,
            "scale": sorted(chord_scale(key, symbol)),
            "box": path[i],
            "tones": positions(need(symbol).pcs, min(frets), max(frets)),
            "grips": [{"family": f, "frets": list(g)} for f, g in grips(symbol, key)],
            "detours": {n: [d._asdict() for d in opts if d.level == n] for n in (1, 2, 3, 4)},
            "bass": {
                "box": bpath[i],
                "tones": positions(need(symbol).pcs, *win, open=BASS),
                "walk": walks,
                "fill": tail,
            },
        }
        chords.append(row)
    key = entries[0][1]
    alt = {x for c in chords for v in c["detours"].values() for d in v for x, _ in d["chords"]}
    bank = {x: [{"family": f, "frets": list(g)} for f, g in grips(x, key)] for x in sorted(alt)}
    bars_out = [{**b, "start": s} for b, s in zip(bars, starts)]
    return {"bars": bars_out, "chords": chords, "grip_bank": bank}
