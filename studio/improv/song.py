import hashlib
import json
from itertools import pairwise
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
    group,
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


def grouped(
    bars: list[dict], chords: list[dict], starts: list[float], size: float, beats: int
) -> list[dict]:
    spans, i, sec = [], 0, [(b["section"], b.get("pass")) for b in bars]
    while i < len(bars):
        j = i + 1
        while j < min(i + max(1, int(size)), len(bars)) and sec[j] == sec[i]:
            j += 1
        cut = (
            [starts[i], (starts[i] + starts[j]) / 2, starts[j]]
            if size < 1
            else [starts[i], starts[j]]
        )
        spans += [(a, b, i, j) for a, b in pairwise(cut)]
        i = j
    out = []
    for t0, t1, i, j in spans:
        spb = (starts[j] - starts[i]) / sum(b.get("meter", beats) for b in bars[i:j])
        inside = [c for c in chords if c["end"] > t0 + 1e-6 and c["start"] < t1 - 1e-6]
        pairs = [(c["symbol"], (min(c["end"], t1) - max(c["start"], t0)) / spb) for c in inside]
        after = next((c["symbol"] for c in chords if c["start"] >= t1 - 1e-6), None)
        found = group(pairs, bars[i]["key"], after)
        line = [[p, t0 + o * spb] for p, o in found.pop("line")]
        out.append(
            {"start": t0, "end": t1, "bars": [bars[i]["m"], bars[j - 1]["m"]]}
            | found
            | {"line": line}
        )
    return out


def build(chart: dict, anchors: list, home: int = 4) -> dict:
    bars, entries = chart["bars"], []
    starts = [bar_time(anchors, n) for n in range(1, len(bars) + 2)]
    for bar, a, b in zip(bars, starts, starts[1:]):
        spb = (b - a) / bar.get("meter", chart["meter"])
        entries += [
            (s, bar["key"], a + (n - 1) * spb, spb, bar["section"]) for s, n in bar["chords"]
        ]
    path = block_path(entries[0][1], home, [e[0] for e in entries])
    bpath = block_path(entries[0][1], home, [e[0] for e in entries], open=BASS)
    chords, last = [], dict.fromkeys((1, 2, 3, 4), 0)
    names = [e[0] for e in entries]
    for i, ((symbol, key, start, spb, sec), nxt) in enumerate(zip(entries, [*entries[1:], None])):
        end = nxt[2] if nxt else starts[-1]
        to = next((x for x in names[i + 1 :] if x != "N.C."), None)
        row = {"symbol": symbol, "start": start, "key": key, "end": end}
        row["landing"] = need(to).third if to else None
        if symbol == "N.C.":
            blank: dict[int, list] = {n: [] for n in (1, 2, 3, 4)}
            bass = {"box": bpath[i], "tones": [], "walk": blank, "fill": None}
            row |= {"scale": [], "box": path[i], "tones": [], "grips": [], "detours": blank}
            chords.append(row | {"bass": bass})
            continue
        frets = [f for _, f in boxes(entries[0][1])[path[i]]]
        beats, tgt = (end - start) / spb, to or symbol
        opts = detours(symbol, to, beats, spb, key) if to else []
        bf = [f for _, f in boxes(entries[0][1], open=BASS)[bpath[i]]]
        win, walks = (min(bf), max(bf)), {}
        for n in last:
            walks[n] = place(walk(symbol, tgt, beats, n, key), win, last[n])
            last[n] = BASS[walks[n][-1][0]] + walks[n][-1][1]
        ends = nxt is None or nxt[4] != sec
        tail = place(fill(symbol, tgt, key, 0), win, last[1]) if ends and beats >= 2 else None
        row |= {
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
    groups = {str(n): grouped(bars, chords, starts, n, chart["meter"]) for n in (0.5, 1, 2, 4)}
    return {"bars": bars_out, "chords": chords, "grip_bank": bank, "groups": groups}


def write_map(chart: Path, anchors: list, out: Path, home: int = 4) -> None:
    raw = chart.read_bytes()
    source = {"path": str(chart), "sha256": hashlib.sha256(raw).hexdigest()}
    result = build(json.loads(raw), anchors, home) | {"source": source, "anchors": anchors}
    out.mkdir(parents=True, exist_ok=True)
    (out / "map.json").write_text(json.dumps(result | {"status": "unconfirmed"}, indent=2))
