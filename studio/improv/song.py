import hashlib
import json
import math
import os
import re
from itertools import accumulate, pairwise
from pathlib import Path
from typing import Any

import soundfile as sf

from improv.played import voicing
from improv.tabmap import atex, licks, order_of
from improv.theory import (
    BASS,
    block_path,
    boxes,
    chord_scale,
    detours,
    fill,
    grip_rows,
    group,
    need,
    place,
    played_rows,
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
    if out.suffix == ".flac":
        seekable(out)


def crc8(data: bytes) -> int:
    c = 0
    for x in data:
        c ^= x
        for _ in range(8):
            c = (c << 1 ^ 7 if c & 128 else c << 1) & 255
    return c


def seekable(path: Path, every: float = 0.5) -> None:
    data, i, blocks = path.read_bytes(), 4, []
    while True:
        last, kind, size = data[i] >> 7, data[i] & 127, int.from_bytes(data[i + 1 : i + 4])
        blocks.append((kind, data[i + 4 : i + 4 + size]))
        i += 4 + size
        if last:
            break
    info = blocks[0][1]
    nominal, rate = int.from_bytes(info[:2]), int.from_bytes(info[10:13]) >> 4
    points, want, at = [], 0, 0
    for m in re.finditer(rb"\xff[\xf8\xf9]", data[i:]):
        h = data[i + m.start() : i + m.start() + 16]
        n = 1 if h[4:5] < b"\x80" else next((k for k in range(2, 8) if not h[4] << k & 128), 0)
        if len(h) < 16 or not h[2] >> 4 or not n or 128 <= h[4] < 192:
            continue
        code = h[2] >> 4
        num = h[4] & (127 if n == 1 else 255 >> n + 1)
        for x in h[5 : 4 + n]:
            num = num << 6 | x & 63
        j, size = 4 + n, 192 if code == 1 else 576 << code - 2 if code < 8 else 256 << code - 8
        if code in (6, 7):
            size, j = int.from_bytes(h[j : j + code - 5]) + 1, j + code - 5
        j += {12: 1, 13: 2, 14: 2}.get(h[2] & 15, 0)
        sample = num * nominal if h[1] == 0xF8 else num
        if sample != at or crc8(h[:j]) != h[j]:
            continue
        if sample >= want:
            points.append(sample.to_bytes(8) + m.start().to_bytes(8) + size.to_bytes(2))
            want = sample + int(every * rate)
        at = sample + size
    blocks = [blocks[0], (3, b"".join(points))] + [b for b in blocks[1:] if b[0] != 3]
    head = b"".join(
        bytes([k | (n == len(blocks) - 1) << 7]) + len(d).to_bytes(3) + d
        for n, (k, d) in enumerate(blocks)
    )
    tmp = path.with_name(f".{os.getpid()}-{path.name}")
    tmp.write_bytes(b"fLaC" + head + data[i:])
    os.replace(tmp, path)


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


def saved(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def motifs(melody: list, starts: list[float], meters: list[int]) -> list[dict]:
    out = []
    for i, (a, b, m) in enumerate(zip(starts, starts[1:], meters)):
        step = (b - a) / (m * 4)
        got: dict[int, tuple[int, float]] = {}
        for pitch, s, e in melody:
            if a - step / 2 <= s < b - step / 2:
                got.setdefault(min(max(round((s - a) / step), 0), m * 4 - 1), (pitch, e - s))
        if len(got) >= 3:
            on = sorted(got)
            pitches = [got[k][0] for k in on]
            out.append(
                {
                    "bar": i,
                    "on": on,
                    "len": [max(1, round(got[k][1] / step)) for k in on],
                    "iv": [y - x for x, y in pairwise(pitches)],
                }
            )
    return out


def build(
    chart: dict,
    anchors: list,
    home: int = 4,
    notes: dict | None = None,
    melody: list | None = None,
) -> dict:
    bars, entries = chart["bars"], []
    cum = [0, *accumulate(b.get("meter", chart["meter"]) for b in bars)]

    def beat(n: float) -> float:
        k = math.floor(n) - 1
        j = min(max(k, 0), len(cum) - 1)
        size = bars[k].get("meter", chart["meter"]) if 0 <= k < len(bars) else chart["meter"]
        return cum[j] + (k - j) * chart["meter"] + (n - k - 1) * size

    pts = [[beat(n), t] for n, t in anchors]
    starts = [bar_time(pts, beat(n)) for n in range(1, len(bars) + 2)]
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
            "grips": grip_rows(symbol, key),
            "detours": {n: [d._asdict() for d in opts if d.level == n] for n in (1, 2, 3, 4)},
            "bass": {
                "box": bpath[i],
                "tones": positions(need(symbol).pcs, *win, open=BASS),
                "walk": walks,
                "fill": tail,
            },
        }
        if notes is not None:
            row["played"] = voicing(notes, start, end)
            row["grips"] += played_rows(symbol, row["played"])
        chords.append(row)
    key = entries[0][1]
    alt = {x for c in chords for v in c["detours"].values() for d in v for x, _ in d["chords"]}
    bank = {x: grip_rows(x, key) for x in sorted(alt)}
    bars_out = [{**b, "start": s} for b, s in zip(bars, starts)]
    groups = {str(n): grouped(bars, chords, starts, n, chart["meter"]) for n in (0.5, 1, 2, 4)}
    result = {
        "bars": bars_out,
        "chords": chords,
        "grip_bank": bank,
        "groups": groups,
        "meter": chart["meter"],
    }
    if melody is not None:
        meters = [b.get("meter", chart["meter"]) for b in bars]
        result["motifs"] = motifs(melody, starts, meters)
    return result


def write_map(chart: Path, anchors: list, out: Path, home: int = 4) -> None:
    raw = chart.read_bytes()
    source = {"path": str(chart), "sha256": hashlib.sha256(raw).hexdigest()}
    notes, melody = saved(out / "notes.json"), saved(out / "melody.json")
    extra = {"source": source, "anchors": anchors, "home": home}
    data = json.loads(raw)
    result = build(data, anchors, home, notes, melody) | extra
    out.mkdir(parents=True, exist_ok=True)
    tab = saved(chart.parent / "tab.json")
    if tab and len(order_of(tab)) == len(data["bars"]):
        (out / "score.atex").write_text(atex(tab))
        result["licks"] = licks(tab)
    elif tab:
        (out / "score.atex").unlink(missing_ok=True)
        print(
            f"warning: tab.json order and chart bar counts differ, no score for {out}", flush=True
        )
    (out / "map.json").write_text(json.dumps(result | {"status": "unconfirmed"}, indent=2))
