from __future__ import annotations

import ctypes
import hashlib
import json
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple

import pypdfium2 as pdfium
from pypdfium2 import raw

from improv.tabmap import unroll

MAC = {ord(bytes([b]).decode("mac_roman")): b for b in range(256)}
HEADS = {0xCF: "f", 0xFA: "h", 0x77: "w", 0xC0: "x", 0xF3: "s", 0x7C: "d", 0xE2: "n"}
RESTS = {0xD5: 1.0, 0xB7: 0.0, 0xEE: 2.0, 0xCE: 1.0, 0xE4: 0.5, 0xC5: 0.25, 0xA8: 0.125}
FLAGS = {0x6A: 1, 0x4A: 1, 0x72: 2, 0x52: 2}
ACCS = {0x62: -1, 0x23: 1, 0x6E: 0}
CLEFS = {0x26: 30, 0x3F: 18}
LETTER = [0, 2, 4, 5, 7, 9, 11]
SHARPS = [3, 0, 4, 1, 5, 2, 6]
BASS = [48, 43, 38, 33, 28, 23]
GUITAR = [64, 59, 55, 50, 45, 40, 35]
SHARP_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLAT_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
REACH = 9.0
NICE = (0.75, 1.5, 3.0, 6.0)
Box = tuple[float, float, float, float]


class Glyph(NamedTuple):
    code: int | str
    font: str
    x: float
    y: float
    w: float
    h: float


class Shape(NamedTuple):
    x0: float
    y0: float
    x1: float
    y1: float
    fill: bool = False
    boxes: tuple[Box, ...] = ()


class Run(NamedTuple):
    x0: float
    x1: float
    y: float
    text: str
    h: float


class Staff(NamedTuple):
    ys: tuple[float, ...]
    x0: float
    x1: float

    @property
    def sp(self) -> float:
        return (self.ys[-1] - self.ys[0]) / (len(self.ys) - 1)

    @property
    def tab(self) -> bool:
        return len(self.ys) != 5 or self.sp > 5.0


class Page(NamedTuple):
    gl: list[Glyph]
    sh: list[Shape]
    stems: list[Shape]
    beams: list[Box]
    dots: list[Glyph]
    hw: float


@dataclass
class Part:
    label: str
    notation: Staff
    tab: Staff
    tuning: list[int]
    clef: int
    band: tuple[float, float]
    dh: float
    name: str = ""


@dataclass
class System:
    y0: float
    y1: float
    staves: list[Staff]
    parts: list[Part] = field(default_factory=list)

    @property
    def top(self) -> float:
        return self.staves[0].ys[0]

    @property
    def ref(self) -> Staff:
        return self.parts[0].tab if self.parts else self.staves[0]


def char(g: Glyph) -> str:
    return chr(g.code) if isinstance(g.code, int) else g.code


def inside(g: Glyph, x0: float, x1: float, y0: float, y1: float) -> bool:
    return x0 <= g.x < x1 and y0 <= g.y <= y1


def runs(gl: list[Glyph], gap: float = 1.6, dy: float = 1.2, cap: int = 99) -> list[Run]:
    rows: list[list[Glyph]] = []
    for g in sorted(gl, key=lambda g: g.x):
        for r in rows:
            near = -1 <= (g.x - g.w / 2) - (r[-1].x + r[-1].w / 2) <= gap
            if len(r) < cap and abs(r[-1].y - g.y) < dy and near:
                r.append(g)
                break
        else:
            rows.append([g])
    return [
        Run(
            r[0].x - r[0].w / 2,
            r[-1].x + r[-1].w / 2,
            statistics.mean(g.y for g in r),
            "".join(map(char, r)),
            max(g.h for g in r),
        )
        for r in rows
    ]


def glyphs(page: Any) -> list[Glyph]:
    tp, height, out = page.get_textpage(), page.get_height(), []
    for i in range(tp.count_chars()):
        cp = raw.FPDFText_GetUnicode(tp.raw, i)
        left, bottom, right, top = tp.get_charbox(i)
        if cp < 0x21 or right <= left:
            continue
        n = raw.FPDFText_GetFontInfo(tp.raw, i, None, 0, ctypes.byref(ctypes.c_int()))
        buf = ctypes.create_string_buffer(n)
        raw.FPDFText_GetFontInfo(tp.raw, i, buf, n, ctypes.byref(ctypes.c_int()))
        font = buf.value.decode(errors="replace").split("+")[-1]
        code: int | str = chr(cp)
        if "Maestro" in font:
            code = cp & 0xFF if cp >= 0xF000 else MAC.get(cp, -1)
            if code in (0x20, 0xCA, -1):
                continue
        w, h = right - left, top - bottom
        out.append(Glyph(code, font, left + w / 2, height - top + h / 2, w, h))
    return out


def shapes(page: Any) -> list[Shape]:
    height, out = page.get_height(), []
    for obj in page.get_objects(max_depth=10):
        if obj.type != raw.FPDF_PAGEOBJ_PATH:
            continue
        left, bottom, right, top = obj.get_bounds()
        fill, stroke = ctypes.c_int(), ctypes.c_int()
        raw.FPDFPath_GetDrawMode(obj.raw, ctypes.byref(fill), ctypes.byref(stroke))
        subs: list[list[tuple[float, float]]] = []
        m, count = raw.FS_MATRIX(), raw.FPDFPath_CountSegments(obj.raw)
        raw.FPDFPageObj_GetMatrix(obj.raw, m)
        for k in range(count if fill.value and count <= 24 else 0):
            seg = raw.FPDFPath_GetPathSegment(obj.raw, k)
            kind = raw.FPDFPathSegment_GetType(seg)
            x, y = ctypes.c_float(), ctypes.c_float()
            raw.FPDFPathSegment_GetPoint(seg, x, y)
            if kind == 1:
                subs = []
                break
            subs += [[]] * (kind == 2)
            subs[-1].append(
                (
                    m.a * x.value + m.c * y.value + m.e,
                    height - (m.b * x.value + m.d * y.value + m.f),
                )
            )
        boxes = tuple(
            (min(p[0] for p in s), min(p[1] for p in s), max(p[0] for p in s), max(p[1] for p in s))
            for s in subs
        )
        out.append(Shape(left, height - top, right, height - bottom, bool(fill.value), boxes))
    return out


def page_of(gl: list[Glyph], sh: list[Shape]) -> Page:
    widths = [g.w for g in gl if g.code == 0xCF]
    stems = [s for s in sh if s.x1 - s.x0 < 2.2 and 5 < s.y1 - s.y0 < 60]
    beams = [b for s in sh for b in s.boxes if b[2] - b[0] > 2.5 and b[3] - b[1] < 12]
    dots = [g for g in gl if g.code == 0x2E and g.w < 2.5]
    return Page(gl, sh, stems, beams, dots, statistics.median(widths) if widths else 5.3)


def staves(sh: list[Shape]) -> list[Staff]:
    rules = sorted(
        {
            (round((s.y0 + s.y1) / 2, 1), s.x0, s.x1)
            for s in sh
            if s.x1 - s.x0 > 100 and s.y1 - s.y0 < 1.5
        }
    )
    groups: list[list[tuple[float, float, float]]] = []
    for line in rules:
        cur = groups[-1] if groups else []
        step = (cur[-1][0] - cur[0][0]) / (len(cur) - 1) if len(cur) > 1 else 0
        if cur and line[0] - cur[-1][0] < (1.25 * step if len(cur) > 1 else 9):
            cur.append(line)
        else:
            groups.append([line])
    return [
        Staff(tuple(r[0] for r in g), min(r[1] for r in g), max(r[2] for r in g))
        for g in groups
        if len(g) >= 4
    ]


def layout(pg: Page) -> list[System]:
    st = staves(pg.sh)
    spans: list[list[float]] = []
    for y0, y1 in sorted(
        (s.y0, s.y1)
        for s in pg.sh
        if s.x1 - s.x0 < 7 and s.y1 - s.y0 > 60 and any(abs(s.x0 - q.x0) < 4 for q in st)
    ):
        if spans and y0 < spans[-1][1] - 0.5:
            spans[-1][1] = max(spans[-1][1], y1)
        else:
            spans.append([y0, y1])
    spans += [
        [q.ys[0] - 8, q.ys[-1] + 8]
        for q in st
        if not q.tab and not any(a - 3 <= q.ys[0] <= b + 3 for a, b in spans)
    ]
    out: list[System] = []
    for y0, y1 in sorted(spans):
        mine = [s for s in st if s.ys[0] >= y0 - 3 and s.ys[-1] <= y1 + 3]
        sy = System(y0, y1, mine)
        for k, s in enumerate(mine):
            if not s.tab or k == 0:
                continue
            note = mine[k - 1]
            clef = next(
                (
                    int(g.code)
                    for g in pg.gl
                    if g.code in CLEFS
                    and g.x < note.x0 + 30
                    and abs(g.y - note.ys[2]) < 3 * note.sp
                ),
                0x26,
            )
            lo = (mine[k - 2].ys[-1] + note.ys[0]) / 2 if k > 1 else note.ys[0] - 7 * note.sp
            n = len(s.ys)
            tune = BASS[(n < 6) :][:n] if clef == 0x3F else GUITAR[:n]
            dh = [
                g.h
                for g in pg.gl
                if isinstance(g.code, str)
                and g.code.isdigit()
                and "Italic" not in g.font
                and s.x0 <= g.x <= s.x1
                and s.ys[0] - s.sp <= g.y <= s.ys[-1] + s.sp
            ]
            tag = [
                g
                for g in pg.gl
                if isinstance(g.code, str)
                and g.x + g.w / 2 < s.x0 - 1
                and note.ys[0] <= g.y <= s.ys[-1]
            ]
            label = "".join(r.text for r in runs(tag, 4.0, 3.0))
            under = [
                g
                for g in pg.gl
                if isinstance(g.code, str)
                and note.x0 <= g.x <= note.x1
                and note.ys[-1] < g.y < s.ys[0]
            ]
            named = [r.text for r in runs(under, 4.0, 3.0) if re.fullmatch(r"<Gt\.?\s?\d>", r.text)]
            label = label or "".join(named[:1])
            sy.parts.append(
                Part(
                    label,
                    note,
                    s,
                    tune,
                    clef,
                    (lo, (note.ys[-1] + s.ys[0]) / 2),
                    statistics.median(dh) if dh else 0,
                )
            )
        out.append(sy)
    return out


def bar_ranges(pg: Page, sy: System) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    ref, solo = sy.ref, not sy.parts
    flat = lambda s: -1.5 < s.y0 - ref.ys[0] < -0.3 and 0.3 < s.y1 - ref.ys[-1] < 1.5
    cand = sorted(
        (s.x0, s.x1)
        for s in pg.sh
        if s.x1 - s.x0 < 7
        and s.y0 <= ref.ys[0] + 1
        and s.y1 >= ref.ys[-1] - 1
        and (not solo or flat(s))
    )
    cuts: list[list[float]] = []
    for x0, x1 in cand:
        if cuts and x0 <= cuts[-1][1] + 6:
            cuts[-1][1] = max(cuts[-1][1], x1)
        else:
            cuts.append([x0, x1])
    if not cuts or cuts[0][0] > ref.x0 + 3:
        cuts.insert(0, [ref.x0, ref.x0])
    if cuts[-1][1] < ref.x1 - 10:
        cuts.append([ref.x1, ref.x1])
    out = [(a[1], b[0]) for a, b in pairwise(cuts)]
    busy = lambda r: any(
        isinstance(g.code, int)
        and (g.code in HEADS or g.code in RESTS)
        and inside(g, r[0], r[1], sy.y0 - 4 * ref.sp, sy.y1 + 4 * ref.sp)
        for g in pg.gl
    )
    if len(out) > 1 and not busy(out[0]):
        out = [(out[0][0], out[1][1])] + out[2:]
    if len(out) > 1 and not busy(out[-1]):
        out = out[:-1]
    return [(a, b) for a, b in cuts], out


def onsets(
    mine: list[Glyph], st: Staff, hw: float, beats: float
) -> tuple[list[dict[str, Any]], list[Glyph]]:
    items: list[dict[str, Any]] = [
        {
            "x": g.x - g.w / 2,
            "w": g.w,
            "y": g.y,
            "head": g.code in HEADS,
            "kind": HEADS.get(g.code, "r"),
            "acc": None,
            "rest": RESTS.get(g.code, 0.0) or beats,
            "step": round((st.ys[-1] - g.y) / (st.sp / 2)),
            "grace": g.code in HEADS and g.w < 0.8 * hw,
        }
        for g in mine
        if (g.code in HEADS and g.w >= 0.4 * hw) or g.code in RESTS
    ]
    start, loose = min((i["x"] for i in items), default=1e9), []
    for a in (g for g in mine if g.code in ACCS):
        ref = a.y + (0.25 if a.code == 0x62 else 0) * a.h
        near = [
            i
            for i in items
            if i["head"] and abs(i["y"] - ref) <= 1.3 and 0 <= i["x"] - (a.x + a.w / 2) + 0.5 <= 8
        ]
        if near:
            min(near, key=lambda i: i["x"])["acc"] = ACCS[int(a.code)]
        elif a.x < start - 1:
            loose.append(a)
    return items, loose


def signs(
    pg: Page,
    st: Staff,
    xa: float,
    xb: float,
    meter: tuple[int, int],
    key: int,
    fresh: bool,
    first: bool,
) -> tuple[tuple[int, int], int]:
    mine = [
        g
        for g in pg.gl
        if isinstance(g.code, int) and inside(g, xa, xb, st.ys[0] - st.sp, st.ys[-1] + st.sp)
    ]
    rows = sorted(
        runs([g for g in mine if g.code in range(0x30, 0x3A)], 1.5, 3.0), key=lambda r: r.y
    )
    if any(g.code == 0x63 for g in mine):
        meter = (4, 4)
    if len(rows) == 2:
        meter = (int(rows[0].text), int(rows[1].text))
    low = [
        g
        for g in pg.gl
        if g.code in HEADS and inside(g, xa, xb, st.ys[0] - 4 * st.sp, st.ys[-1] + 4 * st.sp)
    ]
    loose = onsets(mine + low, st, pg.hw, 4.0)[1] if fresh else []
    if fresh and (first or loose):
        key = sum(a.code == 0x23 for a in loose) - sum(a.code == 0x62 for a in loose)
    return meter, key


def length_of(pg: Page, heads: list[dict[str, Any]]) -> float:
    kinds = {h["kind"] for h in heads}
    if kinds & {"w", "h"}:
        return 4.0 if "w" in kinds else 2.0
    x0, x1 = min(h["x"] for h in heads), max(h["x"] + h["w"] for h in heads)
    ys = [h["y"] for h in heads]
    mid = lambda s: (s.x0 + s.x1) / 2
    stems = [
        s
        for s in pg.stems
        if x0 - 1 <= mid(s) <= x1 + 1 and s.y0 - 5 <= max(ys) and s.y1 + 5 >= min(ys)
    ]
    if "d" in kinds or not stems:
        return (2.0 if stems else 4.0) if "d" in kinds else 1.0
    stem = min(stems, key=lambda s: min(abs(mid(s) - x0), abs(mid(s) - x1)))
    sx, up = mid(stem), min(ys) - stem.y0 > stem.y1 - max(ys)
    end = stem.y0 if up else stem.y1
    beams = sum(
        b[0] - 0.8 <= sx <= b[2] + 0.8 and b[1] <= stem.y1 + 2.5 and b[3] >= stem.y0 - 2.5
        for b in pg.beams
    )
    flags = sum(
        FLAGS[int(g.code)]
        for g in pg.gl
        if g.code in FLAGS
        and sx - 1.5 <= g.x - g.w / 2 <= sx + 7
        and abs(g.y + (-1 if up else 1) * g.h / 2 - end) <= 2.5
    )
    return 1.0 / 2 ** max(beams, flags)


def columns(items: list[dict[str, Any]], pg: Page) -> list[list[dict[str, Any]]]:
    def second(col: list[dict[str, Any]], it: dict[str, Any]) -> bool:
        near = [c for c in col if c["head"] and abs(c["step"] - it["step"]) == 1]
        ys = [it["y"], *(c["y"] for c in near[:1])]
        lo = min(c["x"] for c in col) + 0.5
        between = {
            round((s.x0 + s.x1) / 2)
            for s in pg.stems
            if lo <= (s.x0 + s.x1) / 2 <= it["x"] + it["w"] + 1
            and s.y0 <= max(ys) + 2
            and s.y1 >= min(ys) - 2
        }
        return it["head"] and bool(near) and len(between) < 2

    cols: list[list[dict[str, Any]]] = []
    for it in sorted(items, key=lambda i: i["x"]):
        for col in cols:
            dx = abs(it["x"] - col[0]["x"])
            if it["grace"] == col[0]["grace"] and (
                dx <= 0.6 * pg.hw
                or (dx <= 1.3 * pg.hw and second(col, it))
                or (dx < 0.95 * it["w"] and any(c["head"] and c["step"] == it["step"] for c in col))
            ):
                col.append(it)
                break
        else:
            cols.append([it])
    return cols


def tuplets(cols: list[dict[str, Any]], marks: list[float]) -> None:
    for cx in marks:
        fits = [
            (abs(cx - (cols[i]["cx"] + cols[j]["cx"]) / 2), i, j)
            for i in range(len(cols))
            for j in range(i + 1, min(len(cols), i + 6))
            if any(abs(sum(c["dur"] for c in cols[i : j + 1]) - n) < 0.01 for n in NICE)
            and cols[i]["cx"] - 8 <= cx <= cols[j]["cx"] + 8
        ]
        for c in cols[min(fits)[1] : min(fits)[2] + 1] if fits else []:
            c["dur"] *= 2 / 3


def claim(
    cols: list[dict[str, Any]], nums: list[Run], grace: bool, dh: float
) -> dict[int, list[int]]:
    slots = sorted(
        (c["cx"], ci) for ci, c in enumerate(cols) if c["grace"] == grace for _ in c["heads"]
    )
    out: dict[int, list[int]] = {}
    cursor, filled = 0, set()
    kin = lambda n: [
        c["grace"] for c in cols if c["heads"] and abs(c["cx"] - (n.x0 + n.x1) / 2) <= REACH
    ]
    small = lambda n: n.h < 0.9 * dh or (n.text == "x" and bool(kin(n)) and all(kin(n)))
    for k in sorted((k for k, n in enumerate(nums) if small(n) == grace), key=lambda k: nums[k].x0):
        cx = (nums[k].x0 + nums[k].x1) / 2
        near = [
            (abs(slots[i][0] - cx), i)
            for i in range(cursor, len(slots))
            if i not in filled and abs(slots[i][0] - cx) <= REACH
        ]
        if near:
            i = min(near)[1]
            filled.add(i)
            cursor = i
            out.setdefault(slots[i][1], []).append(k)
    return out


def fits(d: tuple[int, str], kind: str, p: int | None, tune: list[int]) -> bool:
    if kind == "x":
        return d[1] == "x"
    return p is not None and d[1].isdigit() and tune[d[0] - 1] + int(d[1]) == p


def pair(
    heads: list[dict[str, Any]], ps: list[int | None], digs: list[tuple[int, str]], tune: list[int]
) -> tuple[list[tuple[int, str] | None], bool]:
    left, got = list(digs), {}
    for k, (h, p) in enumerate(zip(heads, ps)):
        hit = next((d for d in left if fits(d, h["kind"], p, tune)), None)
        if hit:
            left.remove(hit)
            got[k] = hit
    free, rest = [k for k in range(len(heads)) if k not in got], [d for d in left if d[1].isdigit()]
    if free and len(rest) >= len(free):
        for k, d in zip(free, rest):
            got[k] = d
            left.remove(d)
    return [got.get(k) for k in range(len(heads))], bool(left)


def read_bar(
    pg: Page,
    part: Part,
    xa: float,
    xb: float,
    meter: tuple[int, int],
    key: int,
    pickup: bool = False,
    last: dict[int, tuple[int, int]] | None = None,
    spans: list[tuple[float, float]] | None = None,
    prev: dict[str, Any] | None = None,
) -> dict[str, Any]:
    last, spans, prev = {} if last is None else last, spans or [], {} if prev is None else prev
    st, band, tab, beats = part.notation, part.band, part.tab, meter[0] * 4 / meter[1]
    mine = [g for g in pg.gl if isinstance(g.code, int) and inside(g, xa, xb, *band)]
    items = onsets(mine, st, pg.hw, beats)[0]
    near = lambda g: min(abs(g.x - xa), abs(g.x - xb)) < 8
    simile = max(
        (
            1 if g.code == 0xD4 else 2
            for g in pg.gl
            if g.code in (0xD4, 0xC7)
            and band[0] <= g.y <= band[1]
            and (xa <= g.x < xb if g.code == 0xD4 else near(g))
        ),
        default=0,
    )
    cols: list[dict[str, Any]] = []
    for col in columns(items, pg):
        every = [i for i in col if i["head"]]
        x1 = max(i["x"] + i["w"] for i in col)
        dur = 0.0 if col[0]["grace"] else length_of(pg, every) if every else col[0]["rest"]
        dots = sorted(
            g.x
            for g in pg.dots
            if x1 - 0.3 <= g.x - g.w / 2 <= x1 + 7
            and any(abs(g.y - i["y"]) <= st.sp for i in col)
            and g.x < xb
        )
        n = sum(1 for k, x in enumerate(dots) if k == 0 or x - dots[k - 1] > 1.5)
        cols.append(
            {
                "x": col[0]["x"],
                "cx": (col[0]["x"] + x1) / 2,
                "grace": col[0]["grace"],
                "heads": [i for i in every if i["kind"] not in ("s", "d")],
                "dur": dur * [1.0, 1.5, 1.75][min(n, 2)],
            }
        )
    tuplets(
        cols,
        [
            g.x
            for g in pg.gl
            if g.code in ("3", "6") and "Italic" in g.font and inside(g, xa, xb, *band)
        ],
    )
    if len(cols) == 1 and cols[0]["heads"] and all(h["kind"] == "x" for h in cols[0]["heads"]):
        cols[0]["dur"] = max(cols[0]["dur"], beats)
    total = sum(c["dur"] for c in cols)
    cells = [
        g._replace(code="x") if g.code == 0xC0 else g
        for g in pg.gl
        if inside(g, xa, xb, tab.ys[0] - tab.sp, tab.ys[-1] + tab.sp)
        and (g.code == 0xC0 or (g.code in tuple("0123456789xX") and "Italic" not in g.font))
    ]
    nums = runs([g for g in cells if "Times" in g.font], 3.0, cap=2) + runs(
        [g for g in cells if "Times" not in g.font], cap=2
    )
    claimed = {
        ci: ks for flag in (True, False) for ci, ks in claim(cols, nums, flag, part.dh).items()
    }
    kmap = dict.fromkeys(SHARPS[:key] if key > 0 else SHARPS[::-1][:-key], 1 if key > 0 else -1)
    bad: list[str] = ["count"] * (len([k for ks in claimed.values() for k in ks]) != len(nums))
    notes: list[list[Any]] = []
    spots: list[tuple[float, float]] = []
    state: dict[int, int] = {}
    arcs = [
        s
        for s in pg.sh
        if s.fill
        and s.x1 - s.x0 > 10
        and s.y1 - s.y0 < 2.5 * st.sp
        and s.y1 >= band[0]
        and s.y0 <= band[1]
    ]
    tied = lambda h: any(
        abs(s.x1 - h["x"]) <= 4 and min(abs(s.y0 - h["y"]), abs(s.y1 - h["y"])) <= 1.5 * st.sp
        for s in arcs
    )
    marks = [
        (r.x0 + r.x1) / 2
        for r in runs(
            [
                g
                for g in pg.gl
                if isinstance(g.code, str)
                and "Times" in g.font
                and inside(g, xa - 20, xb, tab.ys[0] - 4 * tab.sp, tab.ys[0])
            ],
            2.0,
            2.0,
        )
        if r.text in ("C", "U", "W.C")
    ]
    bent = {
        min((ci for ci, c in enumerate(cols) if not c["grace"] and c["cx"] >= x - 2), default=-1)
        for x in marks
    }
    tail: dict[int, int] = {}
    held = False
    pitched = good = 0
    diffs: list[int] = []
    beat = begin = 1.0 + (beats - total if pickup and total < beats - 0.01 else 0.0)
    for ci, c in enumerate(cols):
        if ci and beat + c["dur"] > begin + beats + 0.01 and c["dur"] == cols[ci - 1]["dur"]:
            beat -= c["dur"]
        spots.append((c["x"], beat))
        heads = sorted(c["heads"], key=lambda h: -h["step"])
        if (ci - 1 in bent or (not tail and prev.get("bent"))) and any(tied(h) for h in heads):
            bent.add(ci)
        ps: list[int | None] = []
        now: dict[int, int] = {}
        base = [h["step"] for h in heads]
        for k, h in enumerate(heads):
            h["step"] -= base[k] in base[:k] and base[k] - 1 not in base
            d = CLEFS[part.clef] + h["step"]
            state[d] = h["acc"] if h["acc"] is not None else state.get(d, kmap.get(d % 7, 0))
            alt = state[d]
            if not tail and h["acc"] is None and d in prev.get("acc", {}) and tied(h):
                alt = prev["acc"][d]
            now[d] = alt
            ps.append(
                None
                if h["kind"] in ("x", "n")
                else 12 * (d // 7)
                + LETTER[d % 7]
                + alt
                + 12 * any(lo <= c["x"] <= hi for lo, hi in spans)
            )
        digs = [
            (
                min(range(len(tab.ys)), key=lambda i: abs(tab.ys[i] - nums[k].y)) + 1,
                nums[k].text.lower(),
            )
            for k in sorted(claimed.get(ci, []), key=lambda k: nums[k].y)
        ]
        hits, extra = pair(heads, ps, digs, part.tuning)
        bad += ["count"] * extra
        b, q = round(beat * 48) / 48, round(c["dur"] * 48) / 48
        for p, hit in zip(ps, hits):
            if hit and hit[1] == "x":
                notes.append([b, q, hit[0], 0, "x"])
            elif hit:
                notes.append([b, q, hit[0], int(hit[1])] + ["g"] * c["grace"])
                if p is not None:
                    last[p] = (hit[0], int(hit[1]))
                    pitched += 1
                    off = p - part.tuning[hit[0] - 1] - int(hit[1])
                    off = 0 if ci in bent and off in (1, 2) else off
                    diffs.append(off)
                    good += off == 0
                    bad += ["pitch"] * (off != 0)
            elif p in last:
                notes.append([b, q, *last[p], "t"])
            else:
                notes.append([b, q, 0, 0, "?"])
                bad.append("count")
        beat += c["dur"]
        if c["heads"] and not c["grace"]:
            tail, held = now, ci in bent
    prev.update(acc=tail, bent=held)
    total = beat - begin
    rhythm = any(g.code in (0xD5, 0xF3, 0x7C) for g in mine)
    kind = (
        "simile"
        if simile
        else "slash"
        if rhythm and not notes
        else "rest"
        if cols and not notes
        else "notes"
    )
    if not (simile or (kind == "slash" and not cols)) and not (
        abs(total - beats) < 0.01 or (pickup and total < beats)
    ):
        bad.append("sum")
    out = {
        "kind": kind,
        "bad": [] if simile else sorted(set(bad)),
        "notes": notes,
        "_cols": spots,
        "_n": pitched,
        "_ok": good,
        "_d": diffs,
    }
    return out | ({"of": simile} if simile else {})


def spans_of(pg: Page, part: Part) -> list[tuple[float, float]]:
    out = []
    for g in (g for g in pg.gl if g.code == 0xC3 and part.band[0] <= g.y < part.notation.ys[0]):
        dash = sorted(
            (s.x0, s.x1)
            for s in pg.sh
            if s.x0 >= g.x - g.w / 2
            and s.y1 - s.y0 < 2
            and abs((s.y0 + s.y1) / 2 - g.y) < 6
            and s.x1 - s.x0 > 2
        )
        end = g.x + g.w / 2
        for x0, x1 in dash:
            if x0 - end < (14 if end == g.x + g.w / 2 else 8):
                end = max(end, x1)
        out += [(g.x - g.w / 2 - 4, end)] if end > g.x + g.w / 2 + 8 else []
    return out


def marks_of(
    pg: Page,
    sy: System,
    cuts: list[tuple[float, float]],
    ranges: list[tuple[float, float]],
    carry: str = "",
) -> list[list[str]]:
    marks: list[list[str]] = [[] for _ in ranges]
    ref = sy.ref
    at = lambda x: next((i for i, (a, b) in enumerate(ranges) if a - 0.5 <= x <= b + 0.5), None)
    for xl, xr in cuts:
        dots = [g.x for g in pg.dots if ref.ys[0] <= g.y <= ref.ys[-1] and xl - 9 <= g.x <= xr + 9]
        left, right = at(xl - 1), at(xr + 1)
        if sum(x < (xl + xr) / 2 for x in dots) >= 2 and left is not None:
            marks[left].append("repeat_end")
        if sum(x >= (xl + xr) / 2 for x in dots) >= 2 and right is not None:
            marks[right].append("repeat_start")
        if xr - xl > 3.5 and not dots and xl > ref.x0 + 8 and right is not None:
            marks[right].append("double")
    text = runs(
        [g for g in pg.gl if sy.top - 36 <= g.y <= sy.top - 2 and "Times" in g.font], 4.0, 3.0
    )
    for r in text:
        count, i = re.fullmatch(r"<(\d+)x>", r.text), at((r.x0 + r.x1) / 2)
        if count and i is not None:
            marks[i].append(f"times:{count[1]}")
    label, edge = carry, sy.staves[0].x0 - 4
    for box in sorted(
        (
            s
            for s in pg.sh
            if not s.fill
            and 15 < s.x1 - s.x0 < 530
            and 6 < s.y1 - s.y0 < 24
            and s.x0 >= sy.staves[0].x0 - 2
            and sy.top - 36 <= s.y1 <= sy.top + 1
        ),
        key=lambda s: s.x0,
    ):
        own = next(
            (
                ",".join(re.findall(r"\d+", r.text))
                for r in text
                if re.fullmatch(r"[\d.,\s-]+", r.text)
                and box.x0 - 2 <= r.x0 <= box.x0 + 16
                and box.y0 - 2 <= r.y <= box.y1
            ),
            "",
        )
        label, edge = own or (label if box.x0 - edge <= 8 else ""), box.x1
        for i, (a, b) in enumerate(ranges):
            if label and min(b, box.x1) - max(a, box.x0) > 3:
                marks[i].append(f"volta:{label}")
    return marks


def chords_of(pg: Page, sy: System) -> list[tuple[float, str]]:
    band = [g for g in pg.gl if sy.top - 30 <= g.y <= sy.top - 2]
    words = [g for g in band if g.font.startswith("Arial") and "Bold" not in g.font]
    sym = [
        g
        for g in band
        if g.code in (0x62, 0x23, 0x28, 0x29)
        and any(0 <= g.x - w.x <= 14 and abs(w.y - g.y) < 8 for w in words)
    ]
    out: list[list[Any]] = []
    for r in runs(words + sym, 3.0, 3.5):
        if out and r.text.startswith("/") and r.x0 - out[-1][2] < 10:
            out[-1][1:] = [out[-1][1] + r.text, r.x1]
        else:
            out.append([r.x0, r.text, r.x1])
    found: list[tuple[float, str]] = []
    for x0, text, x1 in out:
        at = 0
        for part in re.split(r"(?<=/[A-G])(?=[A-G])|(?<=/[A-G][#b])(?=[A-G])", text):
            found.append((x0 + (x1 - x0) * at / len(text), part))
            at += len(part)
    return found


def beat_at(cols: list[tuple[float, float]], x: float, xa: float, xb: float, beats: float) -> float:
    near = [(abs(cx - x), b) for cx, b in cols if abs(cx - x) <= 6]
    if near:
        return min(near)[1]
    pts = [*cols, (xb, 1 + beats)] if cols else [(xa, 1.0), (xb, 1 + beats)]
    for (x0, b0), (x1, b1) in pairwise(pts):
        if x0 <= x < x1:
            return round((b0 + (b1 - b0) * (x - x0) / (x1 - x0)) * 48) / 48
    return 1.0


def tempo_of(pg: Page) -> int | None:
    digits = runs([c for c in pg.gl if isinstance(c.code, str) and c.code.isdigit()], 3.0, 3.0)
    for g in (g for g in pg.gl if g.code == 0x71):
        row = [r for r in digits if abs(r.y - g.y) < 8 and 0 < r.x0 - g.x < 60]
        if row:
            return int(min(row, key=lambda r: r.x0).text)
    return None


def finish(
    path: Path,
    bars: list[dict[str, Any]],
    problems: list[str],
    tempo: int | None,
    tuning: dict[str, list[int]],
    shift: dict[str, int],
) -> dict[str, Any]:
    first: dict[int, str] = {}
    for row in bars:
        first.setdefault(row["key"], row["chords"][0][0] if row["chords"] else "")
    check: dict[str, Any] = {}
    for row in bars:
        k = row["key"]
        names = FLAT_NAMES if k < 0 else SHARP_NAMES
        tonic, minor = (7 * k) % 12, (7 * k + 9) % 12
        row["key"] = (
            names[minor] + "m"
            if re.match(re.escape(names[minor]) + r"m(?!aj)", first[k])
            else names[tonic]
        )
        for name in tuning:
            row["parts"].setdefault(name, {"kind": "rest", "bad": [], "notes": []})
        for name, info in row["parts"].items():
            c = check.setdefault(
                name,
                {
                    "bars": 0,
                    "notes": 0,
                    "pitched": 0,
                    "pitch_good": 0,
                    "sum_bad": 0,
                    "bad_bars": [],
                    "diffs": Counter(),
                },
            )
            c["bars"] += 1
            c["notes"] += len(info["notes"])
            c["pitched"] += info.pop("_n", 0)
            c["pitch_good"] += info.pop("_ok", 0)
            c["diffs"].update(info.pop("_d", []))
            c["sum_bad"] += "sum" in info["bad"]
            info["ok"] = not info["bad"]
            c["bad_bars"] += [[row["m"], row["page"], info["bad"]]] * bool(info["bad"])
    for c in check.values():
        c["sum_ok"] = round(1 - c.pop("sum_bad") / c["bars"], 4)
        c["pitch_ok"] = round(c.pop("pitch_good") / c["pitched"], 4) if c["pitched"] else 1.0
        seen = c.pop("diffs")
        best = max(range(-2, 3), key=lambda o: seen[o])
        c["offset"] = best if c["pitched"] and seen[best] >= 0.97 * c["pitched"] else 0
    source = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return {
        "source": source,
        "tempo": tempo,
        "parts": {n: {"tuning": t, "offset": shift.get(n, 0)} for n, t in tuning.items()},
        "bars": bars,
        "order": [],
        "check": check,
        "problems": problems,
    }


def parse(path: Path, shift: dict[str, int] | None = None) -> dict[str, Any]:
    shift = shift or {}
    pdf = pdfium.PdfDocument(str(path))
    bars: list[dict[str, Any]] = []
    problems: list[str] = []
    st: dict[str, Any] = {"meter": (4, 4), "key": 0, "roster": [], "last": {}, "prev": {}}
    tempo, tuning, cur = None, {}, 0
    for number in range(len(pdf)):
        pg = page_of(glyphs(pdf[number]), shapes(pdf[number]))
        tempo = tempo or tempo_of(pg)
        for si, sy in enumerate(layout(pg)):
            num = [
                g
                for g in pg.gl
                if isinstance(g.code, str)
                and g.code.isdigit()
                and "Times" in g.font
                and sy.staves[0].x0 - 8 <= g.x <= sy.staves[0].x0 + 16
                and sy.top - 16 <= g.y + g.h / 2 <= sy.top + 1
            ]
            named = [re.sub(r"\W", "", p.label).lower() for p in sy.parts if p.label]
            if bars and not num and named and all(n not in tuning for n in named):
                st["roster"], st["volta"], cur = [], "", 0
            for k, p in enumerate(sy.parts):
                known = st["roster"][k] if k < len(st["roster"]) else ""
                ordinal = sum(q.clef == p.clef for q in sy.parts[:k])
                p.name = (
                    re.sub(r"\W", "", p.label).lower()
                    or known
                    or ("bass" if p.clef == 0x3F else "guitar")
                    + (str(ordinal + 1) if ordinal else "")
                )
                p.tuning = [t + shift.get(p.name, 0) for t in p.tuning]
                tuning[p.name] = p.tuning
            st["roster"] += [p.name for p in sy.parts][len(st["roster"]) :]
            cuts, ranges = bar_ranges(pg, sy)
            marks, chords = marks_of(pg, sy, cuts, ranges, st.get("volta", "")), chords_of(pg, sy)
            last = marks[-1] if marks else []
            tail = next((m[6:] for m in last if m[:5] == "volta"), "")
            st["volta"] = "" if "repeat_end" in last else tail
            spans = {p.name: spans_of(pg, p) for p in sy.parts}
            wide = {round(b, 1): b - a > 3.5 for a, b in cuts}
            if num and int(runs(num)[0].text) != cur + 1:
                problems.append(
                    f"p{number + 1} s{si}: printed {runs(num)[0].text} expected {cur + 1}"
                )
            note_staff = sy.parts[0].notation if sy.parts else sy.staves[0]
            for bi, (xa, xb) in enumerate(ranges):
                row = bars[cur] if cur < len(bars) else None
                if row:
                    meter, key = tuple(row["meter"]), row["key"]
                else:
                    meter, key = signs(
                        pg,
                        note_staff,
                        xa,
                        xb,
                        st["meter"],
                        st["key"],
                        bi == 0 or wide.get(round(xa, 1), False),
                        bi == 0,
                    )
                    st["meter"], st["key"] = meter, key
                beats = meter[0] * 4 / meter[1]
                new: dict[str, Any] = {
                    "m": cur + 1,
                    "page": number + 1,
                    "sys": si,
                    "x": [round(xa, 1), round(xb, 1)],
                    "meter": list(meter),
                    "key": key,
                    "section": "",
                    "chords": [],
                    "marks": marks[bi],
                    "parts": {},
                }
                row = row or new
                cols: list[tuple[float, float]] = []
                for p in sy.parts:
                    info = read_bar(
                        pg,
                        p,
                        xa,
                        xb,
                        meter,
                        key,
                        not bars,
                        st["last"].setdefault(p.name, {}),
                        spans[p.name],
                        st["prev"].setdefault(p.name, {}),
                    )
                    cols = cols or info["_cols"]
                    row["parts"][p.name] = {k: v for k, v in info.items() if k != "_cols"}
                if row is new:
                    row["chords"] = [
                        [t, beat_at(cols, x, xa, xb, beats)] for x, t in chords if xa - 4 <= x < xb
                    ]
                    bars.append(row)
                cur += 1
    tag = ""
    pend: list[dict[str, Any]] = []
    for row in bars:
        own = next((x for x in row["marks"] if x[:5] == "volta"), "")
        if own:
            tag, pend = own, []
        elif tag:
            pend.append(row)
        if "repeat_end" in row["marks"]:
            for r in pend:
                r["marks"].append(tag)
            tag, pend = "", []
    data = finish(path, bars, problems, tempo, tuning, shift)
    found = {n: c["offset"] for n, c in data["check"].items() if c["offset"]}
    return parse(path, found) if found and not shift else data


def write_tab(path: Path, home: Path) -> dict[str, Any]:
    data = parse(path)
    home.mkdir(parents=True, exist_ok=True)
    file = home / "tab.json"
    old = json.loads(file.read_text()) if file.exists() else {}
    auto = unroll(data["bars"])
    edited = old.get("order") not in (None, old.get("auto_order", old.get("order")))
    data["order"] = old["order"] if edited else auto
    data["auto_order"] = auto
    file.write_text(json.dumps(data, indent=1))
    return data
