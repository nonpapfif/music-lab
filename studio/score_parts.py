from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
from collections import Counter
from hashlib import sha256
from typing import Any

import numpy as np
import pypdfium2 as pdfium
from pypdfium2 import raw

from score_pdf import source_info, write_json

TAIL = 12.0
TOUCH = 0.5
HEADER_MAX = 40.0
WORD_GAP = 4.0
MIN_BASE = 4.5
SHARP_DROP = 2.0
TIE_GAP = 1.5
HANG = 6.0

X0, X1 = 30.0, 565.0
PAD = 2.0
A4_W, A4_H = 595.28, 841.89
MM = 72 / 25.4
MARGIN = 12 * MM
GAP = 5 * MM
TITLE_SIZE = 14.0
TITLE_SPACE = 24.0
SPAN_MIN = 60.0
LABEL_REACH = 40.0
LABEL_GAP = 3.0
GLYPH_TOL = 0.6

GLYPHS = [
    ("982e3dee", 1.05, 1.0, "."),
    ("cf2d25a0", 4.22, 2.42, "1"),
    ("6bff72b7", 4.22, 3.15, "2"),
    ("9fe2d2c4", 4.29, 3.14, "3"),
    ("5b4b0164", 4.2, 3.86, "B"),
    ("e9a4b267", 4.4, 3.53, "C"),
    ("1cb64f1a", 4.19, 4.05, "D"),
    ("ddcda0c1", 4.19, 3.7, "E"),
    ("003d0db3", 4.4, 3.99, "G"),
    ("825d0b0a", 4.2, 4.37, "K"),
    ("92e7edb6", 4.19, 3.65, "P"),
    ("b0e0a513", 4.26, 3.99, "V"),
    ("94b964dc", 2.9, 2.6, "c"),
    ("705273c7", 2.9, 2.65, "e"),
    ("f1a8149f", 4.3, 3.23, "h"),
    ("3bf475fe", 2.9, 2.81, "o"),
    ("6b726974", 2.89, 2.39, "r"),
    ("2b83c1ec", 3.01, 2.44, "s"),
    ("2578965b", 3.84, 3.08, "y"),
]
ROLES = {
    "guitar": ("E.G", "A.G", "GT", "GUITAR"),
    "bass": ("E.B", "BA", "BASS"),
    "keys": ("KEY", "PF", "PIANO", "SYN", "ORG"),
    "drums": ("DR", "PERC"),
}
PRESETS = {"Guitars": "guitar", "Keys": "keys", "Drums": "drums"}

Box = tuple[float, float, float, float]
Staff = tuple[float, float, int]
Group = tuple[float, float, str, int]
Label = tuple[float, str]
Classified = tuple[Any, int, str, Box]
Part = tuple[str, list[int]]


def staves(boxes: list[Box]) -> list[Staff]:
    ys = sorted({round(b[1], 2) for b in boxes if b[2] - b[0] > 100 and b[3] - b[1] < 1.5})
    out: list[list[float]] = []
    for y in ys:
        if out and y - out[-1][-1] < 4:
            out[-1].append(y)
        else:
            out.append([y])
    return [(s[0], s[-1] + 1, len(s)) for s in out]


def system_bounds(boxes: list[Box], left: float) -> list[tuple[float, float]]:
    found = sorted(
        {
            (round(b[1], 1), round(b[3], 1))
            for b in boxes
            if b[2] - b[0] < 3 and b[3] - b[1] > SPAN_MIN and abs(b[0] - left) < 8
        },
        key=lambda c: (round(c[0] - c[1], 1), c),
    )
    reps: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    for c in found:
        if c in seen:
            continue
        cluster = [c]
        for m in cluster:
            for o in found:
                if o not in seen and abs(o[0] - m[0]) <= 0.5 and abs(o[1] - m[1]) <= 0.5:
                    seen.add(o)
                    cluster.append(o)
        reps.append(c)
    return sorted(
        c
        for c in reps
        if not any(o[0] <= c[0] + 0.5 and c[1] <= o[1] + 0.5 for o in found[: found.index(c)])
    )


def systems(st: list[Staff], bounds: list[tuple[float, float]]) -> list[list[Staff]]:
    out = [[s for s in st if s[0] >= y0 - 2 and s[1] <= y1 + 2] for y0, y1 in bounds]
    return [sy for sy in out if len(sy) > 1]


def groups(system: list[Staff], labels: list[Label]) -> tuple[list[Group], list[str]]:
    near = [
        min(range(len(labels)), key=lambda j: abs(labels[j][0] - (s[0] + s[1]) / 2))
        if labels
        else i
        for i, s in enumerate(system)
    ]
    out: list[Group] = []
    names: list[str] = []
    for j, run in itertools.groupby(zip(near, system), key=lambda p: p[0]):
        st = [s for _, s in run]
        out.append((st[0][0], st[-1][1], f"G{len(out)}", len(st)))
        names.append(labels[j][1] if labels else "")
    return out, names


def glyph_char(obj: Any, w: float, h: float) -> str:
    kinds = "".join(
        "lbm"[raw.FPDFPathSegment_GetType(raw.FPDFPath_GetPathSegment(obj, i))]
        for i in range(raw.FPDFPath_CountSegments(obj))
    )
    key = hashlib.sha1(kinds.encode()).hexdigest()[:8]
    best = min(
        ((abs(gw - w) + abs(gh - h), ch) for k, gw, gh, ch in GLYPHS if k == key),
        default=(GLYPH_TOL, "?"),
    )
    return best[1] if best[0] < GLYPH_TOL else "?"


def read_labels(page: Any, objs: list[Any], boxes: list[Box], left: float) -> list[Label]:
    textpage = page.get_textpage()
    height = page.get_height()
    items: list[tuple[float, float, float, float, str]] = []
    for o, (x0, y0, x1, y1) in zip(objs, boxes):
        if x1 >= left - 0.5 or x0 < left - LABEL_REACH:
            continue
        if o.type == raw.FPDF_PAGEOBJ_TEXT:
            text = textpage.get_text_bounded(x0, height - y1, x1, height - y0).strip()
            if text:
                items.append((y0, y1, x0, x1, text))
        elif o.type == raw.FPDF_PAGEOBJ_PATH and x1 - x0 < 8 and y1 - y0 < 8:
            items.append((y0, y1, x0, x1, glyph_char(o.raw, x1 - x0, y1 - y0)))
    items.sort()
    runs: list[list[tuple[float, float, float, float, str]]] = []
    for item in items:
        if runs and item[0] - max(i[1] for i in runs[-1]) <= LABEL_GAP:
            runs[-1].append(item)
        else:
            runs.append([item])
    out: list[Label] = []
    for run in runs:
        top, bottom = min(i[0] for i in run), max(i[1] for i in run)
        vertical = bottom - top > max(i[3] for i in run) - min(i[2] for i in run)
        order = sorted(run, key=lambda i: -i[1]) if vertical else sorted(run, key=lambda i: i[2])
        out.append(
            (
                (top + bottom) / 2,
                " ".join(i[4] for i in order)
                if len(order[0][4]) > 1
                else "".join(i[4] for i in order),
            )
        )
    return out


def role(name: str) -> str:
    key = name.upper().replace(" ", "")
    for found, prefixes in ROLES.items():
        for prefix in prefixes:
            if len(key) >= len(prefix) and all(a in (b, "?") for a, b in zip(key, prefix)):
                return found
    return ""


def slug(name: str) -> str:
    return "".join(ch for ch in name if ch.isalnum()) or "part"


def gap(box: Box, others: Any) -> float:
    x0, y0, x1, y1 = box
    dx = np.maximum(0, np.maximum(others[:, 0] - x1, x0 - others[:, 2]))
    dy = np.maximum(0, np.maximum(others[:, 1] - y1, y0 - others[:, 3]))
    return float(np.hypot(dx, dy).min()) if len(others) else float("inf")


def touches(box: Box, others: Any) -> bool:
    x0, y0, x1, y1 = box
    hit = (others[:, 0] <= x1 + TOUCH) & (others[:, 2] >= x0 - TOUCH)
    return bool(np.any(hit & (others[:, 1] <= y1 + TOUCH) & (others[:, 3] >= y0 - TOUCH)))


def clusters(boxes: list[Box], linkable: Any) -> Any:
    n = len(boxes)
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    b = np.array(boxes)
    idx = np.flatnonzero(linkable)
    sub = b[idx]
    for k, i in enumerate(idx):
        x0, y0, x1, y1 = sub[k]
        hit = (sub[:, 0] <= x1 + TOUCH) & (sub[:, 2] >= x0 - TOUCH)
        hit &= (sub[:, 1] <= y1 + TOUCH) & (sub[:, 3] >= y0 - TOUCH)
        for j in idx[np.flatnonzero(hit)]:
            a, c = find(int(i)), find(int(j))
            if a != c:
                parent[c] = a
    return np.array([find(i) for i in range(n)])


def classify(page: Any) -> tuple[list[list[Group]], list[list[str]], list[Classified]]:
    height = page.get_height()
    objs = [o for o in page.get_objects(max_depth=10) if o.type != raw.FPDF_PAGEOBJ_FORM]
    boxes: list[Box] = []
    for o in objs:
        x0, b, x1, t = o.get_bounds()
        boxes.append((x0, height - t, x1, height - b))
    rules = [b for b in boxes if b[2] - b[0] > 100 and b[3] - b[1] < 1.5]
    if not rules:
        return [], [], []
    left = min(b[0] for b in rules)
    stv = staves(boxes)
    found = systems(stv, system_bounds(boxes, left))
    if not found:
        return [], [], []
    tags = read_labels(page, objs, boxes, left)
    layout: list[list[Group]] = []
    names: list[list[str]] = []
    for sy in found:
        near = [lb for lb in tags if sy[0][0] - 10 <= lb[0] <= sy[-1][1] + 10]
        gs, ns = groups(sy, near)
        layout.append(gs)
        names.append(ns)
    w = np.array([bx[2] - bx[0] for bx in boxes])
    h = np.array([bx[3] - bx[1] for bx in boxes])
    staff_ys = {round(b[1], 2) for b in boxes if b[2] - b[0] > 100 and b[3] - b[1] < 1.5}
    is_staff = np.array(
        [
            bx[2] - bx[0] > 100
            and bx[3] - bx[1] < 1.5
            and round(bx[1], 2) in staff_ys
            and any(g[0] - 0.5 <= bx[1] <= g[1] for gs in layout for g in gs)
            for bx in boxes
        ]
    )
    linkable = ~is_staff & ~((w < 1.5) & (h > 12))
    roots = clusters(boxes, linkable)
    cb: dict[int, list[float]] = {}
    for i, r in enumerate(roots):
        x0, y0, x1, y1 = boxes[i]
        c = cb.setdefault(r, [x0, y0, x1, y1])
        cb[r] = [min(c[0], x0), min(c[1], y0), max(c[2], x1), max(c[3], y1)]
    starts = [gs[0][0] for gs in layout]
    keys = list(cb)
    info: dict[int, int] = {}
    for r in keys:
        x0, y0, x1, y1 = cb[r]
        cy = (y0 + y1) / 2
        k = max([i for i, s in enumerate(starts) if s < cy] or [0])
        if k + 1 < len(layout) and cy - layout[k][-1][1] > TAIL:
            k += 1
        info[r] = k
    labels: dict[int, str] = {}
    for r in keys:
        x0, y0, x1, y1 = cb[r]
        gs = layout[info[r]]
        if y1 - y0 > 200:
            labels[r] = "span"
            continue
        overlap = [max(0.0, min(y1, g[1]) - max(y0, g[0])) for g in gs]
        if max(overlap) > 0:
            labels[r] = gs[int(np.argmax(overlap))][2]
        elif (y0 + y1) / 2 < gs[0][0]:
            labels[r] = "page" if gs[0][0] - (y0 + y1) / 2 > HEADER_MAX else "cand"
    for k in range(1, len(layout)):
        moved = True
        while moved:
            moved = False
            ink = np.array(
                [cb[r] for r in keys if info[r] == k - 1 and labels.get(r, "G").startswith("G")]
                or np.zeros((0, 4))
            )
            for r in keys:
                box: Box = (cb[r][0], cb[r][1], cb[r][2], cb[r][3])
                if info[r] == k and labels.get(r) in ("cand", "page") and gap(box, ink) < HANG:
                    info[r] = k - 1
                    del labels[r]
                    moved = True
    last = len(layout) - 1
    pending = [
        r for r in keys if info[r] == last and r not in labels and cb[r][1] > layout[last][-1][1]
    ]
    reached = [
        cb[r]
        for r in keys
        if info[r] == last and labels.get(r, "G").startswith("G") and r not in pending
    ]
    moved = True
    while moved and pending:
        moved = False
        ink = np.array(reached or np.zeros((0, 4)))
        for r in list(pending):
            if gap((cb[r][0], cb[r][1], cb[r][2], cb[r][3]), ink) < HANG:
                pending.remove(r)
                reached.append(cb[r])
                moved = True
    for r in pending:
        labels[r] = "page"
    stems = np.array(
        [
            bx
            for bx, r, ww, hh in zip(boxes, roots, w, h)
            if ww < 1.5 and hh > 12 and bx[3] > layout[info[r]][0][0] - 4
        ]
        or np.zeros((0, 4))
    )
    for r in keys:
        if labels.get(r) == "cand" and touches(tuple(cb[r]), stems):  # type: ignore[arg-type]
            labels[r] = layout[info[r]][0][2]
    for r in keys:
        x0, y0, x1, y1 = cb[r]
        if labels.get(r) == "cand" and x1 - x0 > 10:
            top = layout[info[r]][0][2]
            vo = np.array(
                [
                    boxes[i]
                    for i in np.flatnonzero(
                        [labels.get(q) == top and info[q] == info[r] for q in roots]
                    )
                ]
                or np.zeros((0, 4))
            )
            if all(gap(b, vo) < TIE_GAP for b in ((x0, y0, x0 + 2, y1), (x1 - 2, y0, x1, y1))):
                labels[r] = top
    limits: dict[int, float] = {}
    baselines: dict[int, list[float]] = {}
    for k, gs in enumerate(layout):
        cand = [r for r in keys if info[r] == k and labels.get(r) == "cand"]
        glyphs = [
            round(cb[r][3] * 2) / 2
            for r in cand
            if cb[r][2] - cb[r][0] < 10 and gs[0][0] - cb[r][3] > 2
        ]
        values, counts = np.unique(glyphs, return_counts=True)
        rows = [float(v) for v, c in zip(values, counts) if c > 1 and gs[0][0] - v >= MIN_BASE]
        limit = max(rows) + SHARP_DROP if rows else gs[0][0] - MIN_BASE
        limits[k] = limit
        baselines[k] = rows
        heads = [r for r in cand if cb[r][3] <= limit]
        lines = [cb[r] for r in heads if cb[r][3] - cb[r][1] < 1.2 and cb[r][2] - cb[r][0] > 3]
        for r in cand:
            x0, y0, x1, y1 = cb[r]
            under = y1 - y0 > 2 and any(
                lx0 - 1 <= x0 and x1 <= lx1 + 1 and 0 < y0 - ly1 < 8 for lx0, ly0, lx1, ly1 in lines
            )
            labels[r] = "header" if r in heads or under else gs[0][2]
    anchored = [r for r in keys if r in labels and labels[r] not in ("header", "page", "span")]
    ab = np.array([cb[r] + [info[r]] for r in anchored])
    size = {r: int((roots == r).sum()) for r in keys}
    free = sorted((r for r in keys if r not in labels), key=lambda r: (info[r], cb[r][0]))
    for r in free:
        x0, y0, x1, y1 = cb[r]
        m = ab[:, 4] == info[r]
        dx = np.maximum(0, np.maximum(ab[m, 0] - x1, x0 - ab[m, 2]))
        dy = np.maximum(0, np.maximum(ab[m, 1] - y1, y0 - ab[m, 3]))
        labels[r] = labels[np.array(anchored)[m][int(np.argmin(np.hypot(dx, dy)))]]
    solid = [
        r
        for r in keys
        if labels.get(r, "").startswith("G")
        and not (cb[r][2] - cb[r][0] > 6 and cb[r][3] - cb[r][1] < 3)
    ]
    sb = np.array([cb[r] + [info[r]] for r in solid])
    for r in free:
        x0, y0, x1, y1 = cb[r]
        if x1 - x0 > 6 and y1 - y0 < 3 and len(sb):
            m = sb[:, 4] == info[r]
            dx = np.maximum(0, np.maximum(sb[m, 0] - x1, x0 - sb[m, 2]))
            dy = np.maximum(0, np.maximum(sb[m, 1] - y1, y0 - sb[m, 3]))
            if m.any():
                labels[r] = labels[np.array(solid)[m][int(np.argmin(np.hypot(dx, dy)))]]
    words: list[list[int]] = []
    for r in free:
        x0, y0, x1, y1 = cb[r]
        for word in words:
            _wx0, wy0, wx1, wy1 = cb[word[-1]]
            same_line = min(y1, wy1) - max(y0, wy0) > 0.5 * min(y1 - y0, wy1 - wy0)
            if info[word[-1]] == info[r] and same_line and 0 <= x0 - wx1 < WORD_GAP:
                word.append(r)
                break
        else:
            words.append([r])
    for word in words:
        votes = [labels[r] for r in word for _ in range(size[r])]
        wy0, wy1 = min(cb[r][1] for r in word), max(cb[r][3] for r in word)
        spans = {g[2]: max(g[0] - wy1, wy0 - g[1], 0.0) for g in layout[info[word[0]]]}
        winner = min(
            sorted(set(votes)), key=lambda v: (-votes.count(v), spans.get(v, float("inf")))
        )
        for r in word:
            labels[r] = winner
    bx = np.array(boxes)
    lab = np.array([labels.get(r, "") for r in roots])
    sysno = np.array([info[r] for r in roots])
    for word in words:
        k = info[word[0]]
        wy1 = max(cb[r][3] for r in word)
        below = [g for g in layout[k] if g[0] > wy1]
        if not below or below[0][3] < 2 or labels[word[0]] == below[0][2]:
            continue
        if all(cb[r][2] - cb[r][0] > 6 and cb[r][3] - cb[r][1] < 3 for r in word):
            continue
        g = below[0]
        inner = [t for t in stv if g[0] <= t[0] and t[1] <= g[1]]
        pool = bx[(lab == g[2]) & (sysno == k)]
        members = np.flatnonzero(np.isin(roots, word))
        hits = 0
        for m in members:
            x0, y0, x1, y1 = boxes[m]
            hits += bool(
                np.any(
                    (abs(pool[:, 0] - x0) < 0.5)
                    & (abs(pool[:, 2] - x1) < 0.5)
                    & (abs((pool[:, 3] - pool[:, 1]) - (y1 - y0)) < 0.3)
                    & (pool[:, 1] > inner[0][1])
                    & (pool[:, 3] < inner[1][0] + 1)
                )
            )
        if hits * 2 >= len(members):
            for r in word:
                labels[r] = g[2]
    result: list[Classified] = []
    for i, o in enumerate(objs):
        k, label = info[roots[i]], labels[roots[i]]
        x0, y0, x1, y1 = boxes[i]
        first = layout[k][0]
        if (
            label == first[2]
            and x1 - x0 < 10
            and y1 - y0 < 8
            and y1 <= limits[k]
            and first[0] - y1 >= MIN_BASE
            and any(abs(y1 - v) < 0.6 for v in baselines[k])
            and not touches(boxes[i], stems)
        ):
            label = "header"
        if label == "header" and x1 < left:
            label = first[2]
        result.append((o, k, label, boxes[i]))
    return layout, names, result


def addr(handle: Any) -> int | None:
    return ctypes.cast(handle, ctypes.c_void_p).value


def strip_page(src: pdfium.PdfDocument, number: int, keep: set[int]) -> pdfium.PdfDocument:
    scratch = pdfium.PdfDocument.new()
    scratch.import_pages(src, [number])
    page = scratch[0]
    kept: set[int | None] = set()
    for index, obj in enumerate(
        o for o in page.get_objects(max_depth=10) if o.type != raw.FPDF_PAGEOBJ_FORM
    ):
        if index in keep:
            kept.add(addr(obj.raw))
    for obj in list(page.get_objects(max_depth=0)):
        if obj.type != raw.FPDF_PAGEOBJ_FORM:
            continue
        matrix = raw.FS_MATRIX()
        raw.FPDFPageObj_GetMatrix(obj.raw, matrix)
        count = raw.FPDFFormObj_CountObjects(obj.raw)
        children = [raw.FPDFFormObj_GetObject(obj.raw, i) for i in range(count)]
        for child in children:
            if raw.FPDFPageObj_GetType(child) == raw.FPDF_PAGEOBJ_FORM:
                raise ValueError("Form nesting deeper than one level is not supported")
            if addr(child) in kept:
                raw.FPDFFormObj_RemoveObject(obj.raw, child)
                raw.FPDFPageObj_Transform(
                    child, matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f
                )
                raw.FPDFPage_InsertObject(page.raw, child)
        raw.FPDFPage_RemoveObject(page.raw, obj.raw)
        raw.FPDFPageObj_Destroy(obj.raw)
    for obj in list(page.get_objects(max_depth=0)):
        if addr(obj.raw) not in kept:
            raw.FPDFPage_RemoveObject(page.raw, obj.raw)
            raw.FPDFPageObj_Destroy(obj.raw)
    page.gen_content()
    return scratch


def band_extent(boxes: list[Box]) -> tuple[float, float]:
    return min(b[1] for b in boxes) - PAD, max(b[3] for b in boxes) + PAD


def write_title(out: pdfium.PdfDocument, page: pdfium.PdfPage, text: str) -> None:
    obj = raw.FPDFPageObj_NewTextObj(out.raw, b"Helvetica", TITLE_SIZE)
    data = text.encode("utf-16-le") + b"\0\0"
    buffer = (ctypes.c_ushort * (len(data) // 2)).from_buffer_copy(data)
    raw.FPDFText_SetText(obj, buffer)
    raw.FPDFPageObj_Transform(obj, 1, 0, 0, 1, MARGIN, A4_H - MARGIN - TITLE_SIZE)
    raw.FPDFPage_InsertObject(page.raw, obj)


class PageData:
    def __init__(self, src: pdfium.PdfDocument, number: int) -> None:
        page = src[number]
        self.number = number
        self.height: float = page.get_height()
        layout, names, result = classify(page)
        self.systems = len(layout)
        self.names = names
        self.items = [(k, label, box) for _, k, label, box in result]


def fits(ns: list[str], bases: list[str]) -> bool:
    return len(ns) == len(bases) and all(n == b or n not in bases for n, b in zip(ns, bases))


def band_layout(pages: list[PageData]) -> tuple[int, list[str], list[str]]:
    sizes = Counter(len(ns) for d in pages for ns in d.names)
    if not sizes:
        raise ValueError("No band-score systems found")
    size = sizes.most_common(1)[0][0]
    names: list[str] = []
    bases: list[str] = []
    for i in range(size):
        seen = Counter(ns[i] for d in pages for ns in d.names if len(ns) == size)
        common = [n for n, _ in seen.most_common()]
        clean = [n for n in common if n.strip() and n.isprintable() and "?" not in n]
        name = clean[0] if clean else ([n for n in common if n.strip()] or common)[0]
        bases.append(name)
        unique, n = name, 1
        while unique in names:
            n += 1
            unique = f"{name} ({n})"
        names.append(unique)
    return size, names, bases


def default_parts(names: list[str]) -> list[Part]:
    roles = [role(n) for n in names]
    out: list[Part] = []
    guitars = [i for i, r in enumerate(roles) if r == "guitar"]
    out += [(names[i], [i]) for i in guitars]
    if len(guitars) > 1:
        out.append(("Guitars", guitars))
    out += [(names[i], [i]) for i, r in enumerate(roles) if r == "bass"]
    for preset, wanted in PRESETS.items():
        members = [i for i, r in enumerate(roles) if r == wanted]
        if members and wanted != "guitar":
            out.append((preset, members))
    return out


def requested_parts(names: list[str], wanted: list[str]) -> list[Part]:
    out: list[Part] = []
    roles = [role(n) for n in names]
    for item in wanted:
        preset = next((k for k in PRESETS if k.lower() == item.lower()), "")
        if preset:
            item = preset
            members = [i for i, r in enumerate(roles) if r == PRESETS[preset]]
        else:
            members = [names.index(n) for n in item.split("+") if n in names]
            if len(members) != len(item.split("+")):
                members = []
        if not members:
            raise ValueError(f"Part not found: {item}. Available: {', '.join(names)}")
        if (item, members) not in out:
            out.append((item, members))
    return out


def build_part(
    src: pdfium.PdfDocument, pages: list[PageData], bases: list[str], part: Part, title: str
) -> tuple[pdfium.PdfDocument, int]:
    out = pdfium.PdfDocument.new()
    scratches: list[pdfium.PdfDocument] = []
    width = A4_W - 2 * MARGIN
    scale = width / (X1 - X0)
    current: pdfium.PdfPage | None = None
    created: list[pdfium.PdfPage] = []
    y = 0.0
    count = 0
    for data in pages:
        for k in range(data.systems):
            if not fits(data.names[k], bases):
                continue
            bands: list[tuple[set[int], list[Box]]] = []
            for label in ["header", *(f"G{i}" for i in part[1])]:
                idx = {i for i, (s, lab, _) in enumerate(data.items) if s == k and lab == label}
                bands.append((idx, [data.items[i][2] for i in sorted(idx)]))
            if not any(b[0] for b in bands[1:]):
                continue
            count += 1
            extents = [band_extent(boxes) if boxes else None for _, boxes in bands]
            total = sum((e[1] - e[0]) * scale for e in extents if e)
            if current is None or y + total > A4_H - MARGIN:
                current = out.new_page(A4_W, A4_H)
                created.append(current)
                y = MARGIN
                if len(out) == 1:
                    write_title(out, current, f"{title} - {part[0]}")
                    y += TITLE_SPACE
            for (idx, _), extent in zip(bands, extents):
                if extent is None:
                    continue
                top, bottom = extent
                scratch = strip_page(src, data.number, idx)
                scratches.append(scratch)
                xobj = scratch.page_as_xobject(0, out)
                obj = xobj.as_pageobject()
                height = (bottom - top) * scale
                matrix = (
                    pdfium.PdfMatrix()
                    .translate(-X0, -(data.height - bottom))
                    .scale(scale, scale)
                    .translate(MARGIN, A4_H - y - height)
                )
                obj.set_matrix(matrix)
                current.insert_obj(obj)
                y += height
            y += GAP
    for page in created:
        page.gen_content()
    return out, count


def parts(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(args.output)
    title = args.title or args.pdf.stem
    src = pdfium.PdfDocument(args.pdf)
    pages = [PageData(src, n) for n in range(len(src))]
    _, names, bases = band_layout(pages)
    chosen = requested_parts(names, args.part) if args.part else default_parts(names)
    if not chosen:
        raise ValueError(f"No guitar, bass, keys or drums parts in: {', '.join(names)}")
    files = [slug(name).lower() for name, _ in chosen]
    if len(set(files)) != len(files):
        raise ValueError(f"Parts share an output file name: {', '.join(n for n, _ in chosen)}")
    built = [(p, *build_part(src, pages, bases, p, title)) for p in chosen]
    args.output.mkdir(parents=True, exist_ok=False)
    entries = []
    for (name, members), doc, systems_count in built:
        path = args.output / f"{slug(name)}.pdf"
        doc.save(path)
        entries.append(
            {
                "part": name,
                "groups": [names[i] for i in members],
                "file": path.name,
                "sha256": sha256(path.read_bytes()).hexdigest(),
                "systems": systems_count,
                "pages": len(doc),
            }
        )
    write_json(
        args.output / "manifest.json",
        {
            "source": source_info(args.pdf),
            "title": title,
            "layout": names,
            "parts": entries,
            "skipped_pages": [d.number + 1 for d in pages if not d.systems],
            "skipped_systems": [
                {"page": d.number + 1, "system": k + 1, "groups": ns}
                for d in pages
                for k, ns in enumerate(d.names)
                if not fits(ns, bases)
            ],
            "review_status": "not_reviewed",
        },
    )
    print(args.output)
