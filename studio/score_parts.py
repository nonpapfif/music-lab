from __future__ import annotations

import argparse
import ctypes
import itertools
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

X0, X1 = 30.0, 565.0
PAD = 2.0
A4_W, A4_H = 595.28, 841.89
MM = 72 / 25.4
MARGIN = 12 * MM
GAP = 5 * MM
TITLE_SIZE = 14.0
TITLE_SPACE = 24.0

Box = tuple[float, float, float, float]
Staff = tuple[float, float, int]
Group = tuple[float, float, str]
Classified = tuple[Any, int, str, Box]


def staves(boxes: list[Box]) -> list[Staff]:
    ys = sorted({round(b[1], 2) for b in boxes if b[2] - b[0] > 100 and b[3] - b[1] < 1.5})
    out: list[list[float]] = []
    for y in ys:
        if out and y - out[-1][-1] < 4:
            out[-1].append(y)
        else:
            out.append([y])
    return [(s[0], s[-1] + 1, len(s)) for s in out]


def systems(st: list[Staff]) -> list[list[Staff]]:
    bass = [i for i, s in enumerate(st) if s[2] == 4]
    cuts = [0]
    for a, b in itertools.pairwise(bass):
        nxt = next(i for i in range(a + 1, b) if st[i][2] == 6)
        cuts.append(max(range(a + 1, nxt), key=lambda i: st[i][0] - st[i - 1][1]))
    return [st[p:q] for p, q in zip(cuts, cuts[1:] + [len(st)])]


def groups(system: list[Staff]) -> list[Group]:
    out: list[Group] = []
    i, eg = 0, 0
    while i < len(system):
        s = system[i]
        if i + 1 < len(system) and system[i + 1][2] in (4, 6):
            t = system[i + 1]
            eg += t[2] == 6
            out.append((s[0], t[1], f"E.G.{eg}" if t[2] == 6 else "E.B."))
            i += 2
        else:
            out.append((s[0], s[1], f"g{i}"))
            i += 1
    return out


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


def classify(page: Any) -> tuple[list[list[Group]], list[Classified]]:
    height = page.get_height()
    objs = [o for o in page.get_objects(max_depth=10) if o.type != raw.FPDF_PAGEOBJ_FORM]
    boxes: list[Box] = []
    for o in objs:
        x0, b, x1, t = o.get_bounds()
        boxes.append((x0, height - t, x1, height - b))
    layout = [groups(sy) for sy in systems(staves(boxes))]
    if not any(g[2] == "E.B." for gs in layout for g in gs):
        return [], []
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
        if not below or below[0][2][0] == "g" or labels[word[0]] == below[0][2]:
            continue
        if all(cb[r][2] - cb[r][0] > 6 and cb[r][3] - cb[r][1] < 3 for r in word):
            continue
        g = below[0]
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
                    & (pool[:, 1] > g[0])
                )
            )
        if hits * 2 >= len(members):
            for r in word:
                labels[r] = g[2]
    staff_left = min(boxes[i][0] for i in np.flatnonzero(is_staff))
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
        if label == "header" and x1 < staff_left:
            label = first[2]
        result.append((o, k, label, boxes[i]))
    return layout, result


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
        layout, result = classify(page)
        self.systems = len(layout)
        self.groups = [g[2] for gs in layout for g in gs]
        self.items = [(k, label, box) for _, k, label, box in result]


def part_names(pages: list[PageData]) -> list[str]:
    names: list[str] = []
    for data in pages:
        for label in data.groups:
            if (label.startswith("E.G.") or label == "E.B.") and label not in names:
                names.append(label)
    return names


def build_part(
    src: pdfium.PdfDocument, pages: list[PageData], part: str, title: str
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
            bands: list[tuple[set[int], list[Box]]] = []
            for label in ("header", part):
                idx = {i for i, (s, lab, _) in enumerate(data.items) if s == k and lab == label}
                bands.append((idx, [data.items[i][2] for i in sorted(idx)]))
            if not bands[1][0]:
                continue
            count += 1
            extents = [band_extent(boxes) if boxes else None for _, boxes in bands]
            total = sum((e[1] - e[0]) * scale for e in extents if e)
            if current is None or y + total > A4_H - MARGIN:
                current = out.new_page(A4_W, A4_H)
                created.append(current)
                y = MARGIN
                if len(out) == 1:
                    write_title(out, current, f"{title} - {part}")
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
    skipped = [d.number + 1 for d in pages if not d.systems]
    if len(skipped) == len(pages):
        raise ValueError("No band-score systems with tablature found")
    found = part_names(pages)
    wanted = args.part or found
    missing = [p for p in wanted if p not in found]
    if missing:
        raise ValueError(f"Part not found: {', '.join(missing)}. Available: {', '.join(found)}")
    built = [(p, *build_part(src, pages, p, title)) for p in found if p in wanted]
    args.output.mkdir(parents=True, exist_ok=False)
    entries = []
    for name, doc, systems_count in built:
        path = args.output / f"{name.replace('.', '')}.pdf"
        doc.save(path)
        entries.append(
            {
                "part": name,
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
            "parts": entries,
            "skipped_pages": skipped,
            "review_status": "not_reviewed",
        },
    )
    print(args.output)
