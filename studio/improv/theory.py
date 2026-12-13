import re
from collections import namedtuple
from itertools import combinations, permutations, product

from improv.voicings import FRETS, OPEN, Kinds, comp, kinds, played

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
BASS = (23, 28, 33, 38, 43)
SHAPE = {"": [0, 4, 7], "maj": [0, 4, 7], "m": [0, 3, 7], "-": [0, 3, 7], "dim": [0, 3, 6]}
SHAPE |= {"7": [0, 4, 7, 10], "m7": [0, 3, 7, 10], "M7": [0, 4, 7, 11], "maj7": [0, 4, 7, 11]}
SHAPE["add9"] = [0, 2, 4, 7]
SHAPE |= {"aug": [0, 4, 8], "sus4": [0, 5, 7], "sus2": [0, 2, 7], "7sus4": [0, 5, 7, 10]}
SHAPE["omit3"] = [0, 7]
SHAPE |= {"6": [0, 4, 7, 9], "m6": [0, 3, 7, 9], "dim7": [0, 3, 6, 9]}
ALTER = {"9": 2, "b9": 1, "#9": 3, "11": 5, "#11": 6, "13": 9, "b5": 6, "#5": 8, "b13": 8, "M7": 11}
MAJOR = ((2, "m7"), (4, "m7"), (5, "maj7"), (7, "7"), (9, "m7"), (11, "m7(b5)"))
MIXO = ((2, "m7"), (4, "m7(b5)"), (5, "maj7"), (7, "m7"), (9, "m7"), (10, "maj7"))
MINOR = ((2, "m7(b5)"), (3, "maj7"), (5, "m7"), (7, "m7"), (8, "maj7"), (10, "7"))


Chord = namedtuple("Chord", "root bass third pcs guide")
Detour = namedtuple("Detour", "method level chords score")


def pc(name: str) -> int:
    return (NAMES.index(name[0]) + name[1:].count("#") - name[1:].count("b")) % 12


def parse(symbol: str) -> Chord | None:
    return None if symbol == "N.C." else need(symbol)


def need(symbol: str) -> Chord:
    if not (m := re.fullmatch(r"([A-G][#b]?)(\w*?)(?:\(([^)]*)\))?(?:/([A-G][#b]?))?", symbol)):
        raise ValueError(f"Unknown chord symbol: {symbol}")
    name, form, inner, bass = m.groups()
    ivs = set(SHAPE[form])
    third = min(ivs & {3, 4} or ivs & {5} or ivs & {2} or {7})
    for a in filter(None, (inner or "").split(",")):
        ivs -= {10} if a == "M7" else {7} if a in ("b5", "#5", "b13") else set()
        ivs.add(ALTER[a])
    root = pc(name)
    seventh = ivs & {10, 11} or ({9} if {3, 6, 9} <= ivs else set())
    guide = {third} | (seventh or {0})
    pcs, tones = (frozenset((root + i) % 12 for i in x) for x in (ivs, guide))
    return Chord(root, pc(bass) if bass else root, (root + third) % 12, pcs, tones)


def scale(key: str) -> frozenset[int]:
    steps = (0, 2, 3, 5, 7, 8, 10) if key.endswith("m") else (0, 2, 4, 5, 7, 9, 11)
    return frozenset((pc(key.rstrip("m")) + s) % 12 for s in steps)


def chord_scale(key: str, symbol: str) -> frozenset[int]:
    chord = need(symbol)
    notes, r = scale(key), chord.root
    drop = set()
    for p in chord.pcs - notes:
        drop.add((p + 1) % 12)
        if (p - r) % 12 in (4, 11) or (p == r and (r + 10) % 12 in chord.pcs):
            drop.add((p - 1) % 12)
    return frozenset((notes - drop) | chord.pcs)


def group(chords: list[tuple[str, float]], key: str, target: str | None) -> dict:
    live = [(s, b) for s, b in chords if s != "N.C."]
    tot = sum(b for _, b in live)
    cs = [need(s) for s, _ in live]
    scales = [chord_scale(key, s) for s, _ in live]

    def share(pcs: list[frozenset[int]], p: int) -> float:
        return sum(b for (_, b), x in zip(live, pcs) if p in x) / (tot or 1)

    safe = frozenset.intersection(*scales) if live else frozenset()
    if len(safe) < 4:
        safe = frozenset(p for p in range(12) if live and share(scales, p) >= 0.75)
    tones = [c.pcs for c in cs]
    anchors = sorted((p for p in safe if share(tones, p) >= 0.5), key=lambda p: -share(tones, p))

    def dist(a: int, b: int) -> int:
        return min((a - b) % 12, (b - a) % 12)

    def bias(c: Chord, p: int) -> float:
        return 0 if p == c.third else 1e-3

    best: dict[int, tuple[float, list[int]]] = {}
    for n, c in enumerate(cs):
        opts = sorted(c.guide or c.pcs)
        if n == 0:
            best = {p: (bias(c, p), [p]) for p in opts}
            continue
        best = {
            p: (v + dist(q, p) + bias(c, p), path + [p])
            for p in opts
            for q, (v, path) in [min(best.items(), key=lambda kv: kv[1][0] + dist(kv[0], p))]
        }
    goal = need(target) if target and target != "N.C." else None
    tg = sorted(goal.guide or goal.pcs) if goal else []
    path = (
        min(best.values(), key=lambda x: x[0] + min((dist(x[1][-1], g) for g in tg), default=0))[1]
        if best
        else []
    )
    land = (
        min(tg, key=lambda g: (dist(path[-1], g), g != goal.third), default=None)
        if goal and path
        else None
    )
    beat, line = 0.0, []
    names = iter(path)
    for s, b in chords:
        if s != "N.C.":
            line.append((next(names), round(beat, 6)))
        beat += b
    return {"safe": sorted(safe), "anchors": anchors, "line": line, "land": land}


def positions(
    pcs: frozenset[int], lo: int, hi: int, open: tuple[int, ...] = OPEN
) -> list[tuple[int, int]]:
    return [
        (s, f) for s in range(len(open)) for f in range(lo, hi + 1) if (open[s] + f) % 12 in pcs
    ]


def boxes(key: str, open: tuple[int, ...] = OPEN) -> list[list[tuple[int, int]]]:
    root = pc(key.rstrip("m")) + (0 if key.endswith("m") else 9)
    degrees = [(root + i) % 12 for i in (0, 3, 5, 7, 10)]
    spans = [range(lo - 1, lo + 4) for lo in ((d - open[0]) % 12 or 12 for d in degrees)]
    cols = [[[g for g in sp if (o + g) % 12 in degrees][:2] for o in open] for sp in spans]
    return [[(s, f) for s, fs in enumerate(col) for f in fs] for col in cols]


def fret_grips(
    strings: tuple[int, ...], allowed: list, want: set[int], span: int = 2
) -> list[tuple[int | None, ...]]:
    out = []
    for lo in range(1, 20):
        opts = [
            [
                f
                for f in ((0,) if lo <= 2 else ()) + (*range(lo, lo + span + 1),)
                if (OPEN[s] + f) % 12 in a
            ]
            for s, a in zip(strings, allowed)
        ]
        for frets in product(*opts):
            if {(OPEN[s] + f) % 12 for s, f in zip(strings, frets)} == want:
                played = dict(zip(strings, frets))
                out.append(tuple(played.get(s) for s in range(6)))
    return out


def _legacy_grip_kinds(symbol: str, key: str, span: int = 2) -> Kinds:
    chord = need(symbol)
    found: Kinds = {}
    r, ivs = chord.root, {(p - chord.root) % 12: p for p in chord.pcs}
    third = next(ivs[i] for i in (4, 3, 5, 2, 7) if i in ivs)
    fifth = next(ivs[i] for i in (7, 6, 8) if i in ivs)
    sevths = (10, 11) + ((9,) if {3, 6, 9} <= set(ivs) else ())
    sev = next((ivs[i] for i in sevths if i in ivs), None)

    def add(
        family: str, strings: tuple[int, ...], allowed: list, want: set[int], size: int = 0
    ) -> None:
        if len(want) == (size or len(strings)):
            for frets in fret_grips(strings, allowed, want, span):
                found.setdefault((family, frets), None)

    for tri in [(3, 4, 5), (2, 3, 4)]:
        add("triad", tri, [{r, third, fifth}] * 3, {r, third, fifth})
    if len(chord.pcs) == 2:
        for s in (0, 1, 2):
            add("power", (s, s + 1), [{r}, {fifth}], {r, fifth})
    if sev is not None:
        core, minor = {r, third, fifth, sev}, third == (r + 3) % 12
        steps = [2, 5] if minor else [1, 2, 3, 8, 9] if sev == (r + 10) % 12 else [2]
        tones = [t for i in steps if (t := (r + i) % 12) in chord_scale(key, symbol)]
        for strings in [(2, 3, 4, 5), (1, 2, 3, 4)]:
            add("drop2", strings, [core] * 4, core)
            for t, base in product(tones, (r, fifth)):
                want = {third, sev, t, base}
                add("funk", strings, [want] * 4, want)
        for s, (a, b) in product((0, 1), ((1, 2), (2, 3))):
            for x, y in ((third, sev), (sev, third)):
                add("shell", (s, s + a, s + b), [{r}, {x}, {y}], {r, third, sev})
    bass, minor = chord.bass, third == (r + 3) % 12
    sus = not ivs.keys() & {3, 4}
    tens = {(r + 2) % 12}
    if minor or sus:
        tens.add((r + 5) % 12)
    if not minor and not sus:
        tens.add((r + 9) % 12)
    scl = chord_scale(key, symbol)
    if sev is not None:
        pair = (third, sev)
    else:
        pair = (third, fifth) if bass == r else (r, fifth if bass == third else third)
    pair = (fifth, r) if third == fifth else pair
    pair = tuple(r if p == bass else p for p in pair)
    used = {bass, *pair}
    layouts = [
        (s, g1, g2, t)
        for s, t in product((0, 1, 2), range(3, 6))
        for g1, g2 in combinations(range(s + 1, t), 2)
        if g1 - s < 3 and g2 - g1 == 1 and t - g2 == 1
    ]
    kinds = [
        ("ct", (chord.pcs - used) & scl),
        ("ten", (tens & scl) - used),
        ("dbl", {p for p in (r, fifth, third) if p in used}),
    ]
    for kind, tier in kinds:
        for top, lay, (x, y) in product(sorted(tier), layouts, (pair, pair[::-1])):
            before = len(found)
            want = {bass, x, y, top}
            add("top", lay, [{bass}, {x}, {y}, {top}], want, len(want))
            for key_ in list(found)[before:]:
                midi = [OPEN[q] + f for q, f in enumerate(key_[1]) if f is not None]
                if kind == "dbl" and (max(midi) % 12 != top or midi.count(max(midi)) > 1):
                    del found[key_]
                else:
                    found[key_] = kind
    if len({bass, *pair}) == 3:
        for s, (g1, g2) in product((0, 1, 2), combinations(range(1, 6), 2)):
            if g1 > s and g1 - s < 3 and g2 - g1 == 1:
                for x, y in (pair, pair[::-1]):
                    before = len(found)
                    add("top", (s, g1, g2), [{bass}, {x}, {y}], {bass, x, y})
                    for key_ in list(found)[before:]:
                        found[key_] = "sh3"
    return found


def grip_source(symbol: str, key: str) -> str:
    """Classify Comp selection without adding provenance to the map wire format."""
    return comp(need(symbol), "/" in symbol)[0]


def grip_counts(song_map: dict) -> dict[str, int]:
    """Count chart occurrences, excluding N.C. and the separate detour bank."""
    counts = {"exact": 0, "subset": 0, "legacy": 0}
    for row in song_map["chords"]:
        if row["symbol"] != "N.C.":
            counts[grip_source(row["symbol"], row["key"])] += 1
    return counts


def grip_kinds(symbol: str, key: str) -> Kinds:
    chord = need(symbol)
    source, shapes = comp(chord, "/" in symbol)
    if source != "legacy":
        return kinds(shapes, chord.bass)
    found: Kinds = {}
    # Some non-chord basses (e.g. Dm/F#) need a fourth fret of reach.
    for span in (2, 3):
        for (family, frets), kind in _legacy_grip_kinds(symbol, key, span).items():
            midi = [o + f for o, f in zip(OPEN, frets) if f is not None]
            pcs = {m % 12 for m in midi}
            if min(midi) % 12 == chord.bass and chord.guide <= pcs <= chord.pcs | {chord.bass}:
                found[family, frets] = kind
        if found:
            break
    return found


def grips(symbol: str, key: str) -> list[tuple[str, tuple[int | None, ...]]]:
    return list(grip_kinds(symbol, key))


def grip_rows(symbol: str, key: str) -> list[dict]:
    return [
        {"family": f, "frets": list(g)} | ({"kind": k} if f == "top" else {})
        for (f, g), k in grip_kinds(symbol, key).items()
    ]


def played_source(symbol: str, notes: list[int]) -> str:
    return played(need(symbol), frozenset(n % 12 for n in notes))[0]


def played_rows(symbol: str, notes: list[int]) -> list[dict]:
    _, matches = played(need(symbol), frozenset(n % 12 for n in notes))
    return [{"family": "played", "frets": list(g), "kind": k} for g, k in matches]


def block_path(key: str, home: int, chords: list[str], open: tuple[int, ...] = OPEN) -> list[int]:
    frets = [[f for _, f in b] for b in boxes(key, open)]
    cov = [{(o + f) % 12 for o in open for f in range(min(fs), max(fs) + 1)} for fs in frets]
    k, path = min(range(5), key=lambda j: abs(min(frets[j]) - home)), []
    for symbol in chords:
        if symbol == "N.C.":
            path.append(k)
            continue
        guide = need(symbol).guide
        if not guide <= cov[k]:
            k = min((j for j in range(5) if guide <= cov[j]), key=lambda j: abs(j - k), default=k)
        path.append(k)
    return path


def walk(current: str, target: str, beats: float, level: int, key: str) -> list[tuple[int, float]]:
    c, r = need(current), need(target).root
    fifth = next(p for i in (7, 6, 8) if (p := (c.root + i) % 12) in c.pcs)
    n = max(1, int(round(beats, 6)))
    last = round(beats - n + 1, 6)
    pat = ((c.bass, c.third, fifth, c.third) * n)[:n]
    above = min(scale(key) - {r}, key=lambda p: (p - r) % 12)
    tail: dict[int, list[tuple[int, float]]] = {
        1: [(pat[-1], last)],
        2: [((r + 7) % 12, last)],
        3: [((r - 1) % 12, last)],
    }
    tail[4] = [(above, last / 2), ((r - 1) % 12, last / 2)]
    return [(p, 1) for p in pat[:-1]] + tail[level] if n > 1 else [(pat[0], last)]


def fill(current: str, target: str, key: str, start: int) -> list[tuple[int, float]]:
    c = need(current)
    down = sorted(c.pcs, key=lambda p: (c.root - p) % 12)
    return [(down[(start + i) % len(down)], 0.5) for i in range(3)] + [
        ((need(target).root - 1) % 12, 0.5)
    ]


def place(
    line: list[tuple[int, float]], window: tuple[int, int], prev: int = 0
) -> list[tuple[int, int, float]]:
    out = []
    for p, beats in line:
        found = positions(frozenset([p]), *window, open=BASS)
        s, f = min(
            found or positions(frozenset([p]), 0, FRETS, open=BASS),
            key=lambda sf: abs(BASS[sf[0]] + sf[1] - prev),
        )
        out.append((s, f, beats))
        prev = BASS[s] + f
    return out


def detours(current: str, target: str, beats: float, spb: float, key: str = "") -> list[Detour]:
    beats = round(beats, 6)
    cur, tgt = need(current), need(target)
    t, minor = tgt.root, (tgt.third - tgt.root) % 12 == 3
    half = minor and (t + 6) % 12 in tgt.pcs
    if (half and len(tgt.pcs) == 3) or tgt.third == (t + 7) % 12:
        return []
    dom = not minor and (t + 10) % 12 in tgt.pcs
    minlen = 4 if 2 * spb < 0.9 else 2
    n = int(beats // minlen)
    rel = (t + 3, "m" if half else "maj7") if minor else (t - 3, "m7")
    table = MINOR if minor else MIXO if dom else MAJOR
    modes = [(t + i, q) for i, q in table if (t + i - rel[0]) % 12]
    if key and tgt.pcs <= scale(key):
        modes = [c for c in modes if need(NAMES[c[0] % 12] + c[1]).pcs <= scale(key)]
    shared = {c: len(need(NAMES[c[0] % 12] + c[1]).pcs & tgt.pcs) for c in modes}
    dia = max(modes, key=lambda c: (shared[c], -c[0]), default=None)
    side = ("m7(b5)" if half else "m7") if minor else "maj7"
    plans = [
        ("diatonic", 1, 1, [dia] if dia and shared[dia] > 1 else []),
        ("relative", 1, 1, [rel]),
        ("secondary", 2, 5, [(t + 7, "7")]),
        ("ii-V", 2, 5, [(t + 2, "m7(b5)" if minor else "m7"), (t + 7, "7")]),
        ("tritone", 3, 4, [(t + 1, "7")]),
        ("backdoor", 3, 4, [] if minor else [(t + 5, "m7"), (t + 10, "7")]),
        ("side-slip", 4, 2, [] if dom else [(t + 1, side)]),
        ("fourths", 4, 3, [(t + 7 - 5 * j, "7") for j in reversed(range(n))] * (n > 1)),
    ]
    found = []
    for method, level, weight, pairs in plans:
        names = [NAMES[r % 12] + q for r, q in pairs]
        chords = [need(c) for c in names]
        same = all(c.root == cur.root and c.pcs <= cur.pcs for c in chords)
        if same or beats < minlen * len(pairs):
            continue
        each = beats / len(pairs)
        near = [
            p not in cur.pcs and any((p + d) % 12 in cur.pcs for d in (-1, 1))
            for c in chords
            for p in c.pcs
        ]
        voice = min(
            sum(abs((a - b + 6) % 12 - 6) for a, b in zip(sorted(chords[-1].guide), perm))
            for perm in permutations(sorted(tgt.guide))
        )
        score = 2 * weight - 0.5 * each * sum(near) - 0.25 * voice
        found.append(Detour(method, level, [(c, each) for c in names], score))
    return sorted(found, key=lambda d: -d.score)
