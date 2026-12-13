import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from improv.theory import need

PIECES = [
    (q * f, d, flag)
    for q, d in ((4.0, 1), (2.0, 2), (1.0, 4), (0.5, 8), (0.25, 16), (0.125, 32))
    for f, flag in ((1.0, ""), (1.5, " {d}"), (2 / 3, " {tu 3}"))
]
PIECES.sort(reverse=True)
PLAIN = [p for p in PIECES if "tu" not in p[2]]
TRIPLET = [p for p in PIECES if "tu" in p[2]]
NAMES = ("c", "c#", "d", "d#", "e", "f", "f#", "g", "g#", "a", "a#", "b")


def expand(order: list[list[int]]) -> list[int]:
    return [m for a, b in order for m in range(a, b + 1)]


def voltas_of(bars: list[dict[str, Any]], start: int, end: int) -> int:
    top, k = 0, start
    while k < len(bars) and (k <= end or any(m[:5] == "volta" for m in bars[k]["marks"])):
        for m in bars[k]["marks"]:
            if m[:5] == "volta":
                top = max([top, *map(int, re.findall(r"\d+", m))])
        k += 1
    return top


def unroll(bars: list[dict[str, Any]]) -> list[list[int]]:
    seq: list[int] = []
    i, start, rep, jumped = 0, 0, 1, False
    while i < len(bars) and len(seq) < 8 * len(bars):
        marks = bars[i]["marks"]
        if "repeat_start" in marks and not jumped:
            start, rep = i, 1
        jumped = False
        volta = next((m[6:] for m in marks if m.startswith("volta:")), "")
        if volta and str(rep) not in volta.split(","):
            i += 1
            continue
        seq.append(i + 1)
        if "repeat_end" in marks:
            times = [int(m[6:]) for m in marks if m[:5] == "times"]
            if rep < max(max(times, default=2), voltas_of(bars, start, i)):
                rep, i, jumped = rep + 1, start, True
                continue
            rep, start = 1, i + 1
        i += 1
    out: list[list[int]] = []
    for m in seq:
        if out and out[-1][1] == m - 1:
            out[-1][1] = m
        else:
            out.append([m, m])
    return out


def sections(bars: list[dict[str, Any]]) -> list[str]:
    out, cur, last = [], -1, -9
    for i, b in enumerate(bars):
        if i == 0 or (({"double", "repeat_start"} & set(b["marks"])) and i - last > 1):
            cur, last = cur + 1, i
        out.append(chr(65 + cur % 26) + (str(cur // 26) if cur > 25 else ""))
    return out


def norm(sym: str) -> str:
    sym = sym.replace("♭", "b").replace("♯", "#")
    sym = re.sub(r"\(add(\d+)\)", r"add\1", sym)
    sym = re.sub(r"^([A-G][#b]?)5(?=/|$)", r"\1omit3", sym)
    return "N.C." if sym in ("(N.C)", "(N.C.)", "N.C") else sym


def beats_of(row: dict[str, Any]) -> float:
    return row["meter"][0] * 4 / row["meter"][1]


def whole(x: float) -> int | float:
    return int(x) if x == int(x) else x


def order_of(tab: dict[str, Any]) -> list[int]:
    return expand(tab["order"] or unroll(tab["bars"]))


def simile_of(row: dict[str, Any]) -> int:
    return max((p.get("of", 0) for p in row["parts"].values()), default=0)


def chart(tab: dict[str, Any]) -> tuple[dict[str, Any], list[list[Any]], list[list[Any]]]:
    bars, secs = tab["bars"], sections(tab["bars"])
    seen: Counter[int] = Counter()
    seq = order_of(tab)
    top = Counter(whole(beats_of(bars[m - 1])) for m in seq).most_common(1)[0][0]
    out: list[dict[str, Any]] = []
    fails: list[list[Any]] = []
    warns: list[list[Any]] = []
    prev = ""
    for m in seq:
        row = bars[m - 1]
        seen[m] += 1
        got = row["chords"]
        if not got and simile_of(row) and len(out) >= simile_of(row):
            got = out[-simile_of(row)]["chords"]
        chords: list[list[Any]] = []
        for sym, beat in got:
            sym = norm(sym)
            if sym.startswith("/"):
                if prev in ("", "N.C."):
                    warns.append([m, sym])
                    continue
                sym = prev.split("/")[0] + sym
            try:
                sym == "N.C." or need(sym)
            except ValueError:
                fails.append([m, sym])
                continue
            chords.append([sym, beat])
            prev = sym
        if not out and not chords:
            chords = [["N.C.", 1]]
        item = {"m": m, "pass": seen[m], "section": secs[m - 1], "key": row["key"]}
        item["chords"] = chords
        if whole(beats_of(row)) != top:
            item["meter"] = whole(beats_of(row))
        out.append(item)
    sha = tab["source"]["sha256"]
    return (
        {"meter": top, "tempo": tab["tempo"], "source": f"improv tab {sha}", "bars": out},
        fails,
        warns,
    )


def fit(q: float) -> tuple[float, int, str]:
    return next((p for p in PIECES if p[0] <= q + 0.011), PIECES[-1])


def rests(q: float) -> list[str]:
    out = []
    while q >= 0.125 - 0.011:
        value, d, flag = next(
            (p for p in TRIPLET if abs(p[0] - q) < 0.011),
            next((p for p in PLAIN if p[0] <= q + 0.011), PLAIN[-1]),
        )
        out.append(f"r.{d}{flag}")
        q -= value
    return out


def note_name(midi: int) -> str:
    return f"{NAMES[midi % 12]}{midi // 12 - 1}"


def bar_notes(row: dict[str, Any], name: str, past: list[dict[str, Any]]) -> list[list[Any]] | None:
    info = row["parts"][name]
    if info["kind"] == "simile":
        n = info["of"]
        return bar_notes(past[-n], name, past[:-n]) if len(past) >= n else None
    return info["notes"] if info["kind"] == "notes" and info["ok"] else None


def cell(n: list[Any]) -> str:
    kind = n[4] if len(n) == 5 else ""
    return f"{'-' if kind == 't' else 'x' if kind == 'x' else n[3]}.{n[2]}"


def bar_text(notes: list[list[Any]] | None, beats: float) -> str:
    groups: dict[float, list[list[Any]]] = {}
    for n in notes or []:
        if n[-1] != "g":
            groups.setdefault(n[0], []).append(n)
    out, cursor, keys = [], 1.0, sorted(groups)
    for k, b in enumerate(keys):
        end = keys[k + 1] if k + 1 < len(keys) else 1 + beats
        value, d, flag = fit(min(max(n[1] for n in groups[b]), end - b))
        cells = [cell(n) for n in sorted(groups[b], key=lambda n: n[2])]
        body = cells[0] if len(cells) == 1 else f"({' '.join(cells)})"
        out += [*rests(b - cursor), f"{body}.{d}{flag}", *rests(end - b - value)]
        cursor = end
    return " ".join(out + rests(1 + beats - cursor)) if out else " ".join(rests(beats))


def atex(tab: dict[str, Any]) -> str:
    bars, seq = tab["bars"], order_of(tab)
    secs = sections(bars)
    out = ["\\tempo " + str(tab["tempo"] or 120)]
    for k, (name, part) in enumerate(tab["parts"].items()):
        out += [f'\\track "{name.capitalize()}"', "\\staff {score tabs}"]
        out += ["\\clef F4"] * name.startswith("bass")
        out.append("\\tuning (" + " ".join(note_name(t) for t in part["tuning"]) + ")")
        lines: list[str] = []
        past: list[dict[str, Any]] = []
        meter, sec = None, None
        for m in seq:
            row = bars[m - 1]
            pre = []
            if k == 0 and row["meter"] != meter:
                pre.append("\\ts (" + " ".join(map(str, row["meter"])) + ")")
            if k == 0 and secs[m - 1] != sec:
                pre.append(f'\\section "{secs[m - 1]}"')
            meter, sec = row["meter"], secs[m - 1]
            lines.append(
                " ".join([*pre, bar_text(bar_notes(row, name, past), beats_of(row))]) + " |"
            )
            past.append(row)
        out += lines
    return "\n".join(out) + "\n"


def licks(tab: dict[str, Any]) -> list[dict[str, Any]]:
    bars, out = tab["bars"], []
    past: list[dict[str, Any]] = []
    for k, m in enumerate(order_of(tab)):
        row = bars[m - 1]
        for name in tab["parts"]:
            notes = bar_notes(row, name, past)
            hit = [n for n in notes or [] if len(n) == 4]
            starts = Counter(n[0] for n in hit)
            single = sum(1 for n in hit if starts[n[0]] == 1)
            if len(hit) >= 3 and single >= 0.8 * len(hit):
                spots = [[round((n[0] - 1) * 4), max(1, round(n[1] * 4)), n[2], n[3]] for n in hit]
                out.append({"bar": k, "part": name, "notes": spots})
        past.append(row)
    return out


def write_chart(
    tab: dict[str, Any], home: Path
) -> tuple[Path | None, list[list[Any]], list[list[Any]]]:
    data, fails, warns = chart(tab)
    if fails:
        return None, fails, warns
    target = home / "chart.json"
    old = json.loads(target.read_text()) if target.exists() else {}
    if old and not str(old.get("source", "")).startswith("improv tab "):
        target = home / "chart.tab.json"
    target.write_text(json.dumps(data, indent=1))
    return target, fails, warns
