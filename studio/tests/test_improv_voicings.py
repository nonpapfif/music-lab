"""Check the public map against raw source shapes, not the runtime placement index."""

import json
from importlib.resources import files
from itertools import pairwise
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest

from improv import theory
from improv.song import build
from improv.theory import (
    grip_counts,
    grip_kinds,
    grip_rows,
    grip_source,
    need,
    played_rows,
    played_source,
)

TUNING = (40, 45, 50, 55, 59, 64)
ROOTS = ["C", "Db", "D", "D#", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
Frets = tuple[int | None, ...]
Origins = dict[Frets, set[tuple[int, str, frozenset[int]]]]

# Chart spelling -> sourced quality. The chart parser uses parenthesized extensions.
QUALITIES = {
    "": "major",
    "m": "minor",
    "dim": "dim",
    "aug": "aug",
    "sus2": "sus2",
    "sus4": "sus4",
    "omit3": "5",
    "6": "6",
    "m6": "m6",
    "6(9)": "6/9",
    "m6(9)": "m6/9",
    "add9": "add9",
    "m(9)": "madd9",
    "(11)": "add11",
    "M7": "maj7",
    "7": "7",
    "m7": "m7",
    "m7(b5)": "m7b5",
    "dim7": "dim7",
    "m(M7)": "mMaj7",
    "7sus4": "7sus4",
    "7(9)": "9",
    "M7(9)": "maj9",
    "m7(9)": "m9",
    "7sus4(9)": "9sus4",
    "7(9,11)": "11",
    "m7(9,11)": "m11",
    "7(9,11,13)": "13",
    "M7(9,11,13)": "maj13",
    "m7(9,11,13)": "m13",
    "7sus4(9,13)": "13sus4",
    "M7(#11)": "maj7#11",
    "7(b5)": "7b5",
    "7(#5)": "7#5",
    "7(b9)": "7b9",
    "7(#9)": "7#9",
    "7(#11)": "7#11",
    "7(b13)": "7b13",
    "7(b9,b13)": "7b9b13",
    "7(#9,b13)": "7#9b13",
    "7(#5,#9)": "7#5#9",
    "7(b9,11,13)": "13b9",
    "7(9,#11,13)": "13#11",
    "7(9,#11)": "9#11",
    "M7(#5)": "maj7#5",
    "M7(b5)": "maj7b5",
}


def midi(frets: Frets) -> list[int]:
    return [o + f for o, f in zip(TUNING, frets, strict=True) if f is not None]


def interval(degree: str) -> int:
    step = (int(degree.lstrip("b#")) - 1) % 7
    return ((0, 2, 4, 5, 7, 9, 11)[step] + degree.count("#") - degree.count("b")) % 12


@pytest.fixture(scope="module")
def library() -> list[dict]:
    return json.loads(files("improv").joinpath("voicings.json").read_text(encoding="utf-8"))


def test_packaged_shapes_keep_provenance_and_agree_with_declared_omissions(
    library: list[dict],
) -> None:
    assert len({r["id"] for r in library}) == len(library) >= 835
    assert set(QUALITIES.values()) | {"7alt"} <= {r["quality"] for r in library}
    for row in library:
        assert row["sources"] and all(urlsplit(url).hostname for url in row["sources"])
        phase, shape = row["anchor"]["root_pc_at_zero"], tuple(row["shape"])
        assert min(f for f in shape if f is not None) == 0
        if row["movable"]:
            assert row["open_key"] is None
        else:
            assert phase == theory.pc(row["open_key"])
        assert set(row["omissions"]) <= set(row["formula"])
        declared = set(row["formula"]) - set(row["omissions"])
        assert {(m - phase) % 12 for m in midi(shape)} == {interval(d) for d in declared}, row["id"]


@pytest.fixture(scope="module")
def origins(library: list[dict]) -> Origins:
    # Expand the small, checked-in catalog independently of the runtime selector.
    index: Origins = {}
    for row in library:
        formula = frozenset(interval(d) for d in row["formula"])
        offsets = range(1, 23) if row["movable"] else (0,)
        for offset in offsets:
            frets = tuple(None if f is None else f + offset for f in row["shape"])
            if max(f or 0 for f in frets) <= 22:
                root = (row["anchor"]["root_pc_at_zero"] + offset) % 12
                index.setdefault(frets, set()).add((root, row["quality"], formula))
    return index


def checked_frets(row: dict) -> Frets:
    family, frets = row["family"], tuple(row["frets"])
    assert family in {"top", "triad", "drop2", "shell", "funk", "power", "played"}
    if family == "top":
        assert row["kind"] in {"ct", "ten", "dbl", "sh3"}
    elif family == "played":
        assert row["kind"] in {"full", "thin"}
    else:
        assert "kind" not in row
    assert len(frets) == 6 and all(f is None or type(f) is int and 0 <= f <= 22 for f in frets)
    strings = [i for i, f in enumerate(frets) if f is not None]
    assert len(strings) >= 2 and strings[1] - strings[0] <= 2
    assert all(b - a == 1 for a, b in pairwise(strings[1:]))
    return frets


@pytest.mark.parametrize(("root", "name"), list(enumerate(ROOTS)))
def test_comp_quality_uses_only_real_placements_in_every_key(
    root: int, name: str, origins: Origins
) -> None:
    for suffix, quality in QUALITIES.items():
        symbol = name + suffix
        rows = grip_rows(symbol, name)
        assert rows and grip_source(symbol, name) == "exact", symbol
        chord = need(symbol)
        intervals = {(p - root) % 12 for p in chord.pcs}
        found = set()
        for row in rows:
            frets = checked_frets(row)
            notes = midi(frets)
            assert {m % 12 for m in notes} <= chord.pcs, (symbol, frets)
            if row["family"] == "top":
                assert min(notes) % 12 == root, (symbol, frets)
            matches = {q for r, q, formula in origins[frets] if r == root and intervals <= formula}
            assert matches, (symbol, frets)
            found.update(matches)
        assert quality in found, (symbol, found)


def test_open_position_is_fixed_and_movable_shapes_reach_the_last_fret() -> None:
    c = {tuple(r["frets"]) for r in grip_rows("C", "F#")}
    assert (None, 3, 2, 0, 1, 0) in c
    assert all(r["frets"] != [None, 3, 2, 0, 1, 0] for r in grip_rows("Db", "C"))
    assert (20, 22, 22, 21, 20, 20) in c
    # The same G7 shell on strings 6/4/3, in both reachable Bb octaves.
    bb = grip_kinds("Bb7", "Eb")
    for base in (6, 18):
        assert ("shell", (base, None, base, base + 1, None, None)) in bb


def test_secondary_funk_and_rootless_fragments_remain_available() -> None:
    am7 = grip_kinds("Am7", "C")
    assert ("drop2", (None, None, 5, 5, 5, 5)) in am7
    assert ("funk", (None, None, 5, 5, 5, 5)) in am7
    # D, F#, B are the published rootless b7/9/5 fragment for E9.
    assert ("funk", (None, None, None, 7, 7, 7)) in grip_kinds("E7(9)", "A")


@pytest.mark.parametrize(("root", "name"), list(enumerate(ROOTS)))
def test_slash_bass_is_the_lowest_midi_pitch_not_just_a_chord_tone(
    root: int, name: str, origins: Origins
) -> None:
    bass = (root + 4) % 12
    symbol = f"{name}7/{ROOTS[bass]}"
    rows = grip_rows(symbol, "C")
    assert rows and grip_source(symbol, "C") == "exact"
    for row in rows:
        frets = checked_frets(row)
        assert any(r == root and q == "7" for r, q, _ in origins[frets])
        assert min(midi(frets)) % 12 == bass


@pytest.mark.parametrize(
    ("symbol", "tier", "bass", "required", "size"),
    [
        ("A/B", "subset", 11, {9, 1, 4}, 4),
        ("GM7/A", "subset", 9, {7, 11, 2, 6}, 5),
        ("Em7(b5)/A", "subset", 9, {7, 2}, 4),
        ("B7(9,13)/D#", "exact", 3, {3, 9, 1, 8}, 4),
        ("D#7(#9,b13)", "exact", None, {7, 1, 6, 11}, None),
        ("G#m7(11)", "exact", None, {6, 1}, None),
    ],
)
def test_extensions_and_closest_subsets_keep_required_notes_without_foreign_tones(
    symbol: str, tier: str, bass: int | None, required: set[int], size: int | None, origins: Origins
) -> None:
    rows = grip_rows(symbol, "G#m")
    assert rows and grip_source(symbol, "G#m") == tier
    chord = need(symbol)
    for row in rows:
        frets = checked_frets(row)
        assert frets in origins
        notes = midi(frets)
        actual = {n % 12 for n in notes}
        assert required <= actual <= chord.pcs | {chord.bass}
        if bass is not None:
            assert min(notes) % 12 == bass
        if size is not None:
            assert len(actual) == size


def test_count_occurrences_and_exhaust_the_library_before_using_legacy(
    monkeypatch: pytest.MonkeyPatch, origins: Origins
) -> None:
    legacy = Mock(wraps=theory._legacy_grip_kinds)
    monkeypatch.setattr(theory, "_legacy_grip_kinds", legacy)
    bars = [
        {"m": i, "section": "A", "key": "C", "chords": [[s, 1]]}
        for i, s in enumerate(["C", "C", "N.C.", "A/B", "C/F#", "C/F#"], 1)
    ]
    result = build({"meter": 4, "bars": bars}, [[1, 0.0], [7, 12.0]])
    assert grip_counts(result) == {"exact": 2, "subset": 1, "legacy": 2}
    assert result["chords"][2]["grips"] == []
    assert {c.args[0] for c in legacy.call_args_list} == {"C/F#"}
    assert result["grip_bank"]
    for rows in result["grip_bank"].values():
        assert rows and all(checked_frets(r) in origins for r in rows)
    # C major over F# has no sourced subset. Legacy may not leak ordinary C inversions.
    rows = result["chords"][-1]["grips"]
    assert rows
    for row in rows:
        notes = midi(checked_frets(row))
        assert min(notes) % 12 == 6
        assert {0, 4, 6} <= {n % 12 for n in notes} <= {0, 4, 6, 7}


@pytest.mark.parametrize("symbol", ["Cmaj7/A#", "Dm/F#"])
def test_legacy_exhaustion_preserves_the_slash_bass_and_guides(symbol: str) -> None:
    # The original three-fret search returns no legal grip for either slash chord.
    chord = need(symbol)
    rows = grip_rows(symbol, "C")
    assert rows and grip_source(symbol, "C") == "legacy"
    for row in rows:
        notes = midi(checked_frets(row))
        assert min(notes) % 12 == chord.bass
        assert chord.guide <= {m % 12 for m in notes} <= chord.pcs | {chord.bass}


@pytest.mark.parametrize(
    ("symbol", "notes", "tier", "overlap"),
    [
        ("C", [67, 48, 52, 55, 60], "exact", 3),
        ("C", [48, 52, 55, 59], "exact", 4),
        ("A/B", [47, 57, 61, 64], "exact", 4),
        ("A/B", [52, 57, 61, 64], "overlap", 3),
        ("C", [48, 49, 52, 55], "overlap", 3),
        ("C", [48, 49, 51, 52, 55, 56], "overlap", 4),
    ],
)
def test_played_prefers_exact_then_best_overlap_without_foreign_tones(
    symbol: str, notes: list[int], tier: str, overlap: int, origins: Origins
) -> None:
    heard = {n % 12 for n in notes}
    chord = need(symbol)
    rows = played_rows(symbol, notes)
    assert rows and played_source(symbol, notes) == tier
    assert rows == played_rows(symbol, list(reversed(notes)))
    for row in rows:
        frets = checked_frets(row)
        assert row["family"] == "played" and frets in origins
        sounding = midi(frets)
        assert min(sounding) % 12 == chord.bass
        assert max(sounding[:-1]) < sounding[-1]
        actual = {n % 12 for n in sounding}
        assert actual <= heard | chord.pcs | {chord.bass}
        assert len(actual & heard) == overlap
        if tier == "exact":
            assert actual == heard


def test_no_played_grip_from_silence_bass_alone_or_unsourced_fingering() -> None:
    for symbol, notes in [("C", []), ("C", [48, 60]), ("C/F#", [48, 52, 55])]:
        assert played_rows(symbol, notes) == []
        assert played_source(symbol, notes) == "none"


@pytest.mark.parametrize(
    ("symbol", "shape"),
    [
        ("GM7/A", "x00002"),
        ("A/B", "x22220"),
        ("Em7/A", "x00000"),
        ("Ebm7/Ab", "411122"),
        ("Comit3", "x3x01x"),
        ("Dbomit3", "x4x12x"),
        ("Fm", "xx3114"),
        ("Fm7", "131114"),
    ],
)
def test_documented_open_and_closed_options_preserve_all_requested_notes(
    symbol: str, shape: str, origins: Origins
) -> None:
    chord = need(symbol)
    frets = tuple(None if x == "x" else int(x) for x in shape)
    assert frets in origins
    assert ("top", frets) in grip_kinds(symbol, "C")
    assert min(midi(frets)) % 12 == chord.bass
    assert {n % 12 for n in midi(frets)} == chord.pcs | {chord.bass}


def test_browser_plans_phrases_without_relaxing_slashes_or_played() -> None:
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("Need Node to exercise the browser's guitar selector")
    symbols = [
        "N.C.",
        "B/F#",
        "GM7/A",
        "A/B",
        "N.C.",
        "B/F#",
        "N.C.",
        "Em7/A",
        "N.C.",
        "Abm",
        "Gm",
        "Am",
        "N.C.",
        "N.C.",
        "C#m7",
        "D#7",
        "N.C.",
    ]
    chart = []
    for symbol in symbols:
        rows = []
        if symbol != "N.C.":
            rows = grip_rows(symbol, "C") + played_rows(symbol, list(need(symbol).pcs))
        chart.append({"symbol": symbol, "grips": rows})

    # Use the shipped SQ assignment, parser and selectors with one fixed Position.
    html = files("improv").joinpath("web", "index.html").read_text(encoding="utf-8")
    script = (
        html[html.index("const N=['C'") : html.index("const au=")]
        + html[html.index("const mean=g=>") : html.index("const dia=")]
        + """
        const C=JSON.parse(require('fs').readFileSync(0,'utf8'));
        const idx=()=>0,B=[],boxAt=()=>0,BOX=[{lo:0,hi:3}],FAM=['top'];
        function run(f) {fam=f;let SQ;const P=false;
        """
        + html[html.index("let p;SQ=P?") : html.index("UQ=C.map")]
        + """
        return SQ}
        let fam;
        const options=guitarPool(C[3],BOX[0]).map(x=>x.g.frets);
        console.log(JSON.stringify([run(null),run('played'),run('top'),run(null),options]));
        """
    )
    result = subprocess.run(
        [node, "-e", script], input=json.dumps(chart), capture_output=True, text=True, check=True
    )
    auto, played, manual, again, options = json.loads(result.stdout)
    assert auto == again
    # A/B in 0–3 has a local grip and one whose highest fret is 5. Fret 7 is too far.
    assert [None, 2, 2, 2, 2, 0] in options
    assert [None, 2, 2, 2, 2, 5] in options
    assert all(max(f or 0 for f in grip) <= 5 for grip in options)
    for i, symbol in enumerate(symbols):
        if symbol == "N.C.":
            assert auto[i] is played[i] is manual[i] is None
            continue
        chord = need(symbol)
        for selected in (auto[i], played[i], manual[i]):
            assert selected in chart[i]["grips"]
            notes = midi(checked_frets(selected))
            if selected["family"] in {"played", "top"} or "/" in symbol:
                assert min(notes) % 12 == chord.bass
            else:
                assert {n % 12 for n in notes} == chord.pcs
        assert played[i]["family"] == "played"
        assert manual[i]["family"] == "top"
        assert auto[i]["family"] != "played"

    # Look ahead to avoid a 15-semitone leap, but never carry that choice across N.C.
    assert max(midi(auto[1]["frets"])) == max(midi(auto[2]["frets"])) == 66
    assert max(midi(auto[5]["frets"])) == max(midi(manual[1]["frets"])) == 51
    assert auto[7]["frets"] == [None, 0, 0, 0, 0, 0]
    assert min(midi(auto[10]["frets"])) % 12 != need("Gm").root
