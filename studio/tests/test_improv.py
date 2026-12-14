import gzip
import hashlib
import io
import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from acoustic.note_model import NoteSpan
from improv import played
from improv.played import line as reduce_line
from improv.played import voicing
from improv.serve import make_server
from improv.song import backing, bar_time, build, write_map
from improv.theory import (
    BASS,
    FRETS,
    OPEN,
    _legacy_grip_kinds,
    block_path,
    boxes,
    chord_scale,
    detours,
    fill,
    grip_kinds,
    grip_rows,
    grips,
    group,
    need,
    parse,
    place,
    played_rows,
    positions,
    scale,
    walk,
)

SYMBOLS = ["G#m7", "B7(9)", "A#m7(b5)", "D#7(#9)", "C#m7(9)", "EM7", "Fm7(b5)", "B/D#"]
SYMBOLS += ["G#m7(11)", "B7(9,13)/D#", "D#7(#9,b13)", "Badd9", "Ddim", "C7(#9)", "G7(b5)", "F#/A#"]
LEVEL = {"diatonic": 1, "relative": 1, "secondary": 2, "ii-V": 2}
LEVEL |= {"tritone": 3, "backdoor": 3, "side-slip": 4, "fourths": 4}


def pcs(*names: int) -> frozenset[int]:
    return frozenset(names)


@pytest.mark.parametrize("symbol", [*SYMBOLS, "Ebmaj7", "F#7"])
def test_parse_accepts_score_spellings(symbol: str) -> None:
    assert parse(symbol) is not None


def test_no_chord_is_none() -> None:
    assert parse("N.C.") is None


@pytest.mark.parametrize(
    ("symbol", "has", "lacks"),
    [
        ("G#m(M7)", pcs(8, 11, 3, 7), pcs(6)),
        ("B7(9,13)", pcs(11, 3, 9, 1, 8), pcs()),
        ("D#7(#9,b13)", pcs(3, 7, 1, 6, 11), pcs(10)),
        ("Badd9", pcs(11, 3, 6, 1), pcs(9)),
    ],
)
def test_parse_extensions(symbol: str, has: frozenset[int], lacks: frozenset[int]) -> None:
    chord = parse(symbol)
    assert chord is not None and has <= chord.pcs and not lacks & chord.pcs


@pytest.mark.parametrize(
    ("symbol", "root", "bass", "has", "guide"),
    [
        ("F#7", 6, 6, pcs(6, 10, 1, 4), pcs(10, 4)),
        ("G#m7", 8, 8, pcs(8, 11, 3, 6), pcs(11, 6)),
        ("B/D#", 11, 3, pcs(11, 3, 6), pcs(3, 11)),
        ("A#m7(b5)", 10, 10, pcs(4), pcs(1, 8)),
        ("EM7", 4, 4, pcs(3), pcs(8, 3)),
    ],
)
def test_parse_chord(
    symbol: str, root: int, bass: int, has: frozenset[int], guide: frozenset[int]
) -> None:
    chord = parse(symbol)
    assert chord is not None
    assert (chord.root, chord.bass, chord.guide) == (root, bass, guide)
    assert has <= chord.pcs


def test_scales() -> None:
    assert scale("G#m") == pcs(8, 10, 11, 1, 3, 4, 6)
    assert {7} <= chord_scale("G#m", "D#7") and 6 not in chord_scale("G#m", "D#7")


def test_boxes() -> None:
    found = boxes("G#m")
    assert len(found) == 5 and boxes("B") == found
    assert min(f for s, f in found[0] if s == 0) == 4
    for box in found:
        assert {(OPEN[s] + f) % 12 for s, f in box} == pcs(8, 11, 1, 3, 6)
        assert all(0 <= f <= 21 for _, f in box)
        assert max(f for _, f in box) - min(f for _, f in box) <= 4


def test_positions() -> None:
    assert positions(pcs(0), 0, 3) == [(1, 3), (4, 1)]
    assert positions(pcs(4), 0, 0) == [(0, 0), (5, 0)]
    assert max(OPEN[s] + f for s, f in positions(frozenset(range(12)), 0, 21)) == 85


def test_block_path_keeps_one_box() -> None:
    chords = ["G#m7", "EM7", "F#7", "B7(9)", "G#m7", "EM7", "F#7", "G#m7"]
    assert block_path("G#m", 4, chords) == [0] * 8


@pytest.mark.parametrize(
    ("method", "current", "target", "beats", "expected"),
    [
        ("relative", "F#7", "G#m7", 4, ["Bmaj7"]),
        ("secondary", "Bmaj7", "C#m7", 4, ["G#7"]),
        ("ii-V", "F#7", "C#m7", 4, ["D#m7(b5)", "G#7"]),
        ("tritone", "F#7", "B", 4, ["C7"]),
        ("backdoor", "F#7", "Bmaj7", 4, ["Em7", "A7"]),
        ("side-slip", "F#7", "C#m7", 4, ["Dm7"]),
        ("fourths", "G#m7", "B", 4, ["C#7", "F#7"]),
        ("fourths", "G#m7", "B", 8, ["D#7", "G#7", "C#7", "F#7"]),
        ("ii-V", "C#m7", "D#7(#9)", 4, ["Fm7", "A#7"]),
        ("diatonic", "A#m7(b5)", "D#7", 2, ["Gm7(b5)"]),
        ("diatonic", "EM7", "F#7", 2, ["A#m7(b5)"]),
        ("diatonic", "G#m7", "C#7(9)", 2, ["Fm7(b5)"]),
        ("relative", "B7", "Fm7(b5)", 2, ["G#m"]),
        ("relative", "EM7", "A#m7(b5)", 2, ["C#m"]),
        ("side-slip", "Fm7(b5)", "EM7", 2, ["Fmaj7"]),
        ("side-slip", "F#7", "B", 2, ["Cmaj7"]),
    ],
)
def test_detour_methods(
    method: str, current: str, target: str, beats: int, expected: list[str]
) -> None:
    found = [d for d in detours(current, target, beats, 0.5) if d.method == method]
    assert [c for c, _ in found[0].chords] == expected
    assert found[0].level == LEVEL[method] and sum(b for _, b in found[0].chords) == beats


def test_tritone_shares_guide_tones() -> None:
    c7, f7 = parse("C7"), parse("F#7")
    assert c7 is not None and f7 is not None
    assert c7.guide == f7.guide == pcs(10, 4)


@pytest.mark.parametrize(("spb", "beats", "least"), [(0.5, 8, 2), (0.4, 8, 4), (0.4, 4, 4)])
def test_detour_lengths_follow_tempo(spb: float, beats: int, least: int) -> None:
    found = detours("G#m7", "B", beats, spb)
    assert found and all(b >= least for d in found for _, b in d.chords)
    assert (spb, beats) != (0.4, 4) or "fourths" not in {d.method for d in found}


def test_detours_are_ranked_deterministically() -> None:
    first = detours("F#7", "B", 8, 0.5)
    assert first == detours("F#7", "B", 8, 0.5)
    assert [d.score for d in first] == sorted((d.score for d in first), reverse=True)


CHART = {
    "meter": 4,
    "tempo": 120,
    "bars": [
        {"m": 12, "section": "A", "key": "G#m", "chords": [["G#m7", 1], ["EM7", 3]]},
        {"m": 13, "section": "A", "key": "G#m", "chords": [["F#7", 1]]},
        {"m": 14, "section": "A", "key": "G#m", "chords": []},
        {"m": 15, "section": "A", "key": "G#m", "chords": [["G#m7", 1]]},
    ],
}
ANCHORS = [[1, 0.0], [5, 8.0]]


@pytest.mark.parametrize(("bar", "seconds"), [(1, 0.0), (2, 2.0), (3, 4.0), (4, 6.0)])
def test_bar_time_interpolates_and_extrapolates(bar: int, seconds: float) -> None:
    assert bar_time([[1, 0.0], [3, 4.0]], bar) == seconds


def test_backing_sums_all_but_guitar(tmp_path: Path) -> None:
    stems = {"guitar": [0.5, 0.5, 0.5], "bass": [0.25, 0.0, -0.25], "drums": [0.125, 0.25, 0.5]}
    paths = {}
    for name, data in stems.items():
        paths[name] = tmp_path / f"{name}.wav"
        sf.write(paths[name], np.array(data), 8000, subtype="DOUBLE")
    backing(paths, tmp_path / "out.wav")
    data, _ = sf.read(tmp_path / "out.wav")
    assert data.tolist() == [0.375, 0.25, 0.25]


def test_backing_flac_gets_seektable(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    paths = {n: tmp_path / f"{n}.wav" for n in ("guitar", "drums")}
    for p in paths.values():
        sf.write(p, rng.uniform(-0.5, 0.5, (44100 * 3, 2)), 44100, subtype="DOUBLE")
    out = tmp_path / "out.flac"
    backing(paths, out)
    raw, i, blocks, end = out.read_bytes(), 4, {}, 0
    while not end:
        end, size = raw[i] >> 7, int.from_bytes(raw[i + 1 : i + 4])
        blocks[raw[i] & 127], i = raw[i + 4 : i + 4 + size], i + 4 + size
    table = blocks[3]
    points = [
        (int.from_bytes(table[k : k + 8]), int.from_bytes(table[k + 8 : k + 16]))
        for k in range(0, len(table), 18)
    ]
    assert len(points) == 6 and points[0] == (0, 0)
    assert all(raw[i + o : i + o + 2] == b"\xff\xf8" for _, o in points)
    assert np.allclose(sf.read(out)[0], sf.read(paths["drums"])[0], atol=1e-4)


def test_build_map() -> None:
    result = build(CHART, ANCHORS, home=4)
    starts = [(b["m"], b["start"]) for b in result["bars"]]
    assert starts == [(12, 0.0), (13, 2.0), (14, 4.0), (15, 6.0)]
    chords = result["chords"]
    assert [(c["symbol"], c["start"], c["end"]) for c in chords] == [
        ("G#m7", 0.0, 1.0),
        ("EM7", 1.0, 2.0),
        ("F#7", 2.0, 6.0),
        ("G#m7", 6.0, 8.0),
    ]
    assert [c["landing"] for c in chords] == [8, 10, 11, None]
    for c in chords:
        assert c["key"] == "G#m" and c["box"] == 0
        assert set(c["scale"]) == set(chord_scale(c["key"], c["symbol"]))
        chord = parse(c["symbol"])
        assert chord is not None
        assert c["tones"] and {(OPEN[s] + f) % 12 for s, f in c["tones"]} <= chord.pcs
    assert set(chords[2]["detours"]) == {1, 2, 3, 4}
    for level, found in chords[2]["detours"].items():
        assert found and {d["level"] for d in found} == {level}


def test_melody_line_filters_and_resolves_overlaps() -> None:
    rows = [
        [60, 1.0, 1.5, 0.9],
        [62, 0.0, 0.5, 0.5],
        [64, 0.4, 0.9, 0.5],
        [65, 0.46, 0.9, 0.2],
        [47, 2.0, 2.5, 0.9],
        [85, 2.0, 2.5, 0.9],
        [67, 2.0, 2.05, 0.9],
        [69, 3.0, 3.5, 0.35],
        [70, 1.49, 2.0, 0.4],
        [72, 1.3, 1.8, 0.95],
    ]
    assert reduce_line(rows) == [[62, 0.0, 0.5], [72, 1.3, 1.8]]
    assert reduce_line([[60, 0, 1, 1], [62, 0.97, 2, 1]]) == [[60, 0, 1], [62, 0.97, 2]]
    assert reduce_line([[60, 0, 1, 0.5], [62, 0.9, 2, 0.9]]) == [[62, 0.9, 2]]


def test_build_motifs_from_melody() -> None:
    notes = [[60 + k, 0.125 * s, 0.125 * s + 0.1] for k, s in enumerate((0, 4, 6, 6))]
    notes += [[70, 2.0, 2.2], [72, 2.5, 2.6], [68, 3.0, 3.4], [50, 4.0, 4.1], [52, 4.5, 4.6]]
    notes += [[55, 6.0, 6.2], [57, 7.0, 7.1], [59, 7.5, 7.9], [61, 7.99, 8.1]]
    result = build(CHART, ANCHORS, melody=notes)
    assert result["motifs"] == [
        {"bar": 0, "on": [0, 4, 6], "len": [1, 1, 1], "iv": [1, 1]},
        {"bar": 1, "on": [0, 4, 8], "len": [2, 1, 3], "iv": [2, -4]},
        {"bar": 3, "on": [0, 8, 12], "len": [2, 1, 3], "iv": [2, 2]},
    ]
    assert "motifs" not in build(CHART, ANCHORS)


def test_chord_scale_keeps_out_of_key_chord_tones() -> None:
    assert {6, 7} <= chord_scale("G#m", "D#7(#9)")


def test_detours_skip_the_current_chord() -> None:
    found = detours("D#7(#9)", "G#m7", 2, 0.58)
    assert all([c for c, _ in d.chords] != ["D#7"] for d in found)


def test_diatonic_uses_target_mode() -> None:
    found = [d for d in detours("F#7", "G#m7", 4, 0.5) if d.method == "diatonic"]
    assert [c for c, _ in found[0].chords] == ["Emaj7"]


@pytest.mark.parametrize(
    ("symbol", "third", "guide"),
    [("D#7(#9)", 7, pcs(7, 1)), ("D#7(#9,b13)", 7, pcs(7, 1)), ("C7(#9)", 4, pcs(4, 10))],
)
def test_third_comes_from_base_quality(symbol: str, third: int, guide: frozenset[int]) -> None:
    chord = parse(symbol)
    assert chord is not None and chord.third == third and chord.guide == guide


def test_float_beats_match_whole_beats() -> None:
    def shape(beats: float) -> set[tuple[str, tuple[str, ...]]]:
        found = detours("D#7", "G#m7", beats, 0.5825)
        return {(d.method, tuple(c for c, _ in d.chords)) for d in found}

    expected = {("tritone", ("A7",)), ("side-slip", ("Am7",)), ("relative", ("Bmaj7",))}
    assert shape(1.9999999999999993) == shape(2)
    assert expected | {("diatonic", ("Emaj7",))} <= shape(2)


def test_relative_clash_ignores_current_chord_tones() -> None:
    found = [d for d in detours("EM7", "B", 2, 0.5) if d.method == "relative"]
    assert found[0].score == 1.25


def test_boxes_window_reaches_one_fret_below() -> None:
    assert boxes("G#m")[1] == [
        (0, 7),
        (0, 9),
        (1, 6),
        (1, 9),
        (2, 6),
        (2, 9),
        (3, 6),
        (3, 8),
        (4, 7),
        (4, 9),
        (5, 7),
        (5, 9),
    ]


def test_diatonic_stays_in_given_key() -> None:
    found = [d for d in detours("D#7", "C#m7", 2, 0.5, key="G#m") if d.method == "diatonic"]
    assert [c for c, _ in found[0].chords] == ["G#m7"]


def test_chord_scale_removes_only_needed_neighbours() -> None:
    assert chord_scale("G#m", "Bm7") == pcs(1, 2, 4, 6, 8, 9, 11)
    assert chord_scale("G#m", "B7") == pcs(1, 3, 4, 6, 8, 9, 11)
    assert 8 in chord_scale("G#m", "A")


def test_backdoor_needs_major_third() -> None:
    assert "backdoor" not in {d.method for d in detours("G#m7", "C#m7", 4, 0.5)}


def test_dim_triad_target_has_no_detours() -> None:
    assert detours("D#m7", "Ddim", 2, 0.5) == []


@pytest.fixture
def server(tmp_path: Path) -> Iterator[str]:
    audio = tmp_path / "full.flac"
    audio.write_bytes(bytes(range(40)))
    entry = tmp_path / "artist" / "v1"
    entry.mkdir(parents=True)
    (entry / "map.json").write_text("{}")
    meta = {"title": "T", "artist": "A", "version": "v1", "audio": str(audio)}
    (entry / "song.json").write_text(json.dumps(meta))
    srv = make_server(tmp_path, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_serve_songs(server: str) -> None:
    rows = json.load(urllib.request.urlopen(server + "/songs"))
    assert rows == [{"id": "artist~v1", "title": "T", "artist": "A", "version": "v1"}]
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(server + "/s/nope/map.json")


def test_serve_song_json_flags_tab_by_score_file(server: str, tmp_path: Path) -> None:
    url = server + "/s/artist~v1/song.json"
    assert json.load(urllib.request.urlopen(url))["tab"] is False
    (tmp_path / "artist" / "v1" / "score.atex").write_text("\\tempo 100\n")
    assert json.load(urllib.request.urlopen(url))["tab"] is True
    assert urllib.request.urlopen(server + "/s/artist~v1/score.atex").status == 200


def song_modes(server: str) -> list[str]:
    return json.load(urllib.request.urlopen(server + "/s/artist~v1/song.json"))["modes"]


def test_serve_modes_follow_chords_and_score_tracks(server: str, tmp_path: Path) -> None:
    entry = tmp_path / "artist" / "v1"
    assert song_modes(server) == []
    (entry / "map.json").write_text(json.dumps({"chords": [{"symbol": "N.C."}]}))
    assert song_modes(server) == []
    (entry / "map.json").write_text(json.dumps({"chords": [{"symbol": "N.C."}, {"symbol": "C"}]}))
    assert song_modes(server) == ["gi", "gc", "bi", "pc"]
    (entry / "score.atex").write_text('\\track "Gt1"\n')
    assert song_modes(server) == ["gi", "gc", "gt", "bi", "pc"]
    (entry / "score.atex").write_text('\\track "Bass"\n')
    assert song_modes(server) == ["gi", "gc", "bi", "bt", "pc"]
    (entry / "score.atex").write_text('\\track "Guitar"\n\\track "Bass"\n')
    assert song_modes(server) == ["gi", "gc", "gt", "bi", "bt", "pc"]


def test_serve_modes_override_wins(server: str, tmp_path: Path) -> None:
    entry = tmp_path / "artist" / "v1"
    (entry / "map.json").write_text(json.dumps({"chords": [{"symbol": "C"}]}))
    (entry / "song.json").write_text(json.dumps({"title": "T", "artist": "A", "modes": ["bt"]}))
    assert song_modes(server) == ["bt"]


def test_serve_gzips_large_json(server: str, tmp_path: Path) -> None:
    (tmp_path / "artist" / "v1" / "map.json").write_text(json.dumps({"x": [0] * 9000}))
    req = urllib.request.Request(server + "/s/artist~v1/map.json")
    req.add_header("Accept-Encoding", "gzip")
    with urllib.request.urlopen(req) as r:
        assert r.headers["Content-Encoding"] == "gzip"
        assert json.loads(gzip.decompress(r.read()))["x"] == [0] * 9000


def test_serve_range(server: str) -> None:
    with urllib.request.urlopen(
        urllib.request.Request(server + "/s/artist~v1/audio/full", headers={"Range": "bytes=2-5"})
    ) as r:
        assert (r.status, r.read()) == (206, bytes([2, 3, 4, 5]))


def test_serve_suffix_range(server: str) -> None:
    req = urllib.request.Request(server + "/s/artist~v1/audio/full", headers={"Range": "bytes=-3"})
    with urllib.request.urlopen(req) as r:
        assert (r.status, r.read()) == (206, bytes([37, 38, 39]))
        assert r.headers["Content-Range"] == "bytes 37-39/40"


def test_anchor_save_keeps_home_and_hash(tmp_path: Path) -> None:
    chart = tmp_path / "chart.json"
    chart.write_text(json.dumps(CHART))
    entry = tmp_path / "artist" / "v1"
    write_map(chart, ANCHORS, entry, home=10)
    (entry / "song.json").write_text(json.dumps({"title": "T", "artist": "A", "version": "v1"}))
    chart.write_text(json.dumps(CHART | {"tempo": 90}))
    srv = make_server(tmp_path, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/s/artist~v1/anchors"
    urllib.request.urlopen(urllib.request.Request(url, json.dumps([[1, 0.0], [5, 9.0]]).encode()))
    srv.shutdown()
    saved = json.loads((entry / "map.json").read_text())
    expect = build(CHART, [[1, 0.0], [5, 9.0]], home=10)
    assert [c["box"] for c in saved["chords"]] == [c["box"] for c in expect["chords"]]
    assert saved["source"]["sha256"] == hashlib.sha256(chart.read_bytes()).hexdigest()


def test_serve_boxes_and_anchors(server: str) -> None:
    def post(path: str, body: object) -> int:
        req = urllib.request.Request(server + path, json.dumps(body).encode())
        try:
            return urllib.request.urlopen(req).status
        except urllib.error.HTTPError as e:
            return e.code

    assert post("/s/artist~v1/boxes", {"0": 1}) == 200
    assert json.load(urllib.request.urlopen(server + "/s/artist~v1/boxes.json")) == {"0": 1}
    assert post("/s/artist~v1/anchors", [[1, 0.5]]) == 400


@pytest.mark.parametrize("symbol", ["G#m7", "D#7"])
def test_legacy_grips_families_and_rules(symbol: str) -> None:
    # Only the final fallback enumerates arbitrary grips in a three-fret window.
    found = _legacy_grip_kinds(symbol, "G#m")
    assert {family for family, _ in found} == {"triad", "drop2", "funk", "shell", "top"}
    chord, allowed = need(symbol), chord_scale("G#m", symbol)
    third = next(p for p in ((chord.root + 4) % 12, (chord.root + 3) % 12) if p in chord.pcs)
    for family, frets in found:
        played = [(s, f) for s, f in enumerate(frets) if f is not None]
        fretted = [f for _, f in played if f]
        pitch = {(OPEN[s] + f) % 12 for s, f in played}
        strings = [s for s, _ in played]
        assert len(frets) == 6 and max(fretted, default=0) <= 21
        assert max(fretted, default=0) - min(fretted, default=0) <= 2
        assert third in pitch
        assert pitch <= allowed
        assert family in ("shell", "top") or strings == list(range(strings[0], strings[-1] + 1))


def top_notes(
    symbol: str, key: str, *, legacy: bool = False
) -> list[tuple[str | None, int, list[int], list[int]]]:
    out = []
    lookup = _legacy_grip_kinds if legacy else grip_kinds
    for (family, frets), kind in lookup(symbol, key).items():
        if family == "top":
            played = [(s, f) for s, f in enumerate(frets) if f is not None]
            midi = [OPEN[s] + f for s, f in played]
            out.append((kind, played[0][0], midi, [f for _, f in played if f]))
    return out


@pytest.mark.parametrize(
    ("symbol", "key", "guides"),
    [
        ("Dm7", "C", {5, 0}),
        ("G7", "C", {11, 5}),
        ("A/B", "Bm", {9, 1}),
        ("A/E", "Bm", {1, 9}),
        ("B/F#", "Bm", {3, 11}),
        ("C6", "C", {4, 7}),
    ],
)
def test_legacy_grips_top_family(symbol: str, key: str, guides: set[int]) -> None:
    chord, allowed = need(symbol), chord_scale(key, symbol)
    tens = {(chord.root + i) % 12 for i in (2, 5, 9)}
    found = top_notes(symbol, key, legacy=True)
    assert {k for k, *_ in found} <= {"ct", "ten", "dbl", "sh3"} and found
    for kind, string, midi, fretted in found:
        pitch = [m % 12 for m in midi]
        assert string in (0, 1, 2) and pitch[0] == chord.bass
        assert set(pitch[1:3]) == guides if kind != "sh3" else set(pitch[1:]) == guides
        assert set(pitch) <= allowed and max(fretted, default=0) - min(fretted, default=0) <= 2
        assert len(midi) == (3 if kind == "sh3" else 4)
        if kind == "ct":
            assert pitch[3] in chord.pcs and len(set(pitch)) == 4
        if kind == "ten":
            assert pitch[3] in tens - chord.pcs | (tens & chord.pcs) and len(set(pitch)) == 4
        if kind == "dbl":
            assert midi[3] == max(midi) and midi.count(midi[3]) == 1 and len(set(pitch)) == 3
    assert {"ct", "sh3"} <= {k for k, *_ in found} or symbol != "Dm7"


def test_legacy_grips_top_slash_triad_guides_are_root_and_third() -> None:
    for symbol, tones in [("A/B", {11, 9, 1}), ("A/E", {4, 1, 9}), ("B/F#", {6, 3, 11})]:
        key = "Bm"
        sh3 = [m for k, _, m, _ in top_notes(symbol, key, legacy=True) if k == "sh3"]
        assert sh3 and all({x % 12 for x in m} == tones for m in sh3)


def test_grips_mute_only_the_string_above_the_bass() -> None:
    rows = [
        r
        for s, k in [("A/B", "Bm"), ("Dm7", "C"), ("A", "Gm"), ("GM7/A", "Bm")]
        for r in grip_rows(s, k)
    ] + played_rows("A/B", [47, 57, 64, 73, 61])
    assert {r["family"] for r in rows} >= {"shell", "top", "played"}
    for r in rows:
        played = [s for s, f in enumerate(r["frets"]) if f is not None]
        assert played[1] - played[0] <= 2 and all(b - a == 1 for a, b in pairwise(played[1:]))
    assert not any(r["frets"] == [7, None, 7, 9, None, 9] for r in rows)


def test_grips_top_bass_on_string_two() -> None:
    assert any(string == 2 for _, string, _, _ in top_notes("A", "Gm"))


def test_grips_top_all_kinds_for_out_of_key_triad() -> None:
    kinds = {k for k, *_ in top_notes("A", "Gm")}
    assert {"dbl", "sh3"} <= kinds


def test_grips_top_gm7_over_a_uses_source_instead_of_generated_shell() -> None:
    generated = ("top", (None, None, 7, None, 7, 7))
    assert generated in _legacy_grip_kinds("GM7/A", "Bm")
    rows = grip_rows("GM7/A", "Bm")
    assert rows and generated not in grips("GM7/A", "Bm")
    assert any(r["frets"] == [5, None, 5, 7, 7, 7] for r in rows)
    assert all(("kind" in r) == (r["family"] == "top") for r in rows)


@pytest.mark.parametrize(("symbol", "key"), [("Comit3", "Gm"), ("Caug", "Gm"), ("F7/A", "C")])
def test_grips_top_exists_for_sparse_chords(symbol: str, key: str) -> None:
    assert top_notes(symbol, key)


def test_grips_known_triad_and_deterministic() -> None:
    found = grips("B", "G#m")
    assert ("triad", (None, None, None, 4, 4, 2)) in found
    assert found == grips("B", "G#m") and len(found) == len(set(found))


def test_grips_power_for_omit3() -> None:
    assert ("power", (None, 3, 5, None, None, None)) in grips("Comit3", "C")


def test_build_banks_detour_grips() -> None:
    result = build(CHART, ANCHORS, home=4)
    names = {
        x
        for c in result["chords"]
        for v in c["detours"].values()
        for d in v
        for x, _ in d["chords"]
    }
    assert names and set(result["grip_bank"]) == names and all(result["grip_bank"].values())


def test_bass_positions_and_range() -> None:
    assert positions(pcs(8), 0, 4, open=BASS) == [(1, 4), (4, 1)]
    assert max(BASS[s] + f for s, f in positions(frozenset(range(12)), 0, FRETS, open=BASS)) == 65


def test_bass_box_window() -> None:
    assert boxes("G#m", open=BASS)[3] == [
        (0, 4),
        (0, 7),
        (1, 4),
        (1, 7),
        (2, 4),
        (2, 6),
        (3, 4),
        (3, 6),
        (4, 4),
        (4, 6),
    ]
    assert all(0 <= f <= FRETS for b in boxes("G#m", open=BASS) for _, f in b)
    assert block_path("G#m", 4, ["G#m7", "EM7"], open=BASS) == [3, 3]


@pytest.mark.parametrize(
    ("current", "target", "beats", "level", "expected"),
    [
        ("G#m7", "C#m7", 4, 1, [8, 11, 3, 11]),
        ("G#m7", "C#m7", 4, 2, [8, 11, 3, 8]),
        ("G#m7", "C#m7", 4, 3, [8, 11, 3, 0]),
        ("G#m7", "C#m7", 4, 4, [8, 11, 3, (3, 0.5), (0, 0.5)]),
        ("C#m7(9)", "D#7(#9)", 2, 1, [1, 4]),
        ("C#m7(9)", "D#7(#9)", 2, 2, [1, 10]),
        ("C#m7(9)", "D#7(#9)", 2, 3, [1, 2]),
        ("C#m7(9)", "D#7(#9)", 2, 4, [1, (4, 0.5), (2, 0.5)]),
        ("B/D#", "EM7", 2, 3, [3, 3]),
        *[("G#m7", "C#m7", 1, n, [8]) for n in (1, 2, 3, 4)],
        *[("B/D#", "EM7", 1, n, [3]) for n in (1, 2, 3, 4)],
    ],
)
def test_walk(current: str, target: str, beats: int, level: int, expected: list) -> None:
    want = [x if isinstance(x, tuple) else (x, 1) for x in expected]
    assert walk(current, target, beats, level, "G#m") == want


def test_fill_and_place() -> None:
    assert fill("G#m7", "C#m7", "G#m", 0) == [(8, 0.5), (6, 0.5), (3, 0.5), (0, 0.5)]
    line = [(p, 1.0) for p in (8, 11, 3, 0)]
    assert place(line, (3, 7)) == [(1, 4, 1), (1, 7, 1), (2, 6, 1), (2, 3, 1)]
    assert place([(8, 1)], (9, 12))[0][:2] == (0, 9)


def test_backing_can_skip_bass(tmp_path: Path) -> None:
    paths = {}
    for name, data in {"guitar": [0.5], "bass": [0.25], "drums": [0.125]}.items():
        paths[name] = tmp_path / f"{name}.wav"
        sf.write(paths[name], np.array(data), 8000, subtype="DOUBLE")
    backing(paths, tmp_path / "out.wav", skip="bass")
    assert sf.read(tmp_path / "out.wav")[0].tolist() == [0.625]


def test_build_bass_fields() -> None:
    chords = build(CHART, ANCHORS, home=4)["chords"]
    for i, c in enumerate(chords):
        nxt = chords[i + 1]["symbol"] if i + 1 < len(chords) else c["symbol"]
        beats, bass = round((c["end"] - c["start"]) / 0.5), c["bass"]
        assert set(bass["walk"]) == {1, 2, 3, 4} and bass["tones"]
        for level, line in bass["walk"].items():
            assert [(BASS[s] + f) % 12 for s, f, _ in line] == [
                p for p, _ in walk(c["symbol"], nxt, beats, level, "G#m")
            ]
            assert sum(b for *_, b in line) == beats
        assert (bass["fill"] is not None) == (i == len(chords) - 1)
    assert [(BASS[s] + f) % 12 for s, f, _ in chords[-1]["bass"]["fill"]] == [8, 6, 3, 7]


def test_serve_nobass_mix(server: str, tmp_path: Path) -> None:
    url = server + "/s/artist~v1/audio/backing-nobass"
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(url)
    assert err.value.code == 404
    assert json.load(urllib.request.urlopen(server + "/s/artist~v1/song.json"))["nobass"] is False
    (tmp_path / "artist" / "v1" / "backing-nobass.flac").write_bytes(bytes(range(40)))
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=2-5"})) as r:
        assert (r.status, r.read()) == (206, bytes([2, 3, 4, 5]))
    assert json.load(urllib.request.urlopen(server + "/s/artist~v1/song.json"))["nobass"] is True


def test_serve_stem_mix(server: str, tmp_path: Path) -> None:
    stems = tmp_path / "artist" / "stems"
    stems.mkdir()
    names = ["vocals", "guitar", "bass", "drums", "piano", "other"]
    for i, name in enumerate(names):
        sf.write(stems / f"{name}.flac", np.full((4410, 2), 0.01 * (i + 1)), 44100)
    found = {name: {"path": f"{name}.flac"} for name in names}
    (stems / "manifest.json").write_text(json.dumps({"stems": found}))
    with urllib.request.urlopen(server + "/s/artist~v1/audio/mix-bv") as r:
        data, _ = sf.read(io.BytesIO(r.read()))
    assert np.allclose(data, 0.04, atol=1e-4)
    assert (tmp_path / "artist" / "v1" / ".mix" / "vb.flac").is_file()
    with urllib.request.urlopen(server + "/s/artist~v1/clip?mix=mix-o&start=0&end=0.1") as r:
        assert np.allclose(sf.read(io.BytesIO(r.read()))[0], 0.06, atol=1e-3)
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(server + "/s/artist~v1/audio/mix-x")
    assert err.value.code == 404


def test_serve_clip(server: str, tmp_path: Path) -> None:
    sig = np.zeros((44100 * 4, 2), dtype=np.float32)
    sig[44100] = 0.9
    sf.write(tmp_path / "artist" / "v1" / "backing.flac", sig, 44100)
    url = server + "/s/artist~v1/clip?mix=backing&start=0.5&end=2.5"
    with urllib.request.urlopen(url) as r:
        assert r.headers["Content-Type"] == "audio/wav"
        data, rate = sf.read(io.BytesIO(r.read()))
    assert rate == 44100 and data.shape == (88200, 2)
    assert abs(int(np.argmax(np.abs(data[:, 0]))) - 22050) <= 1
    with urllib.request.urlopen(url + "&speed=0.5") as r:
        slow, _ = sf.read(io.BytesIO(r.read()))
    assert abs(len(slow) - 2 * 88200) <= 441
    base = server + "/s/artist~v1/clip?"
    for bad in (
        "mix=backing&start=0.5&end=2.5&speed=0.4",
        "mix=backing&start=0.5&end=2.5&speed=nan",
        "mix=backing&start=0.5&end=2.5&speed=x",
        "mix=no&start=0.5&end=2.5",
        "mix=backing&start=x&end=2.5",
        "mix=backing&start=0.5&end=1000",
    ):
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(base + bad)
        assert err.value.code == 400


def test_serve_speed_audio(server: str, tmp_path: Path) -> None:
    entry = tmp_path / "artist" / "v1"
    sf.write(entry / "backing.flac", np.zeros((44100 * 2, 2), dtype=np.float32), 44100)
    url = server + "/s/artist~v1/audio/backing?speed=0.5"
    with urllib.request.urlopen(url) as r:
        slow, rate = sf.read(io.BytesIO(r.read()))
    assert rate == 44100 and abs(len(slow) - 4 * 44100) <= 4410
    assert (entry / ".speed" / "backing-0.5.flac").is_file()
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-3"})) as r:
        assert (r.status, r.read()) == (206, b"fLaC")
    with urllib.request.urlopen(server + "/s/artist~v1/audio/backing?speed=1") as r:
        assert len(sf.read(io.BytesIO(r.read()))[0]) == 2 * 44100
    with urllib.request.urlopen(server + "/s/artist~v1/audio/backing?fmt=m4a") as r:
        assert r.headers["Content-Type"] == "audio/mp4" and r.read()[4:8] == b"ftyp"
    for bad in ("speed=0.1", "speed=1.5", "speed=x", "speed=nan", "fmt=wav"):
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(server + "/s/artist~v1/audio/backing?" + bad)
        assert err.value.code == 400


DESCENT: list[tuple[str, float]] = [("Fm7/Bb", 1), ("Em7/A", 1), ("Abm7", 1), ("G7", 1)]


def test_group_line_moves_by_semitones() -> None:
    found = group(DESCENT, "Db", "GbM7")
    pcs = [p for p, _ in found["line"]]
    assert [o for _, o in found["line"]] == [0, 1, 2, 3]
    moves = [min((b - a) % 12, (a - b) % 12) for a, b in pairwise(pcs)]
    assert max(moves) <= 2
    assert found["land"] in need("GbM7").guide
    assert found["safe"]


def test_group_single_chord_and_no_target() -> None:
    found = group([("Fm7", 4)], "Db", None)
    assert set(found["anchors"]) == set(need("Fm7").pcs)
    assert found["land"] is None and found["line"][0][1] == 0


def test_group_skips_no_chord() -> None:
    found = group([("N.C.", 2), ("G7", 2)], "C", "C")
    assert found["line"] == [(need("G7").third, 2)] and set(found["anchors"]) <= set(found["safe"])


def test_build_groups_restart_at_sections() -> None:
    bars = [*CHART["bars"][:3], CHART["bars"][3] | {"section": "B"}]  # type: ignore[index]
    chart = CHART | {"bars": bars}
    groups = build(chart, ANCHORS)["groups"]
    assert [g["bars"] for g in groups["2"]] == [[12, 13], [14, 14], [15, 15]]
    assert len(groups["1"]) == 4 and len(groups["4"]) == 2
    assert len(groups["0.5"]) == 8 and groups["0.5"][1]["start"] == groups["1"][0]["end"] / 2
    assert groups["2"][0]["line"][0][1] == 0.0 and groups["2"][0]["end"] == 4.0


def test_voicing_threshold_range_and_cap() -> None:
    rows = [[30, 0, 2, 1], [40, 0, 2, 1], [47, 0, 2, 0.2], [52, 0, 1, 1], [90, 0, 2, 1]]
    assert voicing({"piano": rows}, 0, 2) == [40, 52]
    wide = [[40 + i, 0, 1, 1 - i / 100] for i in range(8)]
    assert voicing({"a": wide[:4], "b": wide[4:]}, 0, 1) == [40, 41, 42, 43, 44, 45]
    assert voicing({"a": wide}, 5, 6) == []
    assert voicing(
        {"a": [[52, 0, 1, 1], [59, 0, 1, 1], [64, 0, 1, 1], [81, 0, 1, 1], [83, 0, 1, 1]]}, 0, 1
    ) == [52, 59, 64]
    assert voicing({"p": [[36, 0, 1, 1], [43, 0, 1, 1], [60, 0, 1, 1], [64, 0, 1, 1]]}, 0, 1) == [
        36,
        43,
        60,
        64,
    ]


def test_played_rows_slash_chord() -> None:
    rows = played_rows("A/B", [52, 57, 61, 64])
    assert rows and {r["family"] for r in rows} == {"played"}
    # All three heard pitch classes fit above B; a thinner subset cannot compete.
    assert {r["kind"] for r in rows} == {"full"}
    for r in rows:
        midi = [OPEN[s] + f for s, f in enumerate(r["frets"]) if f is not None]
        assert len(r["frets"]) == 6 and min(midi) % 12 == 11
        assert midi[-1] == max(midi) and midi.count(midi[-1]) == 1
        assert {n % 12 for n in midi} == {11, 1, 4, 9}
    assert played_rows("A/B", []) == [] and played_rows("A/B", [59, 71]) == []


def test_serve_non_ascii_song_id(tmp_path: Path) -> None:
    entry = tmp_path / "연습곡" / "map-v1"
    entry.mkdir(parents=True)
    (entry / "map.json").write_text('{"ok": 1}')
    meta = {"title": "T", "artist": "A", "version": "v1", "audio": "x.flac"}
    (entry / "song.json").write_text(json.dumps(meta))
    srv = make_server(tmp_path, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        ident = json.load(urllib.request.urlopen(base + "/songs"))[0]["id"]
        url = f"{base}/s/{urllib.parse.quote(ident)}/map.json"
        assert json.load(urllib.request.urlopen(url)) == {"ok": 1}
    finally:
        srv.shutdown()


def test_picker_resolves_non_ascii_fragment_before_previous_song() -> None:
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("Need Node's URL implementation for the browser fragment test")
    html = (Path(__file__).parents[1] / "improv/web/index.html").read_text()
    picker = html.split("fetch('/songs').then(r=>r.json()).then(", 1)[1].split(
        ").then(()=>Promise.all([loadMap()", 1
    )[0]
    # Run the actual picker callback with an in-memory URL and controls, no browser or HTTP.
    script = (
        """
    const location = new URL("https://example.invalid/");
    location.hash = "연습곡~map-v1";
    const stored = {song: "previous~v1"};
    const localStorage = {getItem: k => stored[k], setItem: (k,v) => stored[k]=v};
    const controls = {}, $ = k => controls[k] ??= {}, au = {}, srcUrl = () => "";
    let base;
    const choose = """
        + picker
        + """;
    choose([{id: "previous~v1"}, {id: "연습곡~map-v1"}]);
    console.log(controls.pick.value);
    """
    )
    result = subprocess.run([node, "-e", script], text=True, capture_output=True, check=True)
    assert result.stdout.strip() == "연습곡~map-v1"


def test_serve_range_at_eof(server: str) -> None:
    req = urllib.request.Request(server + "/s/artist~v1/audio/full", headers={"Range": "bytes=40-"})
    with pytest.raises(urllib.error.HTTPError) as err, urllib.request.urlopen(req, timeout=5):
        pass
    assert err.value.code == 416
    assert err.value.headers["Content-Range"] == "bytes */40"


def test_serve_rejects_two_taps_in_one_bar(server: str, tmp_path: Path) -> None:
    # Two presses of K close together can refer to the same nearest downbeat.
    chart = tmp_path / "chart.json"
    chart.write_text(json.dumps(CHART))
    entry = tmp_path / "artist" / "v1"
    write_map(chart, ANCHORS, entry, home=7)
    before = (entry / "map.json").read_bytes()
    data = json.dumps([[1, 0.12], [1, 0.32]]).encode()
    req = urllib.request.Request(server + "/s/artist~v1/anchors", data)
    with pytest.raises(urllib.error.HTTPError) as err, urllib.request.urlopen(req, timeout=5):
        pass
    assert err.value.code == 400
    assert (entry / "map.json").read_bytes() == before
    assert not list(entry.glob("anchors-*.json"))


def test_serve_two_distinct_bar_taps(server: str, tmp_path: Path) -> None:
    chart = tmp_path / "chart.json"
    chart.write_text(json.dumps(CHART))
    entry = tmp_path / "artist" / "v1"
    write_map(chart, ANCHORS, entry, home=7)
    taps = [[1, 0.125], [4, 6.125]]
    url = server + "/s/artist~v1/"
    req = urllib.request.Request(url + "anchors", json.dumps(taps).encode())
    with urllib.request.urlopen(req, timeout=5) as response:
        assert response.status == 200
    with urllib.request.urlopen(url + "map.json", timeout=5) as response:
        saved = json.load(response)
    assert saved["anchors"] == taps
    assert [b["start"] for b in saved["bars"]] == [0.125, 2.125, 4.125, 6.125]
    snapshots = list(entry.glob("anchors-*.json"))
    assert len(snapshots) == 1
    assert json.loads(snapshots[0].read_text()) == taps


def test_unknown_chord_identifies_the_chart_typo() -> None:
    with pytest.raises(ValueError, match="Unknown chord symbol: H7"):
        parse("H7")


def test_four_string_bass_moves_for_missing_guides_and_holds_through_rest() -> None:
    tuning = (28, 33, 38, 43)
    first, dominant, rest = block_path("C", 1, ["N.C.", "F7", "N.C."], open=tuning)
    assert first != dominant == rest

    def available(box: int) -> set[int]:
        frets = [f for _, f in boxes("C", open=tuning)[box]]
        return {(pitch + f) % 12 for pitch in tuning for f in range(min(frets), max(frets) + 1)}

    assert not {9, 3} <= available(first)
    assert {9, 3} <= available(dominant)


def test_group_weights_brief_outside_chord_by_duration() -> None:
    phrase = group([("C", 3), ("Gb7", 1)], "C", None)
    assert set(phrase["safe"]) == {0, 2, 4, 5, 7, 9, 11}
    assert set(phrase["anchors"]) == {0, 4, 7}
    assert phrase["line"] == [(4, 0), (4, 3)]


def test_repeat_passes_split_practice_groups_and_keep_performed_clock() -> None:
    bar = {"m": 8, "section": "A", "key": "C", "meter": 3}
    bars = [
        bar | {"pass": 1, "chords": [["N.C.", 1]]},
        bar | {"pass": 2, "chords": [["C", 1], ["G7", 2.5]]},
    ]
    result = build({"meter": 4, "bars": bars}, [[3, 5.0], [1, 1.25], [2, 2.75]])
    assert [(b["m"], b["pass"], b["start"]) for b in result["bars"]] == [(8, 1, 1.25), (8, 2, 2.75)]
    first, second = result["groups"]["4"]
    assert first["line"] == first["anchors"] == first["safe"] == []
    assert first["land"] is None and first["end"] == second["start"] == 2.75
    assert [t for _, t in second["line"]] == [2.75, 3.875]
    assert result["chords"][-1]["end"] == 5.0


def test_write_map_assigns_played_grips_only_to_overlapping_chords(tmp_path: Path) -> None:
    chart = tmp_path / "chart.json"
    bar = {"m": 1, "section": "A", "key": "C", "chords": [["C", 1], ["G7", 3]]}
    chart.write_text(json.dumps({"meter": 4, "bars": [bar]}))
    notes = {"piano": [[48, 0, 1, 1], [52, 0, 1, 1]], "guitar": [[55, 0, 1, 1]]}
    (tmp_path / "notes.json").write_text(json.dumps(notes))
    write_map(chart, [[1, 0.0], [2, 2.0]], tmp_path)
    result = json.loads((tmp_path / "map.json").read_text())
    first, second = result["chords"]
    assert first["played"] == [48, 52, 55] and second["played"] == []
    assert any(g["family"] == "played" for g in first["grips"])
    assert not any(g["family"] == "played" for g in second["grips"])
    assert result["status"] == "unconfirmed"


@pytest.mark.parametrize("family", ["piano", "guitar"])
def test_transcribe_uses_present_instrument_and_mono_model_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    manifest = tmp_path / "manifest.json"
    stems = {family: {"path": "take.wav"}, "drums": {"path": "unused.wav"}}
    manifest.write_text(json.dumps({"stems": stems}))
    sf.write(tmp_path / "take.wav", np.tile([0.125, 0.375], (4410, 1)), 44100)
    model = Mock()
    model.predict.return_value = [NoteSpan(55, 0.0012, 0.0928, 0.8764)]
    monkeypatch.setattr(played, "BasicPitch", lambda path: model)
    out = tmp_path / "notes.json"
    played.transcribe(manifest, out, tmp_path / "fake.onnx")
    model.predict.assert_called_once()
    (samples,) = model.predict.call_args.args
    assert samples.shape == (played.RATE // 10,) and samples.dtype == np.float32
    assert np.allclose(samples[32:-32], 0.25, atol=1e-4)
    assert model.predict.call_args.kwargs["family"] == ("guitar" if family == "guitar" else None)
    assert json.loads(out.read_text()) == {family: [[55, 0.001, 0.093, 0.876]]}


def test_serve_practice_page_and_score_renderer(server: str) -> None:
    renderer = "/vendor/alphatab/alphaTab.min.js"
    with urllib.request.urlopen(server + "/") as page:
        assert page.headers["Content-Type"] == "text/html"
        assert renderer in page.read().decode()
    with urllib.request.urlopen(server + renderer) as script:
        assert script.headers["Content-Type"] == "text/javascript"
        assert script.read()


def test_serve_rescans_completed_songs_and_rejects_saves_after_removal(
    server: str, tmp_path: Path
) -> None:
    entry = tmp_path / "new"
    entry.mkdir()
    meta = {"title": "Earlier", "artist": "A", "version": "demo", "audio": "mix.flac"}
    (entry / "song.json").write_text(json.dumps(meta))

    def ids() -> list[str]:
        with urllib.request.urlopen(server + "/songs") as response:
            return [row["id"] for row in json.load(response)]

    assert ids() == ["artist~v1"]
    (entry / "map.json").write_text("{}")
    assert ids() == ["new", "artist~v1"]
    with urllib.request.urlopen(server + "/s/new/boxes.json") as response:
        assert json.load(response) == {}
    (entry / "map.json").rename(entry / "map.old")
    assert ids() == ["artist~v1"]
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(urllib.request.Request(server + "/s/new/boxes", b'{"0": 2}'))
    assert err.value.code == 404 and not (entry / "boxes.json").exists()


def test_serve_missing_backing_clip_does_not_fall_back_to_full_mix(server: str) -> None:
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(server + "/s/artist~v1/clip?mix=backing&start=0&end=1")
    assert err.value.code == 404
