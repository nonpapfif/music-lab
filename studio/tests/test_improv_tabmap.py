import json
from pathlib import Path
from typing import Any

from improv.song import write_map
from improv.tab import Glyph, Shape, Staff, System, finish, marks_of, page_of
from improv.tabmap import atex, chart, expand, licks, norm, rests, sections, unroll, write_chart

TUNE = [64, 59, 55, 50, 45, 40]


def row(m: int, marks: list[str] | None = None, chords: Any = None, **parts: Any) -> dict[str, Any]:
    return {
        "m": m,
        "page": 1,
        "meter": [4, 4],
        "key": "E",
        "marks": marks or [],
        "chords": chords or [],
        "parts": parts,
    }


def notes(*cells: Any) -> dict[str, Any]:
    return {"kind": "notes", "ok": True, "bad": [], "notes": [list(c) for c in cells]}


def tab(bars: list[dict[str, Any]], order: list[list[int]] | None = None) -> dict[str, Any]:
    return {
        "source": {"path": "x.pdf", "sha256": "abc"},
        "tempo": 120,
        "parts": {"gt": {"tuning": TUNE, "offset": 0}},
        "bars": bars,
        "order": order or [],
    }


def test_uniform_semitone_offset_is_stored_and_rerun_matches(tmp_path: Path) -> None:
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"x")

    def bar(m: int, d: list[int]) -> dict[str, Any]:
        info = {"kind": "notes", "bad": [], "notes": [], "_n": len(d), "_ok": d.count(0), "_d": d}
        return row(m, chords=[["E", 1.0]], gt=info) | {"key": 0}

    bad = [bar(m, [1, 1, 1, 1]) for m in range(1, 9)]
    found = finish(pdf, bad, [], 120, {"gt": TUNE}, {})
    assert found["check"]["gt"]["offset"] == 1
    mixed = [bar(1, [1, 1, 1, 1]), bar(2, [0, 0, 0, 0]), bar(3, [0, 0, 0, 0])]
    assert finish(pdf, mixed, [], 120, {"gt": TUNE}, {})["check"]["gt"]["offset"] == 0
    again = [bar(m, [0, 0, 0, 0]) for m in range(1, 3)]
    done = finish(pdf, again, [], 120, {"gt": [t + 1 for t in TUNE]}, {"gt": 1})
    assert done["parts"]["gt"]["offset"] == 1 and done["check"]["gt"]["offset"] == 0


def test_unroll_repeat_volta_and_times_and_ranges() -> None:
    bars = [row(m) for m in range(1, 9)]
    bars[1]["marks"] = ["repeat_start"]
    bars[4]["marks"] = ["volta:1"]
    bars[5]["marks"] = ["repeat_end", "volta:1"]
    bars[6]["marks"] = ["volta:2"]
    assert unroll(bars) == [[1, 6], [2, 4], [7, 8]]
    plain = [row(m) for m in range(1, 4)]
    assert unroll(plain) == [[1, 3]]
    plain[0]["marks"] = ["repeat_start"]
    plain[1]["marks"] = ["repeat_end", "times:3"]
    assert expand(unroll(plain)) == [1, 2, 1, 2, 1, 2, 3]


def test_sections_use_double_barlines_and_repeat_starts() -> None:
    bars = [row(m) for m in range(1, 8)]
    bars[1]["marks"] = ["double"]
    bars[3]["marks"] = ["repeat_start"]
    bars[4]["marks"] = ["double"]
    assert sections(bars) == ["A", "A", "A", "B", "B", "B", "B"]


def test_chord_names_are_normalised_and_bad_ones_listed() -> None:
    assert norm("C(add9)") == "Cadd9" and norm("B5") == "Bomit3" and norm("(N.C)") == "N.C."
    assert norm("G5/D") == "Gomit3/D"
    bars = [
        row(1, chords=[["Em", 1.0], ["/D", 3.0]]),
        row(2, chords=[["A7/C#D", 1.0]]),
        row(3, chords=[["C(add9)", 1.0]], gt={"kind": "simile", "of": 1, "bad": [], "notes": []}),
    ]
    bars[2]["meter"] = [3, 4]
    got, fails, _ = chart(tab(bars))
    assert got["bars"][0]["chords"] == [["Em", 1.0], ["Em/D", 3.0]]
    assert fails == [[2, "A7/C#D"]]
    assert got["meter"] == 4 and got["bars"][2]["meter"] == 3 and got["tempo"] == 120


def test_chart_walks_order_sets_pass_and_carries_first_chord() -> None:
    bars = [row(1), row(2, chords=[["G", 1.0]]), row(3, chords=[["C", 1.0]])]
    got, fails, _ = chart(tab(bars, [[1, 2], [2, 3]]))
    assert fails == []
    assert [(b["m"], b["pass"]) for b in got["bars"]] == [(1, 1), (2, 1), (2, 2), (3, 1)]
    assert got["bars"][0]["chords"] == [["N.C.", 1]]


def test_atex_bars_ties_chords_rests_dead_notes_and_meter() -> None:
    first = notes((1.0, 1.0, 2, 3), (2.0, 0.5, 3, 0, "x"), (2.5, 0.5, 4, 5), (3.0, 1.0, 5, 3))
    first["notes"] += [[3.0, 1.0, 4, 2]]
    bars = [row(1, gt=first), row(2, gt={"kind": "rest", "bad": [], "notes": []})]
    bars[1]["meter"] = [3, 4]
    text = atex(tab(bars))
    lines = text.splitlines()
    assert lines[0] == "\\tempo 120" and lines[1] == '\\track "Gt"'
    assert "\\tuning (e4 b3 g3 d3 a2 e2)" in lines
    assert "\\ts (4 4)" in text and "\\ts (3 4)" in text
    assert "3.2.4 x.3.8 5.4.8 (2.4 3.5).4 r.4 |" in text
    assert lines[-1] == "\\ts (3 4) r.2 {d} |"


def test_atex_problem_bar_becomes_rest_and_simile_copies_source() -> None:
    bad = {"kind": "notes", "ok": False, "bad": ["pitch"], "notes": [[1.0, 1.0, 1, 1]]}
    good = notes((1.0, 4.0, 2, 3))
    bars = [row(1, gt=bad), row(2, gt=good), row(3, gt={"kind": "simile", "of": 1, "ok": True})]
    body = atex(tab(bars)).splitlines()
    assert body[-3].endswith("r.1 |") and body[-2] == "3.2.1 |" and body[-1] == "3.2.1 |"


def test_licks_need_three_single_notes_and_skip_bad_bars() -> None:
    run = notes((1.0, 0.5, 2, 3), (1.5, 0.5, 2, 5), (2.0, 1.0, 3, 0))
    chordal = notes((1.0, 1.0, 1, 1), (1.0, 1.0, 2, 2), (2.0, 1.0, 3, 3))
    bars = [row(1, gt=run), row(2, gt=chordal), row(3, gt={"kind": "rest", "notes": []})]
    got = licks(tab(bars))
    assert got == [{"bar": 0, "part": "gt", "notes": [[0, 2, 2, 3], [2, 2, 2, 5], [4, 4, 3, 0]]}]
    assert licks(tab(bars, [[3, 3], [1, 1]])) == [{**got[0], "bar": 1}]


def test_write_map_adds_score_and_licks_only_when_tab_json_sits_beside_chart(
    tmp_path: Path,
) -> None:
    bars = [
        row(1, chords=[["E", 1.0]], gt=notes((1.0, 1.0, 2, 3), (2.0, 1.0, 2, 3), (3.0, 1.0, 2, 3)))
    ]
    bars.append(row(2, chords=[["A", 1.0]], gt=notes((1.0, 4.0, 1, 0))))
    data = tab(bars)
    chart_json = chart(data)[0]
    home = tmp_path / "home"
    home.mkdir()
    (home / "chart.json").write_text(json.dumps(chart_json))
    write_map(home / "chart.json", [[1, 0.0], [3, 4.0]], home / "plain")
    assert not (home / "plain" / "score.atex").exists()
    (home / "tab.json").write_text(json.dumps(data))
    write_map(home / "chart.json", [[1, 0.0], [3, 4.0]], home / "map")
    made = json.loads((home / "map" / "map.json").read_text())
    assert made["licks"][0]["bar"] == 0 and (home / "map" / "score.atex").read_text() == atex(data)


def test_simile_chain_resolves_to_the_last_real_bar() -> None:
    sim = {"kind": "simile", "of": 1, "ok": True, "bad": [], "notes": []}
    bars = [row(1, gt=notes((1.0, 4.0, 2, 3))), row(2, gt=sim), row(3, gt=sim), row(4, gt=sim)]
    text = atex(tab(bars)).splitlines()
    assert text[-3:] == ["3.2.1 |"] * 3 or text[-1] == "3.2.1 |"
    assert all(line.endswith("3.2.1 |") for line in text[-4:])
    assert len(licks(tab(bars))) == 0
    run = notes((1.0, 0.5, 2, 3), (1.5, 0.5, 2, 5), (2.0, 1.0, 3, 0))
    chain = [row(1, gt=run), row(2, gt=sim), row(3, gt=sim)]
    assert [x["bar"] for x in licks(tab(chain))] == [0, 1, 2]


def test_three_endings_and_times_only_from_the_end_bar() -> None:
    bars = [row(m) for m in range(1, 8)]
    bars[0]["marks"] = ["repeat_start"]
    bars[2]["marks"] = ["volta:1,2", "repeat_end"]
    bars[3]["marks"] = ["volta:3"]
    assert expand(unroll(bars)) == [1, 2, 3, 1, 2, 3, 1, 2, 4, 5, 6, 7]
    plain = [row(m) for m in range(1, 5)]
    plain[0]["marks"] = ["repeat_start"]
    plain[1]["marks"] = ["times:4"]
    plain[2]["marks"] = ["repeat_end"]
    assert expand(unroll(plain)) == [1, 2, 3, 1, 2, 3, 4]
    plain[2]["marks"] = ["repeat_end", "times:3"]
    assert expand(unroll(plain)) == [1, 2, 3, 1, 2, 3, 1, 2, 3, 4]


def test_open_volta_bracket_label_carries_into_the_next_system() -> None:
    note = Staff((100.0, 104.0, 108.0, 112.0, 116.0), 30.0, 200.0)
    system = System(60.0, 180.0, [note, note])
    box = Shape(33.0, 84.0, 198.0, 96.0)
    ranges = [(40.0, 100.0), (101.0, 190.0)]
    page = page_of([Glyph("1", "TimesNewRomanPSMT", 36.0, 90.0, 3.5, 5.0)], [])
    assert marks_of(page, system, [], ranges, "2") == [[], []]
    assert marks_of(page_of([], [box]), system, [], ranges, "2") == [["volta:2"], ["volta:2"]]
    assert marks_of(page_of([], [box]), system, [], ranges) == [[], []]


def test_rests_use_binary_values_and_absorb_leftovers() -> None:
    assert rests(2.5) == ["r.2", "r.8"]
    assert rests(2.75) == ["r.2", "r.8 {d}"]
    assert rests(1.375) == ["r.4", "r.16 {d}"]
    assert rests(1.0 + 0.04) == ["r.4"]
    assert rests(1 / 3) == ["r.8 {tu 3}"]
    assert rests(4.0) == ["r.1"]


def test_lone_slash_chords_follow_the_previous_chord() -> None:
    bars = [
        row(1, chords=[["C/E", 1.0], ["/G", 3.0]]),
        row(2, chords=[["N.C.", 1.0], ["/G", 2.0], ["D", 3.0]]),
        row(3, chords=[["/A", 1.0]]),
    ]
    got, fails, warns = chart(tab(bars))
    assert got["bars"][0]["chords"] == [["C/E", 1.0], ["C/G", 3.0]]
    assert got["bars"][1]["chords"] == [["N.C.", 1.0], ["D", 3.0]]
    assert warns == [[2, "/G"]] and fails == []
    assert got["bars"][2]["chords"] == [["D/A", 1.0]]


def test_write_chart_overwrites_its_own_output_but_not_a_hand_made_chart(tmp_path: Path) -> None:
    data = tab([row(1, chords=[["E", 1.0]], gt=notes((1.0, 4.0, 2, 3)))])
    data["source"] = {"path": "x.pdf", "sha256": "abc"}
    first = write_chart(data, tmp_path)[0]
    assert first == tmp_path / "chart.json"
    assert json.loads(first.read_text())["source"] == "improv tab abc"
    data["tempo"] = 99
    assert write_chart(data, tmp_path)[0] == first
    assert json.loads(first.read_text())["tempo"] == 99
    first.write_text(json.dumps({"meter": 4, "tempo": 1, "bars": []}))
    assert write_chart(data, tmp_path)[0] == tmp_path / "chart.tab.json"
    assert json.loads(first.read_text())["tempo"] == 1


def test_write_map_drops_stale_score_when_bar_counts_differ(tmp_path: Path, capsys: Any) -> None:
    bars = [row(1, chords=[["E", 1.0]], gt=notes((1.0, 4.0, 2, 3)))]
    bars.append(row(2, chords=[["A", 1.0]], gt=notes((1.0, 4.0, 2, 3))))
    data = tab(bars)
    data["source"] = {"path": "x.pdf", "sha256": "abc"}
    home = tmp_path / "home"
    home.mkdir()
    (home / "chart.json").write_text(json.dumps(chart(data)[0]))
    (home / "tab.json").write_text(json.dumps(data))
    write_map(home / "chart.json", [[1, 0.0], [3, 4.0]], home / "map")
    assert (home / "map" / "score.atex").exists()
    data["order"] = [[1, 1]]
    (home / "tab.json").write_text(json.dumps(data))
    write_map(home / "chart.json", [[1, 0.0], [3, 4.0]], home / "map")
    assert not (home / "map" / "score.atex").exists()
    assert "warning" in capsys.readouterr().out


def test_bass_part_gets_a_bass_clef_and_guitar_does_not() -> None:
    data = tab([row(1, gt=notes((1.0, 4.0, 2, 3)))])
    data["parts"]["bass"] = {"tuning": [43, 38, 33, 28, 23], "offset": 0}
    data["bars"][0]["parts"]["bass"] = notes((1.0, 4.0, 5, 4))
    lines = atex(data).splitlines()
    assert lines.count("\\clef F4") == 1
    assert lines[lines.index('\\track "Bass"') + 2] == "\\clef F4"
