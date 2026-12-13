from typing import Any

from improv.tab import (
    BASS,
    Glyph,
    Part,
    Shape,
    Staff,
    System,
    beat_at,
    marks_of,
    page_of,
    read_bar,
    signs,
)

NOTE = Staff((100.0, 104.0, 108.0, 112.0, 116.0), 0.0, 200.0)
TAB = Staff((150.0, 156.0, 162.0, 168.0), 0.0, 200.0)
PART = Part("bass", NOTE, TAB, BASS[1:5], 0x3F, (60.0, 130.0), 4.0)


def head(x: float, step: int = 0, code: int = 0xCF, w: float = 5.3) -> Glyph:
    return Glyph(code, "Maestro", x + w / 2, 116.0 - step * 2.0, w, 4.3)


def digit(x: float, line: int, text: str = "3", h: float = 4.0) -> list[Glyph]:
    return [
        Glyph(c, "Verdana-Bold", x + 3.6 * i, TAB.ys[line - 1], 3.6, h) for i, c in enumerate(text)
    ]


def stem(x: float, step: int = 0) -> Shape:
    return Shape(x + 4.1, 116.0 - step * 2.0 - 14.4, x + 5.3, 116.0 - step * 2.0)


def beam(x0: float, x1: float, y: float) -> Shape:
    return Shape(x0, y, x1, y + 2.0, True, ((x0, y, x1, y + 2.0),))


def flag(x: float) -> Glyph:
    return Glyph(0x6A, "Maestro", x + 6.25, 116.0 - 14.4 + 6.5, 4.3, 13.1)


def rest(x: float, code: int) -> Glyph:
    return Glyph(code, "Maestro", x + 2.1, 108.0, 4.2, 12.0)


def bar(gl: list[Glyph], sh: list[Shape] | None = None, **kw: Any) -> dict[str, Any]:
    page = page_of(gl, sh or [])
    return read_bar(page, PART, 0.0, 120.0, kw.pop("meter", (4, 4)), kw.pop("key", 0), **kw)


def quarters(count: int, frets: list[str]) -> tuple[list[Glyph], list[Shape]]:
    gl: list[Glyph] = []
    sh: list[Shape] = []
    for i in range(count):
        x = 10.0 + 25.0 * i
        gl += [head(x), *digit(x, 4, frets[i])]
        sh.append(stem(x))
    return gl, sh


def test_two_digit_fret_and_string_by_height() -> None:
    gl = [head(10.0, 10), *digit(10.0, 1, "12")] + [head(35.0, 0), *digit(35.0, 4, "0")]
    info = bar(gl, [stem(10.0, 10), stem(35.0)])
    assert info["notes"][0][2:4] == [1, 12]
    assert info["notes"][1][2:4] == [4, 0]


def test_duration_from_flag_beam_dot_half_whole() -> None:
    top = stem(10.0).y0
    assert bar([head(10.0)], [stem(10.0)])["_cols"] == [(10.0, 1.0)]
    eighth = bar([head(10.0), flag(10.0), *digit(10.0, 4), rest(60.0, 0xCE)], [stem(10.0)])
    assert eighth["bad"] == ["sum"]
    beamed = [stem(10.0), stem(35.0), beam(14.0, 40.0, top)]
    notes = bar(
        [head(10.0), *digit(10.0, 4), head(35.0), *digit(35.0, 4), rest(60.0, 0xEE)], beamed
    )
    assert [n[1] for n in notes["notes"]] == [0.5, 0.5]
    sixteenth = beamed + [beam(14.0, 20.0, top + 3.0)]
    notes = bar([head(10.0), *digit(10.0, 4), head(35.0), *digit(35.0, 4)], sixteenth)
    assert [n[1] for n in notes["notes"]] == [0.25, 0.5]
    half = bar([head(10.0, code=0xFA), *digit(10.0, 4), rest(60.0, 0xEE)])
    assert half["bad"] == [] and half["notes"][0][1] == 2.0
    whole = bar([head(10.0, code=0x77), *digit(10.0, 4)])
    assert whole["bad"] == [] and whole["notes"][0][1] == 4.0
    dotted = bar(
        [head(10.0), Glyph(0x2E, "Maestro", 17.0, 112.0, 1.7, 1.7), *digit(10.0, 4)], [stem(10.0)]
    )
    assert dotted["notes"][0][1] == 1.5


def test_sum_check_pitch_check_and_pickup_alignment() -> None:
    gl, sh = quarters(4, ["3"] * 4)
    assert bar(gl, sh)["bad"] == []
    gl, sh = quarters(3, ["3"] * 3)
    assert "sum" in bar(gl, sh)["bad"]
    pickup = bar(gl, sh, pickup=True)
    assert "sum" not in pickup["bad"] and pickup["notes"][0][0] == 2.0
    gl, sh = quarters(4, ["3", "3", "5", "3"])
    wrong = bar(gl, sh)
    assert "pitch" in wrong["bad"] and wrong["_n"] == 4 and wrong["_ok"] == 3


def test_accidental_persists_in_bar_and_key_signature_applies() -> None:
    gl, sh = quarters(4, ["4"] * 4)
    sharp = Glyph(0x23, "Maestro", 6.0, 116.0, 4.0, 11.4)
    assert bar([*gl, sharp], sh)["bad"] == []
    gl, sh = quarters(4, ["3"] * 4)
    assert bar(gl, sh, key=1)["bad"] == []


def test_dead_note_comes_from_maestro_x_in_tab_not_a_tie() -> None:
    gl = [head(10.0, code=0xC0, w=4.5), Glyph(0xC0, "Maestro", 12.0, TAB.ys[3], 4.5, 5.2)]
    gl += [rest(40.0, 0xE4), rest(60.0, 0xEE), rest(80.0, 0xCE)]
    info = bar(gl, [stem(10.0)])
    assert info["notes"] == [[1.0, 1.0, 4, 0, "x"]]
    assert "count" not in info["bad"]


def test_tie_needs_same_pitch_before_and_copies_its_string_and_fret() -> None:
    gl, sh = quarters(4, ["3"] * 4)
    gl = [g for g in gl if not (g.code == "3" and 59.0 < g.x < 80.0)]
    info = bar(gl, sh, last={31: (4, 3)})
    assert info["notes"][2] == [3.0, 1.0, 4, 3, "t"] and info["bad"] == []
    other = [head(60.0, 2) if g.code == 0xCF and 59.0 < g.x < 70.0 else g for g in gl]
    lone = bar(other, sh)
    assert "count" in lone["bad"] and lone["notes"][2][4] == "?"


def test_triplet_label_scales_only_the_group_under_it() -> None:
    gl: list[Glyph] = []
    sh: list[Shape] = []
    for i in range(3):
        x = 10.0 + 12.0 * i
        gl += [head(x), *digit(x, 4), flag(x)]
        sh.append(stem(x))
    gl += [
        Glyph("3", "TimesNewRomanPS-ItalicMT", 24.0, 90.0, 3.0, 5.0),
        rest(60.0, 0xEE),
        rest(80.0, 0xCE),
    ]
    info = bar(gl, sh)
    assert info["bad"] == [] and info["notes"][0][1] == round(1 / 3 * 48) / 48


def test_simile_one_and_two_bar_and_slash_and_whole_rest() -> None:
    assert bar([Glyph(0xD4, "Maestro", 60.0, 108.0, 11.0, 9.0)])["kind"] == "simile"
    two = bar([Glyph(0xC7, "Maestro", 118.0, 108.0, 14.0, 9.0)])
    assert two["kind"] == "simile" and two["of"] == 2 and two["bad"] == []
    nxt = read_bar(
        page_of([Glyph(0xC7, "Maestro", 118.0, 108.0, 14.0, 9.0)], []),
        PART,
        120.0,
        240.0,
        (4, 4),
        0,
    )
    assert nxt["kind"] == "simile" and nxt["of"] == 2
    assert bar([Glyph(0xD5, "Maestro", 60.0, 108.0, 40.0, 9.0)])["kind"] == "slash"
    assert bar([rest(40.0, 0xB7)])["kind"] == "rest" and bar([rest(40.0, 0xB7)])["bad"] == []


def test_vocal_only_bar_carries_meter_and_key_and_first_bar_reads_key() -> None:
    page = page_of([Glyph(0x62, "Maestro", 20.0, 108.0, 3.5, 9.8)], [])
    assert signs(page, NOTE, 0.0, 60.0, (3, 4), 0, True, True) == ((3, 4), -1)
    assert signs(page, NOTE, 60.0, 120.0, (3, 4), -1, False, False) == ((3, 4), -1)
    assert signs(page, NOTE, 60.0, 120.0, (3, 4), -1, True, False) == ((3, 4), -1)
    sig = [
        Glyph(0x32, "Maestro", 70.0, 104.0, 6.0, 8.0),
        Glyph(0x34, "Maestro", 70.0, 112.0, 6.0, 8.0),
    ]
    assert signs(page_of(sig, []), NOTE, 60.0, 120.0, (4, 4), 0, False, False)[0] == (2, 4)


def test_common_time_glyph_outside_the_staff_is_ignored() -> None:
    far = Glyph(0x63, "Maestro", 70.0, 180.0, 6.9, 8.2)
    assert signs(page_of([far], []), NOTE, 60.0, 120.0, (3, 4), 0, False, False)[0] == (3, 4)


def test_repeat_count_text_is_a_times_mark_not_a_volta() -> None:
    chars = [
        Glyph(c, "TimesNewRomanPSMT", 62.0 + 4 * i, 80.0, 3.5, 5.0) for i, c in enumerate("<2x>")
    ]
    system = System(60.0, 180.0, [NOTE, TAB])
    marks = marks_of(page_of(chars, []), system, [(0.0, 0.0), (120.0, 120.0)], [(0.0, 120.0)])
    assert marks == [["times:2"]]


def test_volta_number_comes_from_the_bracket_shape() -> None:
    label = [Glyph("1", "TimesNewRomanPSMT", 32.0, 90.0, 3.5, 5.0)]
    system = System(60.0, 180.0, [NOTE, TAB])
    ranges = [(0.0, 100.0), (101.0, 190.0)]
    marks = marks_of(page_of(label, [Shape(30.0, 84.0, 198.0, 96.0)]), system, [], ranges)
    assert marks == [["volta:1"], ["volta:1"]]
    assert marks_of(page_of(label, []), system, [], ranges) == [[], []]


def test_chord_beat_snaps_to_a_column_else_interpolates_inside_the_bar() -> None:
    cols = [(20.0, 1.0), (60.0, 3.0)]
    assert beat_at(cols, 22.0, 0.0, 100.0, 4.0) == 1.0
    assert beat_at(cols, 40.0, 0.0, 100.0, 4.0) == 2.0
    assert beat_at([], 50.0, 0.0, 100.0, 4.0) == 3.0
    assert beat_at(cols, 5.0, 0.0, 100.0, 4.0) == 1.0


def test_overlapping_heads_on_one_step_are_a_chord_with_the_second_one_step_lower() -> None:
    gl = [head(10.0, 4), head(14.6, 4), *digit(10.0, 1, "5"), *digit(10.0, 2, "7")]
    gl += [rest(60.0, 0xEE), rest(80.0, 0xCE)]
    info = bar(gl, [stem(14.6, 4)])
    assert len({n[0] for n in info["notes"]}) == 1


def test_sextuplet_mark_scales_sixteenths_to_one_beat() -> None:
    gl: list[Glyph] = []
    sh = [beam(14.0, 70.0, 100.0), beam(14.0, 70.0, 103.0)]
    for i in range(6):
        x = 10.0 + 10.0 * i
        gl += [head(x), *digit(x, 4)]
        sh.append(stem(x))
    gl.append(Glyph("6", "TimesNewRoman-Italic", 40.0, 125.0, 4.0, 5.0))
    info = bar(gl, sh)
    assert round(sum(n[1] for n in info["notes"]), 2) == 1.0


def test_dots_beside_any_head_of_a_wide_chord_count() -> None:
    dots = [Glyph(0x2E, "Maestro", 17.0, y, 1.7, 1.7) for y in (102.0, 114.0)]
    gl = [head(10.0, code=0xFA), head(10.0, 8, 0xFA), *digit(10.0, 4), *digit(10.0, 3, "12")]
    info = bar([*gl, *dots, rest(60.0, 0xCE)], [stem(10.0, 8)])
    assert info["bad"] == [] and info["notes"][0][1] == 3.0


def test_diamond_slash_is_half_with_stem_and_whole_without() -> None:
    diamond = Glyph(0x7C, "Maestro", 14.2, 108.0, 8.4, 8.4)
    half = bar([diamond, rest(60.0, 0xEE)], [stem(10.0)])
    assert half["kind"] == "slash" and half["bad"] == []
    assert bar([diamond])["bad"] == []


def test_tie_over_the_barline_keeps_the_accidental() -> None:
    gl = [head(10.0, code=0x77), *digit(10.0, 4, "4")]
    arc = Shape(-40.0, 118.0, 10.5, 122.0, True)
    assert bar(gl, [arc], prev={"acc": {18: 1}, "bent": False})["bad"] == []
    assert "pitch" in bar(gl, [arc])["bad"]


def test_choke_mark_above_the_tab_allows_a_bent_pitch() -> None:
    gl = [head(10.0, 2, 0x77), *digit(10.0, 4, "5")]
    choke = Glyph("C", "TimesNewRomanPSMT", 13.0, 145.0, 4.5, 5.3)
    assert bar([*gl, choke])["bad"] == []
    assert "pitch" in bar(gl)["bad"]


def test_flat_on_a_ledger_note_is_not_a_key_signature() -> None:
    flat = Glyph(0x62, "Maestro", 20.0, 119.55, 3.5, 9.8)
    page = page_of([flat, head(23.0, -3)], [])
    assert signs(page, NOTE, 0.0, 60.0, (4, 4), 0, True, True) == ((4, 4), 0)
