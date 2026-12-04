"""Model-free checks for the real guitar evaluation harness."""

from pathlib import Path

import numpy as np

from research.real_guitar_gt import aligned, make_backing, pairs, parse_tab, score, written_notes
from research.real_guitar_gt_report import paired_stats
from research.real_guitar_gt_verify import measured_cut


def tab_fixture(tmp_path: Path) -> Path:
    # Two bars per block, high to low strings as in the authored exercise.
    bars = [[["."] * 8 for _ in range(6)] for _ in range(8)]
    bars[0][2][0] = "9"
    bars[1][1][0] = "5"
    bars[1][1][1:4] = ["="] * 3
    bars[2][5][0] = "0"
    bars[4][5][0] = "0"
    bars[4][4][1] = "2"
    bars[4][4][7] = "2"
    bars[5][0][0:2] = ["x", "5"]
    bars[6][1] = ["10", "=", "b12", "=", "=", "=", "r10", "="]
    bars[7][0] = ["12", "=", "=", "=", "~", "~", "~", "~"]
    lines = []
    for i in range(0, 8, 2):
        for j, name in enumerate("eBGDAE"):
            lines.append(
                name + "  | " + " ".join(bars[i][j]) + " | " + " ".join(bars[i + 1][j]) + " |"
            )
    path = tmp_path / "tab.txt"
    path.write_text("\n".join(lines))
    return path


def test_tab_parse_and_disagreement(tmp_path: Path) -> None:
    notes, dead = parse_tab(tab_fixture(tmp_path))
    assert len(notes) == 9
    assert notes[0]["pitch"] == 64 and notes[0]["string"] == 3 and notes[0]["fret"] == 9
    assert notes[1]["end"] == 4.0
    assert notes[2]["kinds"] == ["palm_mute"]
    assert notes[3]["end"] == 40 * (1 / 3)
    assert notes[4]["end"] == 39 * (1 / 3)
    assert notes[-2]["kinds"] == ["bend"] and notes[-2]["pitch"] == 69
    assert notes[-1]["kinds"] == ["vibrato"]
    assert dead == [40 * (1 / 3)]
    attacks = [{"grid": n["start"], "attack": n["start"] + 0.01} for n in notes]
    corrected = aligned(notes, attacks, True)
    assert corrected[0]["pitch"] == 63 and corrected[0]["tab_disputed"]
    assert notes[0]["pitch"] == 64
    assert corrected[6]["pitch"] == 71 and corrected[6]["tab_disputed"]


def test_one_to_one_and_offset_tolerances() -> None:
    r = [{"start": 0.0, "end": 1.0, "pitch": 64, "string": 2, "fret": 5}]
    e = [
        {"start": 0.05, "end": 1.19, "pitch": 64, "string": 1, "fret": 0},
        {"start": 0.02, "end": 1.21, "pitch": 64, "string": 2, "fret": 5},
    ]
    assert len(pairs(r, e)) == 1
    assert len(pairs(r, e, offset=True)) == 1
    assert len(pairs(r, e, tab=True)) == 1
    s = score(r, e, True)
    assert s["onset_pitch_f1"] == 2 / 3 and s["tab_f1"] == 2 / 3
    assert not pairs(r, [{"start": 0.051, "end": 1.0, "pitch": 64}])


def test_backing_deterministic() -> None:
    a = make_backing(6000, 22 * 6000)
    b = make_backing(6000, 22 * 6000)
    assert a.shape == (132000, 2)
    assert np.array_equal(a, b) and np.std(a) > 0


def test_written_tab_ties(tmp_path: Path) -> None:
    p = tmp_path / "tab.xml"
    template = (
        "<note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration>"
        "{tie}<notations><technical><string>2</string><fret>5</fret>{mark}"
        "</technical></notations></note>"
    )
    p.write_text(
        "<score-partwise><part><measure><attributes><divisions>2</divisions>"
        "</attributes>"
        + template.format(tie='<tie type="start"/>', mark="<other-technical>P.M.</other-technical>")
        + template.format(tie='<tie type="stop"/>', mark="")
        + "</measure></part></score-partwise>"
    )
    result = written_notes(p, {"tempo": 120, "timeline": [{"start": 0.0}]})
    assert result == [
        {"pitch": 64, "string": 2, "fret": 5, "start": 0.0, "end": 0.5, "marks": ["P.M."]}
    ]


def test_cut_requires_large_envelope_drop() -> None:
    energy = np.ones(200) * 0.005
    energy[64:] = 0.0001
    receipt = measured_cut(energy, 0.0, 0.333, 0.66)
    assert receipt is not None and abs(receipt["end"] - 0.32) < 0.006
    assert measured_cut(np.ones(200) * 0.005, 0.0, 0.333, 0.66) is None


def test_pair_summary_cluster_and_sign() -> None:
    values = [("a", 0.5, 0.6), ("a", 0.4, 0.5), ("b", 0.7, 0.6)]
    result = paired_stats(values)
    assert result["n"] == 3 and result["wins"] == 2 and result["losses"] == 1
    assert abs(result["delta"] - 1 / 30) < 1e-8
    assert result == paired_stats(values)
