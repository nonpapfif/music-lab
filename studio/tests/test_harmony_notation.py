from xml.etree import ElementTree as ET

import pytest

from acoustic.harmony_map import apply_harmony_map
from arrangement.allocation import arrange, parts
from arrangement.score.clock import ScoreClock
from arrangement.score.markings import ScoreMarkings
from arrangement.score.notation import score_xml
from tests.test_harmony_map import vamp


def test_local_key_and_bass_anticipation_in_score() -> None:
    source = vamp(36)
    apply_harmony_map(source)
    p = {
        "name": "Rhythm",
        "players": [
            {
                "id": "Bass",
                "instrument": "bass",
                "range": [28, 67],
                "polyphony": 2,
                "roles": ["bass"],
                "level": 3,
            }
        ],
    }
    rows = arrange(source, p)
    xml = ET.fromstring(score_xml("Vamp", 120, list(parts(source, p, rows)), rows, source))
    assert xml.findtext(".//key/fifths") == "-3"
    assert xml.findtext(".//harmony/bass/bass-step") == "D"
    assert xml.find(".//harmony[@type='implied']") is not None


def test_rehearsal_sections_do_not_move_key_windows() -> None:
    source = vamp(36)
    apply_harmony_map(source)
    clock = ScoreClock.from_source(source, len(source["timeline"]))
    expected = ScoreMarkings(source, clock).key_changes
    regions = source["local_key_candidates"]
    assert expected == {1: "C minor"}
    source["key_sections"] = [{"start_bar": 1, "end_bar": 8}]
    source["sections"] = [
        {"name": f"Section {bar}", "start_bar": bar, "end_bar": bar + 1} for bar in range(1, 9, 2)
    ]
    apply_harmony_map(source)
    assert source["local_key_candidates"] == regions
    assert ScoreMarkings(source, clock).key_changes == expected


@pytest.mark.parametrize(
    ("global_key", "supplied", "regions", "expected"),
    [
        ("A major", None, [(3, 4, "F# minor")], {1: "A major", 3: "F# minor", 5: "A major"}),
        ("A major", None, [(3, 4, "A major")], {1: "A major"}),
        ("A major", None, [(1, 2, "F# minor")], {1: "F# minor", 3: "A major"}),
        (None, None, [(3, 4, "F# minor")], {3: "F# minor", 5: None}),
        (None, None, [(1, 2, "F# minor")], {1: "F# minor", 3: None}),
        ("A major", "C major", [(3, 4, "F# minor")], {1: "C major"}),
        ("D# major", None, [(3, 4, "Eb major")], {1: "Eb major"}),
        ("Eb major", None, [(3, 4, "D# major")], {1: "Eb major"}),
        ("F# major", None, [(3, 4, "Gb major")], {1: "Gb major"}),
        (
            "C# major",
            None,
            [(3, 4, "Db minor")],
            {1: "C# major", 3: "C# minor", 5: "C# major"},
        ),
        (None, None, [(1, 2, "D# major"), (3, 4, "Eb major")], {1: "Eb major", 5: None}),
        ("D# major", "F# major", [(3, 4, "Gb major")], {1: "F# major"}),
    ],
)
def test_key_events_use_global_estimate_outside_regions(
    global_key: str | None,
    supplied: str | None,
    regions: list[tuple[int, int, str]],
    expected: dict[int, str | None],
) -> None:
    source = {
        "tempo": 120,
        "key": supplied,
        "key_candidate": global_key,
        "local_key_candidates": [
            {"start_bar": start, "end_bar": end, "name": name} for start, end, name in regions
        ],
    }
    marks = ScoreMarkings(source, ScoreClock.from_source(source, 6))
    assert marks.key_changes == expected
    for bar in range(1, 7):
        if bar not in expected:
            assert marks.key_label(bar) is None
        elif expected[bar] is None:
            assert marks.key_label(bar) == "Local key uncertain"
        else:
            prefix = "Key: " if supplied else "Estimated key: "
            assert marks.key_label(bar) == prefix + str(expected[bar])


def test_enharmonic_key_names_do_not_duplicate_printed_signatures() -> None:
    source = vamp(36)
    source["key_candidate"] = "D# major"
    source["local_key_candidates"] = [
        {"start_bar": 3, "end_bar": 4, "name": "Eb major"},
        {"start_bar": 5, "end_bar": 6, "name": "B major"},
    ]
    source["ensemble_chord_candidates"] = [
        {"bar": 1, "step": 0, "through_bar": 4, "symbol": "D#/A#"}
    ]
    p = {
        "name": "Bass",
        "players": [
            {
                "id": "Bass",
                "instrument": "bass",
                "range": [28, 67],
                "polyphony": 2,
                "roles": ["bass"],
                "level": 3,
            }
        ],
    }
    rows = arrange(source, p)
    xml = ET.fromstring(score_xml("Vamp", 120, list(parts(source, p, rows)), rows, source))
    assert [
        (measure.attrib["number"], key.findtext("fifths"), key.findtext("mode"))
        for measure in xml.findall(".//measure")
        for key in measure.findall("attributes/key")
    ] == [("1", "-3", "major"), ("5", "5", "major"), ("7", "-3", "major")]
    words = [node.text for node in xml.findall(".//words")]
    assert words.count("Estimated key: Eb major") == 2
    assert words.count("Estimated key: B major") == 1
    assert "Estimated key: D# major" not in words
    assert xml.findtext(".//measure[@number='1']/harmony/root/root-step") == "E"
    assert xml.findtext(".//measure[@number='1']/harmony/root/root-alter") == "-1"
    assert xml.find(".//measure[@number='3']/harmony") is None
    assert source["key_candidate"] == "D# major"
