from xml.etree import ElementTree as ET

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
