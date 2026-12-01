from xml.etree import ElementTree as ET

from acoustic.harmony_map import apply_harmony_map
from arrangement.allocation import arrange, parts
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
