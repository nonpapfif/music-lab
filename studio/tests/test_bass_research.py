"""Coverage for the bass TAB and bass transcription research harnesses."""

from pathlib import Path

from arrangement.bass_fingering import Weights


def test_research_loader_maps_idmt_strings_and_drops_harmonics(tmp_path: Path) -> None:
    from research.bass_tab import load, oracle_accuracy

    (tmp_path / "annotation").mkdir()
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio" / "001.wav").write_bytes(b"audio")
    events = "".join(
        f"<event><pitch>{p}</pitch><onsetSec>{t}</onsetSec><offsetSec>{t + 0.4}</offsetSec>"
        f"<fretNumber>{f}</fretNumber><stringNumber>{s}</stringNumber></event>"
        for p, t, f, s in ((33, 0.0, 5, 1), (38, 0.5, 5, 2), (67, 1.0, 5, 4))
    )
    (tmp_path / "annotation" / "001.xml").write_text(
        "<instrumentRecording><globalParameter><instrumentTuning>28,33,38,43"
        f"</instrumentTuning></globalParameter><transcription>{events}</transcription>"
        "</instrumentRecording>"
    )
    item = load(tmp_path, "001")
    assert item["excluded_harmonics"] == 1
    assert [(n["string"], n["fret"]) for n in item["reference"]] == [(4, 5), (3, 5)]
    assert oracle_accuracy(item, None) == 0.0
    assert oracle_accuracy(item, Weights()) == 1.0


def test_octave_collapse_keeps_strongest_simultaneous_note() -> None:
    from research.bass_transcription import collapse_octaves

    notes = [
        {"pitch": 33, "start": 0.0, "end": 0.5, "score": 0.9},
        {"pitch": 45, "start": 0.02, "end": 0.4, "score": 0.5},
        {"pitch": 40, "start": 0.03, "end": 0.4, "score": 0.4},
        {"pitch": 45, "start": 1.0, "end": 1.4, "score": 0.5},
    ]
    assert [n["pitch"] for n in collapse_octaves(notes)] == [33, 40, 45]
