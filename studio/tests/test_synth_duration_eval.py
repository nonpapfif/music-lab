from acoustic.note_model import NoteSpan
from research.synth_duration import measure, paired_interval


def test_duration_metrics_match_offsets_and_include_misses() -> None:
    expected = [NoteSpan(60, 0.0, 2.0, 1), NoteSpan(64, 0.0, 2.0, 1)]
    estimated = [NoteSpan(60, 0.0, 1.0, 1), NoteSpan(64, 0.0, 2.0, 1)]
    measured = measure(expected, estimated)
    assert measured["onset_f1"] == 1.0
    assert measured["offset_f1"] == 0.5
    assert measured["duration_mae"] == 0.5
    assert measured["duration_bias"] == -0.5
    assert measured["sustain_iou"] == 0.75
    assert measure(expected, [])["duration_mae"] is None
    assert measure(expected, [])["sustain_iou"] == 0


def test_interval_is_paired() -> None:
    result = paired_interval([0.1, 0.3], [0.2, 0.4])
    assert 0.099 < result["low"] <= result["high"] < 0.101
    assert result["better"] == 2
