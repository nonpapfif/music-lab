import numpy as np
import pytest

from acoustic.guitar_contour import Contour
from acoustic.guitar_events import FEATURES, STEP, events, merge_bend
from acoustic.note_model import NoteSpan


def fixture(motion: np.ndarray) -> Contour:
    t = np.arange(len(motion) + 20, dtype=np.float64) * STEP
    pitch = np.r_[60 + motion, np.full(20, np.nan)]
    return Contour(
        t,
        pitch,
        np.where(np.isfinite(pitch), 0.99, 0),
        np.where(np.isfinite(pitch), 0.1, 0),
        np.zeros(len(t)),
    )


@pytest.mark.parametrize("amount,release", [(1, False), (2, False), (2, True)])
def test_bend_and_merge(amount: int, release: bool) -> None:
    t = np.arange(300) * STEP
    bend = amount * np.clip((t - 0.2) / 0.2, 0, 1)
    if release:
        bend *= np.clip((1.15 - t) / 0.2, 0, 1)
    anchor = NoteSpan(60, 0, 0.35, 0.9)
    fragment = NoteSpan(60 + amount, 0.4, 0.8, 0.8)
    found = events(fixture(bend), [anchor, fragment])
    assert found
    event = found[0]
    values = dict(zip(FEATURES, event.values))
    assert values["target"] == pytest.approx(amount, abs=0.05)
    assert (values["return_error"] < 0.1) == release
    merged = merge_bend([anchor, fragment], event)
    assert merged and len(merged) == 1
    assert merged[0].start == anchor.start and merged[0].pitch == anchor.pitch
    assert merged[0].end > fragment.end


@pytest.mark.parametrize("direction", [-1, 1])
def test_slide_target(direction: int) -> None:
    t = np.arange(250) * STEP
    stair = direction * np.clip(np.floor((t - 0.2) / 0.035), 0, 3)
    notes = [NoteSpan(60, 0, 0.2, 0.9), NoteSpan(60 + 3 * direction, 0.31, 1, 0.8)]
    found = events(fixture(stair), notes)
    assert found
    f = dict(zip(FEATURES, found[0].values))
    assert f["target"] == pytest.approx(3 * direction, abs=0.1)
    assert found[0].target == notes[1]


def test_vibrato_and_polyphonic_abstention() -> None:
    t = np.arange(300) * STEP
    anchor = NoteSpan(60, 0, 1.4, 0.9)
    c = fixture(0.2 * np.sin(2 * np.pi * 5 * t))
    event = events(c, [anchor])[0]
    f = dict(zip(FEATURES, event.values))
    assert f["vibrato_rate"] == pytest.approx(5, abs=0.5)
    assert f["vibrato_cycles"] >= 3
    assert not events(c, [anchor, NoteSpan(67, 0, 1.4, 0.9)])


def test_ordinary_note_has_no_target_or_cycle() -> None:
    event = events(fixture(np.zeros(200)), [NoteSpan(60, 0, 0.9, 0.9)])[0]
    f = dict(zip(FEATURES, event.values))
    assert f["target"] == f["vibrato_cycles"] == 0


def test_long_target_has_separate_continuation_guard() -> None:
    from acoustic.guitar_events import extend_sustained_bend

    t = np.arange(1800) * STEP
    c = fixture(np.clip((t - 0.2) / 0.2, 0, 1))
    notes = [NoteSpan(60, 0.0, 0.35, 0.9), NoteSpan(61, 0.4, 8.0, 0.9)]
    event = events(c, notes)[0]
    assert event.end < 3 and merge_bend(notes, event) is None
    confirmed = extend_sustained_bend(event, c, notes)
    assert confirmed.end == 8.0
    assert len(merge_bend(notes, confirmed) or []) == 1
    # A new pick at the target pitch makes the long target unsafe to merge.
    c.energy[800:820] = 0.4
    c.flux[800] = 3.0
    assert extend_sustained_bend(event, c, notes) == event
