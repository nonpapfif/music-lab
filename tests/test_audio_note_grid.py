import numpy as np

from acoustic.features import RATE, Audio
from acoustic.note_grid import NearestNoteGrid
from acoustic.note_model import NoteSpan
from acoustic.transcription import GridTranscriber


def test_nearest_onsets_short_notes_repeated_attacks_and_clipping() -> None:
    grid = NearestNoteGrid(
        [0, 0.10, 0.35, 0.60, 0.85],
        1.0,
        [
            NoteSpan(60, 0.27, 0.51, 0.8),
            NoteSpan(60, 0.58, 0.79, 0.7),
            NoteSpan(70, -0.10, 0.04, 0.8),
            NoteSpan(77, 0.945, 1.1, 0.75),
            NoteSpan(62, 0.34, 0.36, 0.88),
            NoteSpan(62, 0.36, 0.39, 0.55),
        ],
    )
    assert grid.cells[0.10].attacks == set()
    assert grid.cells[0.35].attacks == {60, 62}
    assert grid.cells[0.60].attacks == {60}
    assert grid.cells[0].attacks == {70}
    assert grid.cells[0.85].attacks == {77}
    assert grid.collisions == [{"pitch": 62, "source_start": 0.36, "grid_start": 0.35}]


def test_model_chord_and_hold_across_bar_disagreement_retained_only_as_candidate() -> None:
    class ChordModel:
        def predict(self, x: Audio) -> list[NoteSpan]:
            return [NoteSpan(n, 0.27, 0.83, 0.7) for n in (48, 52, 55, 59, 62, 65)]

    # The waveform is MIDI 81, deliberately unrelated to the model's six-note chord.
    x = 0.2 * np.sin(2 * np.pi * 880 * np.arange(RATE) / RATE)
    timeline = [
        {"bar": 1, "start": 0.0, "end": 0.5, "beats": [0.0], "cell_starts": [0.0, 0.25]},
        {"bar": 2, "start": 0.5, "end": 1.0, "beats": [0.5], "cell_starts": [0.5, 0.75]},
    ]
    r = GridTranscriber(ChordModel()).transcribe("guitar", "user_supplied", x, timeline, 1)
    assert r["phrases"][0]["cells"] == [[], [48, 52, 55, 59, 62, 65]]
    assert r["phrases"][1]["continuations"][0] == [48, 52, 55, 59, 62, 65]
    assert r["phrases"][1]["cells"][1] == []
    assert all(c["pitches"] == [81] for c in r["spectral_candidates"])
    assert len(r["spectral_candidates"]) == 4
    assert all(81 not in e["pitches"] for e in r["events"])
