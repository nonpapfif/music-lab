import json
from pathlib import Path

import pytest

from acoustic.analyzer import AudioAnalyzer
from acoustic.difficulty import assess_difficulty
from acoustic.features import Audio
from acoustic.note_model import NoteSpan
from acoustic.quality_fixture import Attack, note_metrics
from acoustic.transcription import GridTranscriber
from arrangement.allocation import arrange
from arrangement.domain import Record
from arrangement.engine import render_arrangement
from research.score_loss import midi_attacks, row_attacks, xml_attack_counts
from research.score_loss_fixture import create_fixture
from studio import main


def guitar_profile(level: int = 3) -> Record:
    root = Path(__file__).resolve().parents[1]
    profile = json.loads((root / "profiles/band-live.json").read_text())
    guitar = profile["players"][1]
    guitar.update(level=level, alternates=[])
    return {"name": "One guitarist", "players": [guitar]}


@pytest.mark.parametrize("steps,expected_line", [(2, 8), (4, 16)])
def test_playable_guitar_chords_keep_written_strum_attacks(
    tmp_path: Path, steps: int, expected_line: int
) -> None:
    midi, audio, spans = create_fixture(tmp_path / "fixture")

    class WrittenModel:
        def predict(self, x: Audio) -> list[NoteSpan]:
            return spans

    source = AudioAnalyzer(transcriber=GridTranscriber(WrittenModel())).analyze(
        audio,
        tmp_path / "analysis",
        stems={"guitar": audio},
        bpm=100,
        first_downbeat=0,
        steps_per_beat=steps,
    )
    assert source["phrases"][0]["level"] > 3  # Five pitches, not a fast strum.
    output = tmp_path / "rendered"
    report = render_arrangement(source, guitar_profile(), output)
    actual = midi_attacks(output / "guide.mid")["Guitar / Keys"]
    truth = next(iter(midi_attacks(midi).values()))
    chord_attacks = {round(n.start, 3) for n in actual if n.start < 2.39}
    line_attacks = {round(n.start, 3) for n in actual if n.start >= 2.39}
    assert len(chord_attacks) == 8
    assert len(line_attacks) == expected_line
    assert len(actual) == 40 + expected_line
    assert xml_attack_counts(output / "score.musicxml")["Guitar / Keys"] == len(actual)
    assert note_metrics(truth, actual, 0.05)["matches"] == len(actual)
    assert all(row["status"] == "assigned" for row in report["decisions"])


def test_fast_pulse_and_beginner_still_simplify() -> None:
    cells = [[57]] * 16
    holds: list[list[int]] = [[] for _ in cells]
    times = [i * 0.125 for i in range(16)]
    level, evidence = assess_difficulty(cells, holds, times, 2, times[::4], "pulse")
    phrase = {
        "id": "fast",
        "bar": 1,
        "instrument": "guitar",
        "role": "pulse",
        "level": level,
        "required": True,
        "cells": cells,
        "continuations": holds,
        "difficulty_evidence": evidence,
    }
    source = {
        "title": "Fast pulse",
        "tempo": 120,
        "steps_per_beat": 4,
        "phrases": [phrase],
        "timeline": [{"bar": 1, "start": 0.0, "end": 2.0, "cell_starts": times}],
    }
    for player_level in (1, 3):
        rows = arrange(source, guitar_profile(player_level))
        assert row_attacks(rows, source) == [Attack(57, time) for time in times[::4]]
        assert "secondary attacks removed" in rows[0]["changes"]


def test_guitar_rhythm_protection_keeps_physical_and_review_constraints() -> None:
    times = [i * 0.3 for i in range(8)]
    cells = [[45, 52, 57, 60, 64] for _ in times]
    holds: list[list[int]] = [[] for _ in times]
    level, evidence = assess_difficulty(cells, holds, times, 2.4, times[::2], "pulse")
    phrase = {
        "id": "strums",
        "bar": 1,
        "instrument": "guitar",
        "role": "pulse",
        "level": level,
        "required": True,
        "cells": cells,
        "continuations": holds,
        "difficulty_evidence": evidence,
    }
    source = {
        "title": "Reduced chord",
        "tempo": 100,
        "steps_per_beat": 2,
        "phrases": [phrase],
        "timeline": [{"bar": 1, "start": 0.0, "end": 2.4, "cell_starts": times}],
    }
    profile = guitar_profile()
    profile["players"][0]["polyphony"] = 2
    row = arrange(source, profile)[0]
    assert len({a.start for a in row_attacks([row], source)}) == 8
    assert all(len(c) == 2 for c in row["cells"])
    assert "chord reduced" in row["changes"]
    assert "source rhythm retained above player level" in row["changes"]
    # User-edited cells can invalidate the original measured attack density.
    phrase["musician_edited_steps"] = [1]
    edited = arrange(source, profile)[0]
    assert "secondary attacks removed" in edited["changes"]
    # Beginners still receive the original rhythmic simplification.
    del phrase["musician_edited_steps"]
    assert "secondary attacks removed" in arrange(source, guitar_profile(1))[0]["changes"]


@pytest.mark.parametrize("steps,expected", [([], 4), (["--steps-per-beat", "2"], 2)])
def test_cli_new_recording_grid_default_and_explicit_override(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], steps: list[str], expected: int
) -> None:
    _, audio, _ = create_fixture(tmp_path / "fixture")
    profile = tmp_path / "guitar-profile.json"
    profile.write_text(json.dumps(guitar_profile()))
    assert (
        main(
            [
                "run",
                str(audio),
                str(tmp_path / "runs"),
                "--backend",
                "dsp",
                "--profile",
                str(profile),
                "--stem",
                f"guitar={audio}",
                "--bpm",
                "100",
                "--first-downbeat",
                "0",
                *steps,
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    source = json.loads(Path(result["source"]).read_text())
    assert source["steps_per_beat"] == expected
