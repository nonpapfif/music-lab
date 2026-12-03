import pytest

from research.score_loss_keyboard import row_spans


def test_stage_intervals_keep_ties_and_repeated_attacks() -> None:
    source = {
        "timeline": [{"bar": 1, "cell_starts": [0.0, 0.15, 0.3, 0.45], "end": 0.6}],
        "phrases": [
            {
                "bar": 1,
                "instrument": "keys",
                "cells": [[60], [60], [60], []],
                "continuations": [[], [60], [], []],
            }
        ],
    }
    notes = row_spans(source["phrases"], source)
    assert [n.pitch for n in notes] == [60, 60]
    assert [n.start for n in notes] == pytest.approx([0.0, 0.3])
    assert [n.end for n in notes] == pytest.approx([0.3, 0.45])
