from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.train_generalization import cell_counts, inventory, summarize_cases


def test_inventory_counts_file_bytes_without_following_links(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / "data").mkdir(parents=True)
    (project / "root.txt").write_bytes(b"12345")
    (project / "data" / "sample.bin").write_bytes(b"123")
    external = tmp_path / "external"
    external.mkdir()
    (external / "large.bin").write_bytes(b"x" * 100)
    (project / "linked-file").symlink_to(external / "large.bin")
    (project / "linked-directory").symlink_to(external, target_is_directory=True)
    result = inventory(project)
    assert result["regular_files"] == 2
    assert result["logical_bytes"] == 8
    assert result["symlinks_not_followed"] == 2
    assert result["categories"]["data"] == {"files": 1, "logical_bytes": 3}


def test_frame_cells_do_not_treat_soft_neighbors_as_hard_positives() -> None:
    prediction = np.asarray([0.9, 0.7, 0.1, 0.3], dtype=np.float32)
    target = np.asarray([1, 0, 1, 0.5], dtype=np.float32)
    assert cell_counts(prediction, target) == [1, 1, 1]


def test_recording_macro_and_pooled_note_metrics_stay_distinct() -> None:
    rows = []
    for tp, fp, fn in ((2, 2, 8), (1, 0, 0)):
        score = {
            "matched_notes": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "f1": 2 * tp / (2 * tp + fp + fn),
        }
        rows.append(
            {
                "mode": "clean",
                "original": {"onset": score, "onset_offset": score},
                "candidate": {"onset": score, "onset_offset": score},
                "frame_cells": [tp, fp, fn],
            }
        )
    result = summarize_cases(rows)["clean"]["original"]["onset"]
    assert result["f1"] == pytest.approx(6 / 16)
    assert result["macro_recording_f1"] == pytest.approx((4 / 14 + 1) / 2)
    assert result["tp"] == 3 and result["fp"] == 2 and result["fn"] == 8
