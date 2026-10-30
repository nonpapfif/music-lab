from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "scripts"))
from transcribe_tabcnn import (
    HOP,
    SAMPLE_RATE,
    context_windows,
    decode_notes,
    decode_states,
)


class TabCnnTranscriptionTests(unittest.TestCase):
    def test_weak_single_frame_switch_is_removed_but_sustained_change_remains(
        self,
    ) -> None:
        probabilities = np.full((12, 6, 21), 1e-20, dtype=np.float32)
        probabilities[:, :, 0] = 1.0
        probabilities[:, 0, 0] = 1e-20
        probabilities[:, 0, 2] = 0.8
        probabilities[:, 0, 3] = 0.2
        probabilities[3, 0, 2:4] = [0.2, 0.8]
        probabilities[7:10, 0, 2:4] = [0.2, 0.8]
        classes = decode_states(np.log(probabilities))
        self.assertEqual(classes[3, 0], 2)
        np.testing.assert_array_equal(classes[7:10, 0], [3, 3, 3])
        np.testing.assert_array_equal(classes[:, 1:], 0)

    def test_context_center_and_frequency_order(self) -> None:
        features = np.arange(3 * 192, dtype=np.float32).reshape(3, 192)
        windows = context_windows(features)
        self.assertEqual(windows.shape, (3, 192, 9, 1))
        np.testing.assert_array_equal(windows[1, :, 4, 0], features[1])
        np.testing.assert_array_equal(windows[1, :, 3, 0], features[0])
        np.testing.assert_array_equal(windows[1, :, 5, 0], features[2])
        np.testing.assert_array_equal(windows[0, :, :4, 0], 0)

    def test_silence_open_string_and_highest_fret(self) -> None:
        probabilities = np.full((6, 6, 21), -100.0, dtype=np.float32)
        probabilities[:, :, 0] = 0.0
        probabilities[1:4, 0, 0] = -100.0
        probabilities[1:4, 0, 1] = 0.0
        probabilities[2:5, 5, 0] = -100.0
        probabilities[2:5, 5, 20] = 0.0
        notes = decode_notes(probabilities, 1.0, 32.0, np.array([], dtype=np.float64))
        self.assertEqual(
            [(n["string"], n["fret"], n["pitch"]) for n in notes],
            [(6, 0, 40), (1, 19, 83)],
        )
        self.assertAlmostEqual(notes[0]["start_seconds"], 32 + HOP / SAMPLE_RATE)
        self.assertAlmostEqual(notes[0]["end_seconds"], 32 + 4 * HOP / SAMPLE_RATE)

    def test_repeated_attack_preserves_pitch_and_total_duration(self) -> None:
        probabilities = np.full((8, 6, 21), -100.0, dtype=np.float32)
        probabilities[:, :, 0] = 0.0
        probabilities[:, 1, 0] = -100.0
        probabilities[:, 1, 4] = 0.0
        notes = decode_notes(
            probabilities, 1.0, 0.0, np.array([4 * HOP / SAMPLE_RATE], dtype=np.float64)
        )
        self.assertEqual(len(notes), 2)
        self.assertEqual([n["pitch"] for n in notes], [48, 48])
        self.assertEqual(
            [n["attack_basis"] for n in notes],
            ["string_state_change", "spectral_onset"],
        )
        self.assertEqual(notes[0]["end_seconds"], notes[1]["start_seconds"])


if __name__ == "__main__":
    unittest.main()
