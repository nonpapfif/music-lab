import unittest

from minifreak_lab.live_midi import control_change, note_off, note_on, program_change


class LiveMidiTests(unittest.TestCase):
    def test_messages_encode_channel_and_data(self) -> None:
        self.assertEqual(control_change(1, 74, 100), bytes([0xB0, 74, 100]))
        self.assertEqual(program_change(16, 5), bytes([0xCF, 5]))
        self.assertEqual(note_on(3, 60, 90), bytes([0x92, 60, 90]))
        self.assertEqual(note_off(3, 60), bytes([0x82, 60, 0]))

    def test_out_of_range_values_are_rejected(self) -> None:
        for call in (
            lambda: control_change(0, 1, 1),
            lambda: control_change(17, 1, 1),
            lambda: control_change(1, 128, 1),
            lambda: control_change(1, 1, 128),
            lambda: program_change(1, 128),
            lambda: note_on(1, 60, 0),
        ):
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
