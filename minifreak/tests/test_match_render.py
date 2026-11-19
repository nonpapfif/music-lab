import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pedalboard.io import AudioFile

from minifreak_lab.match_midi import MidiPhrase, read_midi
from minifreak_lab.match_render import MiniFreakRenderer, RenderConfig, write_raw_wav
from minifreak_lab.presets import LIBRARY, PLUGIN, resolve_preset


def _midi(*tracks: bytes, division: int = 480) -> bytes:
    header = b"MThd" + struct.pack(">IHHH", 6, int(len(tracks) > 1), len(tracks), division)
    return header + b"".join(b"MTrk" + struct.pack(">I", len(track)) + track for track in tracks)


class MidiAndAudioTests(unittest.TestCase):
    def test_tracks_tempo_running_status_and_sustain(self) -> None:
        conductor = bytes.fromhex("00 ff 51 03 07 a1 20 83 60 ff 51 03 0f 42 40 00 ff 2f 00")
        performance = bytes.fromhex(
            "00 c2 04 60 92 3c 74 00 40 6a 00 40 00 81 10 e2 00 60"
            "81 70 b2 40 7f 78 82 3c 31 78 b2 40 00 81 70 ff 2f 00"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "performance.mid"
            path.write_bytes(_midi(conductor, performance))
            midi = read_midi(path)
        self.assertEqual(midi.ignored_initial_program_changes, 1)
        self.assertEqual(
            midi.events[:3], ((b"\x92\x3ct", 0.1), (b"\x92@j", 0.1), (b"\x92@\x00", 0.1))
        )
        self.assertEqual(midi.events[3], (b"\xe2\x00`", 0.25))
        self.assertEqual(midi.events[5], (b"\x82\x3c1", 0.75))
        self.assertEqual(midi.note_spans, ((0.1, 1.0),))
        self.assertEqual(midi.duration_seconds, 1.5)

    def test_smpte_frames_and_program_change_diagnostic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "video.mid"
            path.write_bytes(
                _midi(bytes.fromhex("18 90 3c 64 30 80 3c 00 00 ff 2f 00"), division=0xE818)
            )
            midi = read_midi(path)
            self.assertAlmostEqual(midi.note_spans[0][0], 1 / 24)
            self.assertAlmostEqual(midi.note_spans[0][1], 1 / 8)
            path.write_bytes(_midi(bytes.fromhex("00 90 3c 64 10 c0 05 10 80 3c 00 00 ff 2f 00")))
            with self.assertRaisesRegex(ValueError, "changes programs"):
                read_midi(path)

    def test_write_raw_float_wav_preserves_amplitude_and_stereo(self) -> None:
        audio = np.array([[1.25, -0.75, 0.3528412], [-1.75, 0.5, -0.9823728]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.wav"
            write_raw_wav(path, audio, 48000)
            with AudioFile(str(path)) as wav:
                self.assertEqual(wav.samplerate, 48000)
                np.testing.assert_array_equal(wav.read(wav.frames), audio)


@unittest.skipUnless(PLUGIN.exists() and LIBRARY.is_dir(), "Requires the local MiniFreak V")
class MiniFreakPhraseIntegrationTests(unittest.TestCase):
    def test_controller_fx_inspection_and_both_editable_exports(self) -> None:
        source = resolve_preset("Default")
        original = source.read_bytes()
        renderer = MiniFreakRenderer(config=RenderConfig(tail_seconds=0.4))
        phrase = MidiPhrase(((b"\x93\x3cp", 0.1), (b"\x83\x3c7", 0.4)), ((0.1, 0.4),), 0.5)
        changes = {"Vcf_Cutoff": 0.32, "FX3_Enable": 1.0, "FX3_Param1": 0.64, "FX3_Param3": 0.52}
        baseline = renderer.render(source, phrase)
        initial = renderer.render(source, phrase, edits=changes)
        repeat = renderer.render(source, phrase, edits=changes)
        self.assertEqual(initial.audio.shape, (2, 43200))
        self.assertEqual(len(initial.plugin_version.split(".")), 4)

        def distance(left: np.ndarray, right: np.ndarray) -> float:
            return float(np.sqrt(np.mean((left - right) ** 2)))

        repeat_variation = distance(initial.audio, repeat.audio)
        change_distance = distance(initial.audio, baseline.audio)
        self.assertGreater(change_distance, max(1e-3, repeat_variation) * 5)
        with tempfile.TemporaryDirectory() as directory:
            for suffix in (".vstpreset", ".mnfx"):
                output = Path(directory) / f"draft{suffix}"
                renderer.export_preset(source, changes, output)
                restored = renderer.render(output, phrase)
                for parameter, expected in changes.items():
                    self.assertAlmostEqual(restored.raw_readback[parameter], expected, places=5)
                self.assertLess(
                    distance(initial.audio, restored.audio), max(1e-3, 3 * repeat_variation)
                )
                inspected = renderer.inspect(output)
                cutoff = inspected.parameters["Vcf_EnvAmount"]
                self.assertEqual((cutoff.minimum, cutoff.maximum), (0, 1))
                self.assertEqual((cutoff.mapped_minimum, cutoff.mapped_maximum), (-1, 1))
                slot = inspected.fx_slots[2]
                self.assertEqual(
                    (slot.algorithm, slot.mode, slot.routing), ("Reverb", "Default", "Send")
                )
                self.assertEqual(slot.wet and slot.wet.label, "Level")
                self.assertEqual(slot.time and slot.time.label, "Decay")
        self.assertEqual(source.read_bytes(), original)

    def test_macro_assigned_cutoff_survives_controller_sync(self) -> None:
        source = resolve_preset("Suraci Cloud")
        renderer = MiniFreakRenderer()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "draft.vstpreset"
            renderer.export_preset(source, {"Vcf_Cutoff": 0.618729}, output)
            loaded = renderer.inspect(output)
        self.assertAlmostEqual(loaded.raw_values["Vcf_Cutoff"], 0.618729, places=5)
        baseline = renderer.inspect(source).raw_values
        for key in ("Macro1_Dest_0", "Macro1_Amount_0", "FX3_Type", "FX3_Enable"):
            self.assertEqual(loaded.raw_values[key], baseline[key])


if __name__ == "__main__":
    unittest.main()
