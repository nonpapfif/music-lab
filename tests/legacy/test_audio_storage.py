from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf

from musiccopy.separation.audio_storage import verify_flac
from musiccopy.separation.separation_orchestrator import export_local


class AudioStorageTests(unittest.TestCase):
    def test_verified_export_removes_wav_and_preserves_audio(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            output = base / "model"
            output.mkdir()
            audio = np.linspace(-1.5, 1.5, 10000, dtype=np.float32)
            audio = np.column_stack([audio, -audio])
            raw = output / "guitar.wav"
            source = base / "input.flac"
            sf.write(raw, audio, 44100, subtype="FLOAT")
            sf.write(source, audio * 0.5, 44100, subtype="PCM_24")
            records = export_local(
                {"work_dir": str(base)},
                {"output": str(output), "input": str(source), "song": "test"},
                {"id": "test-model"},
            )
            self.assertFalse(raw.exists())
            self.assertTrue(raw.with_suffix(".flac").is_file())
            self.assertTrue(raw.with_suffix(".mp3").is_file())
            self.assertEqual(records[0]["flac_validation"]["status"], "passed")
            self.assertFalse(records[0]["raw_retained"])
            self.assertAlmostEqual(records[0]["listening_gain"], 0.98 / 1.5)
            self.assertTrue((output / "flac-validation.json").is_file())

    def test_late_sample_corruption_retains_wav(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "audio.wav"
            flac = raw.with_suffix(".flac")
            audio = np.full((441010, 2), 0.25, dtype=np.float32)
            sf.write(raw, audio, 44100, subtype="FLOAT")
            audio[-1, 1] += 0.01
            sf.write(flac, audio, 44100, subtype="PCM_24")
            with self.assertRaisesRegex(ValueError, "samples differ"):
                verify_flac(raw, flac)
            self.assertTrue(raw.is_file())

    def test_wrong_duration_retains_wav(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "audio.wav"
            flac = raw.with_suffix(".flac")
            sf.write(raw, np.ones((1000, 2)) * 0.25, 44100, subtype="FLOAT")
            sf.write(flac, np.ones((999, 2)) * 0.25, 44100, subtype="PCM_24")
            with self.assertRaisesRegex(ValueError, "dimensions differ"):
                verify_flac(raw, flac)
            self.assertTrue(raw.is_file())

    def test_wrong_channel_count_retains_wav(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "audio.wav"
            flac = raw.with_suffix(".flac")
            sf.write(raw, np.zeros((1000, 2)), 44100, subtype="FLOAT")
            sf.write(flac, np.zeros(1000), 44100, subtype="PCM_24")
            with self.assertRaisesRegex(ValueError, "dimensions differ"):
                verify_flac(raw, flac)
            self.assertTrue(raw.is_file())

    def test_replaced_with_silence_retains_wav(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "audio.wav"
            flac = raw.with_suffix(".flac")
            sf.write(raw, np.ones((1000, 2)) * 0.25, 44100, subtype="FLOAT")
            sf.write(flac, np.zeros((1000, 2)), 44100, subtype="PCM_24")
            with self.assertRaisesRegex(ValueError, "samples differ"):
                verify_flac(raw, flac)
            self.assertTrue(raw.is_file())

    def test_pcm16_conversion_respects_quantization(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "audio.wav"
            flac = raw.with_suffix(".flac")
            audio = np.random.default_rng(0).uniform(-0.8, 0.8, (1000, 2))
            sf.write(raw, audio, 44100, subtype="FLOAT")
            sf.write(flac, audio, 44100, subtype="PCM_16")
            self.assertEqual(verify_flac(raw, flac)["status"], "passed")

    def test_recorded_gain_is_required_for_scaled_audio(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "audio.wav"
            flac = raw.with_suffix(".flac")
            sf.write(raw, np.ones((1000, 2)) * 1.5, 44100, subtype="FLOAT")
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-v",
                    "error",
                    "-i",
                    str(raw),
                    "-af",
                    "volume=0.5",
                    "-c:a",
                    "flac",
                    "-sample_fmt",
                    "s32",
                    str(flac),
                ],
                check=True,
            )
            with self.assertRaisesRegex(ValueError, "samples differ"):
                verify_flac(raw, flac)
            self.assertEqual(verify_flac(raw, flac, 0.5)["status"], "passed")


if __name__ == "__main__":
    unittest.main()
