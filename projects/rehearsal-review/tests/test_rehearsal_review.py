import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import soundfile as sf

from rehearsal_review import Audio, Json, timing


class ReviewTest(TestCase):
    rate = 8000

    def pulse_train(self) -> Audio:
        audio = np.zeros((5 * self.rate, 1))
        for i, time in enumerate((0.36, 0.78, 1.09, 1.77, 2.12, 2.77, 3.6, 3.89, 4.3, 4.67)):
            start = round(time * self.rate)
            audio[start : start + 161, 0] = np.hanning(161) * (0.35 + i / 20)
        return audio

    def test_automatic_for_known_lag(self) -> None:
        reference = self.pulse_train()
        take = np.pad(reference * 0.6, ((640, 0), (0, 0)))
        aligned, report = timing(reference, take, self.rate, 0, None)
        self.assertEqual(aligned, 640)
        self.assertEqual(report["supported_windows"], 1)
        self.assertEqual(report["median_absolute_residual_ms"], 0)

    def test_silence_needs_manual_alignment(self) -> None:
        reference = np.zeros((4 * self.rate, 1))
        with self.assertRaisesRegex(ValueError, "inconclusive"):
            timing(reference, reference, self.rate, 0, None)
        _, report = timing(reference, reference, self.rate, 0, 0.0)
        self.assertEqual(report["supported_windows"], 0)
        self.assertIsNone(report["p90_absolute_residual_ms"])

    def test_cli_bundle_previous_review_and_output_protection(self) -> None:
        with TemporaryDirectory() as temp:
            root = Path(temp)
            reference = root / "audio.flac"
            take = root / "input.wav"
            samples = self.pulse_train()
            sf.write(reference, samples, self.rate)
            sf.write(take, samples[400:], self.rate, subtype="FLOAT")
            digest = hashlib.sha256(reference.read_bytes()).hexdigest()
            timeline = {"coordinate_system": "prepared-audio-seconds"}
            revision = hashlib.sha256(
                json.dumps(timeline, separators=(",", ":")).encode()
            ).hexdigest()
            manifest: Json = {
                "schema_version": 1,
                "recording_id": "test",
                "timeline": timeline,
                "timeline_revision": revision,
                "source": {"trim_offset_seconds": 6.0},
                "audio": {
                    "path": reference.name,
                    "sha256": digest,
                    "frames": len(samples),
                    "sample_rate": self.rate,
                    "channels": 1,
                },
            }
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            command = [
                sys.executable,
                "-m",
                "rehearsal_review",
                str(path),
                "--reference-start-sample",
                "80",
                "--reference-end-sample",
                "40000",
                "--take",
                str(take),
                "--delay-ms",
                "-40",
                "--arrangement",
                "rev-a",
                "--preset",
                "patch-a",
                "--next-change",
                "Check the pickup note.",
            ]
            first = root / "first"
            first_command = [*command, "--output", str(first)]
            subprocess.run(first_command, check=True, capture_output=True)
            first_review = first / "review.json"
            report = json.loads(first_review.read_text())
            self.assertEqual(report["take"]["leading_padding_frames"], 320)
            self.assertEqual(report["reference"]["original_start_seconds"], 6.01)
            ref, ref_rate = sf.read(first / "reference.wav")
            aligned, take_rate = sf.read(first / "aligned-take.wav")
            self.assertEqual((ref_rate, take_rate), (self.rate, self.rate))
            self.assertEqual(len(ref), 39920)
            np.testing.assert_allclose(aligned[320:], ref[320:], atol=4e-5)

            second = root / "second"
            subprocess.run(
                [*command, "--output", str(second), "--previous", str(first_review)],
                check=True,
                capture_output=True,
            )
            previous = json.loads((second / "review.json").read_text())["previous"]
            self.assertEqual(previous["next_change"], "Check the pickup note.")
            self.assertEqual(previous["current_minus_previous"]["median_absolute_residual_ms"], 0)
            before = first_review.read_bytes()
            duplicate = subprocess.run(first_command, check=False, capture_output=True)
            self.assertEqual(duplicate.returncode, 1)
            self.assertEqual(first_review.read_bytes(), before)

            manifest["audio"]["sha256"] = "0" * 64
            path.write_text(json.dumps(manifest))
            invalid = root / "invalid"
            corrupt = subprocess.run(
                [*command, "--output", str(invalid)], check=False, capture_output=True
            )
            self.assertEqual(corrupt.returncode, 1)
            self.assertIn(b"SHA-256 does not match", corrupt.stderr)
            self.assertFalse(invalid.exists())
