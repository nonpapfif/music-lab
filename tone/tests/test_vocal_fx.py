import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from mantra_presets import build_mantra
from neural_preset import Node, load
from vocal_fx import (
    EFFECTS,
    RATE,
    SCHEMA,
    analyze,
    calibrated_estimates,
    decay_features,
    direct_harmony,
    echo_features,
    features,
    harmony_evidence,
    note_value,
    pitch_features,
    preset_fields,
    tree_predict,
)


def echo() -> np.ndarray:
    rng = np.random.default_rng(43)
    x = np.zeros(4 * RATE)
    for start in (.2, .92, 1.8, 2.31):
        a = round(start * RATE)
        x[a:a + 2400] = rng.normal(size=2400) * np.hanning(2400)
    d = round(.307 * RATE)
    y = x.copy()
    y[d:] += .65 * x[:-d]
    y[2 * d:] += .28 * x[:-2 * d]
    return np.stack((y, y))


class VocalFXTests(unittest.TestCase):
    def test_coherent_echo_and_tempo_value(self) -> None:
        y = echo()
        f = echo_features(y[0], y[1])
        self.assertAlmostEqual(f["echo_ms"], 307, delta=1)
        self.assertGreater(f["echo_score"], .15)
        self.assertAlmostEqual(f["echo_whiten_ms"], 307, delta=1)
        result = note_value(375, 120)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["note"], "1/8D")
        self.assertEqual(result["relative_error"], 0)
        self.assertIsNone(note_value(375, None))
        with self.assertRaises(ValueError):
            note_value(375, 0)

    def test_decay_fit_known_exponential(self) -> None:
        rng = np.random.default_rng(12)
        n = 3 * RATE
        y = np.zeros((2, n))
        y[:, :RATE] = rng.normal(size=(2, RATE)) * .25
        duration = np.arange(2 * RATE) / RATE
        # -60 dB of amplitude in 1.2 seconds.
        y[:, RATE:] = rng.normal(size=(2, 2 * RATE)) * .18 * 10**(-3 * duration / 1.2)
        result = decay_features(y)
        self.assertAlmostEqual(result["late_23_50_rt60"], 1.2, delta=.15)
        self.assertGreater(result["late_23_50_r2"], .95)

    def test_signed_harmony_candidate(self) -> None:
        t = np.arange(3 * RATE) / RATE
        lead = np.sum([np.sin(2 * np.pi * 196 * h * t) / h
                       for h in range(1, 5)], axis=0) * .3
        hz = 196 * 2**(4 / 12)
        harmony = np.sum([np.sin(2 * np.pi * hz * h * t) / h
                          for h in range(1, 5)], axis=0) * .12
        left, right = lead + harmony, lead
        result = pitch_features((left + right) / 2, (left - right) / 2, left, right)
        self.assertEqual(result["interval_best"], 4)
        self.assertGreater(result["interval_score"], .9)

    def test_calibration_uses_only_matching_plain_json_schema(self) -> None:
        f = features(echo())
        model = {
            "schema": SCHEMA, "features": sorted(f),
            "targets": {"delay": [[[-2, 0, -1, -1, .8]]],
                        "delay_ms": [[[-2, 0, -1, -1, 300]]]},
            "thresholds": {"delay": .7},
        }
        self.assertEqual(calibrated_estimates(f, model)["delay_ms"], 300)
        result = analyze(echo(), model)
        self.assertTrue(result["presence"]["delay"])
        self.assertEqual(result["mantra_fields"]["delayTime"], "300")
        self.assertEqual(result["human_listening"], "pending")
        with self.assertRaisesRegex(ValueError, "schema"):
            calibrated_estimates(f, {**model, "schema": -1})
        with self.assertRaisesRegex(ValueError, "Invalid calibration tree"):
            tree_predict([[0, 1, 0, 0, 0]], [0])

    def test_silence_is_not_a_dry_vocal(self) -> None:
        with self.assertRaisesRegex(ValueError, "silent"):
            features(np.zeros((2, RATE)))
        with self.assertRaisesRegex(ValueError, "one second"):
            features(np.ones((2, RATE - 1)))

    def test_complete_candidate_field_roundtrip(self) -> None:
        p = {**dict.fromkeys(EFFECTS, 1.0), "harmony_scale": 1.0, "harmony_interval": -2.0}
        edits = preset_fields(p, key=1)
        self.assertEqual(edits["voicePair1.voice1Interval"], "-2")
        self.assertEqual(edits["voicePair2.voice1Active"], "false")
        self.assertEqual(edits["parameters.key"], "4")
        nodes: dict[str, Node] = {"mantra": Node("mantra", {"reverbSize": b"\x051\0"}, [])}
        for field in edits:
            tag, separator, name = field.rpartition(".")
            node = nodes.setdefault(tag if separator else "mantra", Node(tag, {}, []))
            node.attrs[name] = b"\x050\0"
        root = nodes.pop("mantra")
        root.children = list(nodes.values())
        with tempfile.TemporaryDirectory() as tmp:
            source, destination = Path(tmp) / "source.xml", Path(tmp) / "result.xml"
            original = root.encode()
            source.write_bytes(original)
            build_mantra(source, destination, edits)
            restored = load(destination, "mantra")
            for key, value in edits.items():
                self.assertEqual(restored.field(key)[1], value)
            self.assertEqual(original, source.read_bytes())
            with self.assertRaisesRegex(ValueError, "Expected one"):
                restored.field("sectionActive")

    def test_literal_dotted_preset_field_preserved(self) -> None:
        node = Node("mantra", {"eq.gain": b"\x050\0"}, [Node("eq", {"gain": b"\x051\0"}, [])])
        node.set("eq.gain", "3")
        self.assertEqual(node.field("eq.gain")[1], "3")
        self.assertEqual(node.field("gain")[1], "1")

    def test_key_wrap_for_harmony_and_tune(self) -> None:
        for root, stored in ((0, 3), (2, 5), (8, 11), (9, 0), (11, 2)):
            for effect in ("harmony", "tune"):
                edits = preset_fields({effect: 1., "harmony_scale": 1.,
                                       "harmony_interval": -2.}, key=root)
                self.assertEqual(edits["parameters.key"], str(stored))
                self.assertEqual(edits["parameters.scale"], "1")
        self.assertEqual(preset_fields({"tune": 1.})["parameters.scale"], "0")

    def test_harmony_mode_and_octave_alias(self) -> None:
        lead = np.array([60, 62, 64, 65, 67, 69, 71] * 8, dtype=float)
        major_third = np.array([4, 3, 3, 4, 4, 3, 3] * 8, dtype=float)
        for delta, expected in ((major_third, (1, 2)),
                                (np.array([7, -5] * 28, float), (0, 7))):
            f = harmony_evidence(lead, delta)
            f.update({f"interval_{n}": float(np.mean(delta == n)) for n in range(-12, 13)})
            self.assertEqual(direct_harmony(f), expected)

    def test_cli_does_not_replace_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio, result = Path(tmp) / "echo.wav", Path(tmp) / "report.json"
            y = echo()
            y = np.rint(y.T / np.max(abs(y)) * 28000).astype("<i2")
            with wave.open(str(audio), "wb") as stream:
                stream.setparams((2, 2, RATE, len(y), "NONE", "not compressed"))
                stream.writeframes(y.tobytes())
            command = [sys.executable, "-m", "vocal_fx", str(audio), str(result)]
            subprocess.run(command, capture_output=True, check=True)
            report = json.loads(result.read_text())
            self.assertEqual(report["schema"], SCHEMA)
            self.assertAlmostEqual(report["measurements"]["echo_ms"], 307, delta=1)
            original = result.read_bytes()
            retry = subprocess.run(command, capture_output=True)
            self.assertNotEqual(retry.returncode, 0)
            self.assertEqual(result.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
