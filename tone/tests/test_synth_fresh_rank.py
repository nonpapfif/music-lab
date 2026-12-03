import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from minifreak_lab._file_hash import sha
from minifreak_lab.match_render import write_raw_wav
from research.synth_fresh_rank import evaluate, load_items
from research.synth_tone_eval import performance


class FreshRankReplayTest(unittest.TestCase):
    def test_fresh_take_replay_uses_verified_artifacts_and_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            midi = root / "performance.mid"
            performance(midi)
            sources = ["source-A", "source-B"]
            (root / "dataset.json").write_text(
                json.dumps(
                    {
                        "midi_sha256": sha(midi),
                        "source_paths": sources,
                        "split": {sources[0]: "tune", sources[1]: "test"},
                    }
                )
            )
            seconds = np.arange(48000 * 3) / 48000
            for index, frequency in enumerate((300, 600)):
                directory = root / f"{index:02}"
                directory.mkdir()
                audio = np.stack((0.1 * np.sin(2 * np.pi * frequency * seconds),) * 2).astype(
                    np.float32
                )
                takes = {}
                for kind, gain in (("factory", 1.0), ("repeat", 0.8), ("single", 0.9)):
                    wav = directory / f"{kind}.wav"
                    preset = directory / f"{kind}.vstpreset"
                    write_raw_wav(wav, audio * gain, 48000)
                    preset.write_bytes(f"fixture {index} {kind}".encode())
                    takes[kind] = {
                        "wav_sha256": sha(wav),
                        "preset_sha256": sha(preset),
                        "edits": {"Vcf_Cutoff": 0.6} if kind == "single" else {},
                        "readback": {"Vcf_Cutoff": 0.6 if kind == "single" else 0.5},
                    }
                (directory / "item.json").write_text(
                    json.dumps(
                        {
                            "source": sources[index],
                            "name": sources[index],
                            "label": "lead",
                            "split": "tune" if index == 0 else "test",
                            "takes": takes,
                        }
                    )
                )
            result = evaluate(root, "test", "clean", None)
            self.assertEqual(result["candidate_count"], 2)
            for method in ("baseline", "shared"):
                self.assertEqual(result["summary"][method]["top1"], 1.0)
                self.assertEqual(result["summary"][method]["n"], 2)
                self.assertAlmostEqual(result["summary"][method]["parameter_mae"], 0.1)
            (root / "01" / "repeat.vstpreset").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Render hash changed"):
                load_items(root)


if __name__ == "__main__":
    unittest.main()
