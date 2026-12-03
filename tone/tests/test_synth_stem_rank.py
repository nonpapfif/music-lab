import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from minifreak_lab._file_hash import sha
from minifreak_lab.match_features import Audio
from minifreak_lab.match_render import write_raw_wav
from research.synth_stem_benchmark import TARGETS
from research.synth_stem_rank import build_matrix, load_matrix, paired_evidence, select
from research.synth_tone_eval import performance


class StemRankPipelineTest(unittest.TestCase):
    def test_pipeline_freezes_source_disjoint_calibration_from_verified_batches(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            dataset.mkdir()
            midi = dataset / "performance.mid"
            performance(midi)
            source_paths = ["fixture-a", "fixture-b", "fixture-c"]
            (dataset / "dataset.json").write_text(
                json.dumps(
                    {
                        "source_paths": source_paths,
                        "split": dict.fromkeys(source_paths, "tune"),
                        "midi_sha256": sha(midi),
                    }
                )
            )
            seconds = np.arange(146400) / 48000
            gate = ((seconds >= 0.05) & (seconds < 2.2)).astype(float)
            tune = root / "tune"
            tune.mkdir()
            batch = tune / "batch-00"
            batch.mkdir()
            output = batch / "separated"
            output.mkdir()
            segments = []
            clips: dict[str, list[Audio]] = {name: [] for name in TARGETS}
            # The route-specific output carries the organ while the common synth output
            # contains unrelated bleed. This is only a synthetic pipeline fixture.
            for index, (frequency, label) in enumerate(
                ((220, "bass"), (440, "organ"), (880, "lead"))
            ):
                directory = dataset / f"{index:02}"
                directory.mkdir()
                signal = np.stack(
                    (0.1 * gate * np.sin(2 * np.pi * frequency * seconds),) * 2
                ).astype(np.float32)
                takes = {}
                for kind in ("factory", "single", "complex"):
                    wav = directory / f"{kind}.wav"
                    preset = directory / f"{kind}.vstpreset"
                    value = 0.5 if kind == "factory" else (0.6 if kind == "single" else 0.7)
                    write_raw_wav(wav, signal, 48000)
                    preset.write_bytes(f"{index} {kind}".encode())
                    takes[kind] = {
                        "wav_sha256": sha(wav),
                        "preset_sha256": sha(preset),
                        "edits": {} if kind == "factory" else {"Vcf_Cutoff": value},
                        "readback": {"Vcf_Cutoff": value},
                    }
                (directory / "item.json").write_text(
                    json.dumps(
                        {
                            "source": source_paths[index],
                            "source_sha256": f"fixture-{index}",
                            "split": "tune",
                            "label": label,
                            "category": label,
                            "name": label,
                            "takes": takes,
                        }
                    )
                )
                for name in TARGETS:
                    active = "synth" if label == "lead" else label
                    clips[name].append(signal if name == active else np.zeros_like(signal))
                segments.append(
                    {
                        "id": f"{index:02}",
                        "kind": "single",
                        "count": signal.shape[1],
                        "offset": index * signal.shape[1],
                        "batch": str(batch),
                        "label": label,
                    }
                )
            for name, chunks in clips.items():
                write_raw_wav(output / f"{name}.wav", np.concatenate(chunks, axis=1), 48000)
            job = batch / "job.json"
            job.write_text(
                json.dumps(
                    {
                        "output": str(output),
                        "model_sha256": "fixture-model",
                        "input_sha256": "fixture",
                    }
                )
            )
            (output / "raw-manifest.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "model_sha256": "fixture-model",
                        "input_sha256": "fixture",
                    }
                )
            )
            (tune / "manifest.json").write_text(
                json.dumps(
                    {
                        "dataset": str(dataset),
                        "split": "tune",
                        "midi_sha256": sha(midi),
                        "jobs": [str(job)],
                        "targets": TARGETS,
                        "segments": segments,
                    }
                )
            )
            build_matrix(tune)
            receipt, matrix = load_matrix(tune)
            self.assertEqual(matrix["pair"].shape[:2], (3, 3))
            self.assertEqual(len(receipt["stem_hashes"]), len(TARGETS))
            select(tune)
            frozen = json.loads((root / "frozen-ranking.json").read_text())
            self.assertEqual(frozen["tune_sources"], source_paths)
            self.assertEqual(len(frozen["folds"]), 3)
            with self.assertRaises(FileExistsError):
                select(tune)

    def test_paired_counts_are_directional(self) -> None:
        base = {"ranks": [1, 3, 9], "mae_per_query": [None, 0.3, 0.2]}
        changed = {"ranks": [2, 1, 5], "mae_per_query": [None, 0.2, 0.1]}
        result = paired_evidence(base, changed, [0, 1, 2])
        self.assertEqual(result["top1"]["positive_count"], 1)
        self.assertEqual(result["top1"]["negative_count"], 1)
        self.assertEqual(result["top5"]["positive_count"], 1)
        self.assertLess(result["mae"]["delta"], 0)


if __name__ == "__main__":
    unittest.main()
