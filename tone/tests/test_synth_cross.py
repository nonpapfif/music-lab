import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from minifreak_lab._file_hash import sha
from minifreak_lab.match_midi import read_midi
from minifreak_lab.match_render import EffectSlot, PatchInspection, RawParameter, RenderedPhrase
from minifreak_lab.matcher import CachedRender, RenderCache
from research.synth_cross_data import choose_excerpt, midi_notes, write_notes
from research.synth_cross_eval import (
    cluster_paired,
    decode_inspection,
    saved_factory_render,
    summarize,
)
from research.synth_search_data import RATE


class CrossSynthDataTest(unittest.TestCase):
    def test_midi_roundtrip_preserves_known_velocity_and_complete_gates(self) -> None:
        notes = [
            {"start": 0.1, "end": 0.3, "pitch": 60, "velocity": 71},
            {"start": 0.3, "end": 0.52, "pitch": 60, "velocity": 99},
            {"start": 0.35, "end": 0.62, "pitch": 64, "velocity": 82},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "known.mid"
            write_notes(path, notes)
            actual = midi_notes(path)
            self.assertEqual([n["velocity"] for n in actual], [71, 99, 82])
            self.assertEqual([n["pitch"] for n in actual], [60, 60, 64])
            for observed, expected in zip(actual, notes, strict=True):
                self.assertAlmostEqual(observed["start"], expected["start"], places=6)
                self.assertAlmostEqual(observed["end"], expected["end"], places=6)
            self.assertAlmostEqual(read_midi(path).duration_seconds, 0.62)
            with self.assertRaises(FileExistsError):
                write_notes(path, notes)

    def test_slakh_excerpt_uses_complete_gates_and_original_velocities(self) -> None:
        selected = [
            {"start": 1.0, "end": 2.4, "pitch": 60, "velocity": 70},
            {"start": 2.4, "end": 4.4, "pitch": 64, "velocity": 95},
            {"start": 6.0, "end": 12.0, "pitch": 67, "velocity": 85},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio = root / "source.flac"
            audio.write_bytes(b"verified identity")
            midi = root / "source.mid"
            offset = 4.0
            write_notes(
                midi,
                [{**n, "start": n["start"] + offset, "end": n["end"] + offset} for n in selected],
            )
            row = {
                "source": str(audio),
                "source_sha256": sha(audio),
                "label": str(midi),
                "label_sha256": sha(midi),
                "offset": offset,
                "reference": [{k: n[k] for k in ("start", "end", "pitch")} for n in selected],
            }
            notes, frames = choose_excerpt(row)
            self.assertEqual(notes, selected[:2])
            self.assertAlmostEqual(frames / RATE, 5.25)

    def test_factory_inspection_receipt_roundtrip(self) -> None:
        parameter = RawParameter("Vcf_Cutoff", "Cutoff", 0.3)
        original = PatchInspection(
            "Example",
            {"Vcf_Cutoff": 0.3},
            {"Vcf_Cutoff": parameter},
            (EffectSlot(1, True, "Reverb", None, None, parameter, None),),
            (),
        )
        observed = decode_inspection(json.loads(json.dumps(asdict(original))))
        self.assertEqual(observed, original)

    def test_verified_serialized_factory_reopen_reuses_only_exact_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "factory.native"
            preset = root / "factory.vstpreset"
            source.write_bytes(b"native")
            preset.write_bytes(b"saved")
            state = {"Vcf_Cutoff": 0.4}
            prior = CachedRender("prior", root / "prior.wav", preset, state, True, 0.0)
            cache = Mock(spec=RenderCache)
            cache.root = root / "cache"
            cache.inputs = {"midi_sha256": "test"}
            cache.renderer = Mock()
            audio = np.ones((2, 2400), dtype=np.float32) * 0.1
            cache.renderer.render.return_value = RenderedPhrase(
                audio, RATE, b"saved", state, "test"
            )
            actual, method = saved_factory_render(root / "bank", cache, source, prior)
            self.assertEqual(method, "saved_state_fresh_reopen")
            self.assertEqual(actual.preset, preset)
            self.assertEqual(actual.settings, state)
            self.assertTrue(actual.wav.is_file())
            again, method = saved_factory_render(root / "bank", cache, source, prior)
            self.assertEqual(method, "saved_state_cached")
            self.assertEqual(again.wav, actual.wav)
            cache.renderer.render.assert_called_once_with(preset)
            cache.render.assert_not_called()

            cache.renderer.render.return_value = RenderedPhrase(
                audio, RATE, b"wrong", {"Vcf_Cutoff": 0.6}, "test"
            )
            cache.render.return_value = prior
            actual, method = saved_factory_render(root / "new-bank", cache, source, prior)
            self.assertEqual(method, "native_reload_after_saved_state_mismatch")
            self.assertEqual(actual, prior)
            cache.render.assert_called_once_with(source, {})


class CrossSynthMetricsTest(unittest.TestCase):
    def test_cluster_bootstrap_preserves_repeated_patch_cluster(self) -> None:
        result = cluster_paired([1, 1, 1], [0, 0, 2], ["P1", "P1", "P2"])
        self.assertEqual(result["cluster_count"], 2)
        self.assertEqual(result["bootstrap_unit"], "source_patch")
        self.assertAlmostEqual(result["delta"], -1 / 3)
        self.assertEqual(result["ci95"], [-1.0, 1.0])

    def test_reports_refinement_against_retrieved_and_oracle_factory(self) -> None:
        def metrics(value: float) -> dict[str, float]:
            return dict.fromkeys(
                ("clean_balanced", "clean_baseline", "separated_balanced", "separated_baseline"),
                value,
            )

        result = summarize(
            [
                {
                    "id": "case",
                    "kind": "slakh",
                    "cluster": "patch",
                    "a": metrics(0.5),
                    "b": metrics(0.3),
                    "f": metrics(0.25),
                    "edits": {"Vcf_Cutoff": 0.7},
                    "b_error": None,
                },
                {"id": "missing", "kind": "surge", "error": "No estimated MIDI"},
            ]
        )
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["usable"], 1)
        self.assertAlmostEqual(result["retrieval"]["blind_proxy_ratio"]["b_mean"], 0.6)
        self.assertAlmostEqual(result["best_factory"]["blind_proxy_ratio"]["b_mean"], 1.2)
