import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from minifreak_lab.match_midi import MidiPhrase
from minifreak_lab.match_render import PatchInspection, RawParameter, RenderedPhrase, write_raw_wav
from minifreak_lab.matcher import ADAPTIVE_TRIAL_COUNT, Candidate, SearchMode, match

RATE = 48000


class AdaptiveMatcherEntryPointTest(unittest.TestCase):
    def test_opt_in_budget_and_default_dispatch_preserve_reload_gate(self) -> None:
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("minifreak_lab.matcher.MiniFreakRenderer") as renderer_type,
            patch("minifreak_lab.matcher.refine") as adaptive,
            patch("minifreak_lab.matcher._search") as legacy,
        ):
            root = Path(temporary)
            target, midi, source = (
                root / "reference.wav",
                root / "performance.mid",
                root / "factory.native",
            )
            audio = np.stack(
                [0.18 * np.sin(2 * np.pi * 440 * np.arange(RATE // 8) / RATE)] * 2
            ).astype(np.float32)
            write_raw_wav(target, audio, RATE)
            midi.write_bytes(b"test MIDI")
            source.write_bytes(b"original factory")
            renderer = renderer_type.return_value.__enter__.return_value
            renderer.plugin_identity = "MiniFreak test"
            renderer.plugin_version = "test"
            renderer.midi_info = MidiPhrase((), ((0.01, 0.06),), 0.08)
            control = RawParameter("Vcf_Cutoff", "Cutoff", 0.5)
            renderer.inspect.return_value = PatchInspection(
                "Test", {control.name: control.value}, {control.name: control}, (), ()
            )
            renderer.render_candidate.return_value = renderer.render.return_value = RenderedPhrase(
                audio, RATE, b"test preset", {control.name: control.value}, "test"
            )

            def refinement(
                baseline: Candidate, *args: Any, **kwargs: Any
            ) -> tuple[Candidate, dict[str, float], dict[str, Any]]:
                return (
                    baseline,
                    {},
                    {
                        "mode": "adaptive",
                        "max_trials": args[3],
                        "objective": kwargs["objective"],
                        "trials": [],
                        "baseline_score": 0.1,
                        "selected_edits": {},
                        "reason": "test",
                    },
                )

            def original(
                cache: object, baseline: Candidate, *args: Any
            ) -> tuple[Candidate, dict[str, float], dict[str, Any]]:
                return baseline, {}, {"mode": args[3], "max_trials": args[2], "trials": []}

            adaptive.side_effect = refinement
            legacy.side_effect = original

            cases: tuple[tuple[SearchMode, int | None, int], ...] = (
                ("adaptive", None, ADAPTIVE_TRIAL_COUNT),
                ("adaptive", 9, 9),
                ("full", None, 24),
            )
            for mode, budget, expected in cases:
                with self.subTest(mode=mode, budget=budget):
                    output = root / f"{mode}-{budget}"
                    status = match(
                        target,
                        midi,
                        output,
                        root / "cache",
                        presets=(str(source),),
                        tail_seconds=0.045,
                        search_mode=mode,
                        max_trials=budget,
                    )
                    self.assertEqual(status, "partial_shortlist")
                    report = json.loads((output / "manifest.json").read_text())
                    self.assertEqual(report["factory_ranking"]["method"], "baseline_v1")
                    self.assertEqual(report["tuning"]["mode"], mode)
                    self.assertEqual(report["tuning"]["max_trials"], expected)
                    self.assertEqual(report["timing"]["verification_render_attempts"], 18)
                    self.assertTrue(report["A"]["reload_validation_passed"])
                    self.assertTrue(report["B"]["reload_validation_passed"])
                    self.assertEqual(source.read_bytes(), b"original factory")
            self.assertEqual(adaptive.call_count, 2)
            self.assertEqual(legacy.call_count, 1)
            self.assertEqual(adaptive.call_args_list[0].kwargs["objective"], "balanced")
            self.assertEqual(adaptive.call_args_list[0].args[4], ADAPTIVE_TRIAL_COUNT)
            self.assertEqual(legacy.call_args.args[4], 24)
