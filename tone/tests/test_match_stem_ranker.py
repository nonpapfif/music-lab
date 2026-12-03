import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from minifreak_lab._file_hash import sha
from minifreak_lab.match_features import read_wav
from minifreak_lab.match_midi import MidiPhrase
from minifreak_lab.match_render import PatchInspection, RenderedPhrase, write_raw_wav
from minifreak_lab.match_stem_features import PAIR_COLUMNS
from minifreak_lab.match_stem_ranker import (
    CONFIG_SHA,
    STEM_NAMES,
    candidate_label,
    rank_scores,
    stem_paths,
)
from minifreak_lab.matcher import FactoryRanking, match
from research.synth_stem_benchmark import TARGETS, category
from research.synth_stem_holdout import (
    MODEL_SHA,
    accept_ranker,
    evaluate,
    select_paths,
    validate_rendered,
    verify_frozen,
)
from research.synth_stem_rank import _normalize
from research.synth_tone_eval import labeled_category


class FrozenStemRankerTest(unittest.TestCase):
    def test_runtime_matches_frozen_matrix_formula(self) -> None:
        config = verify_frozen()
        rng = np.random.default_rng(15)
        pairs = rng.uniform(0, 2, (7, 23, len(PAIR_COLUMNS)))
        pairs[:, :, 3] = 0.2
        expected = _normalize(pairs) @ np.asarray(config["rank_weights"])
        observed = np.stack([rank_scores(rows) for rows in pairs])
        np.testing.assert_allclose(observed, expected, rtol=1e-14, atol=1e-14)
        self.assertTrue(np.array_equal(np.argsort(observed), np.argsort(expected)))
        with self.assertRaises(ValueError):
            rank_scores(np.ones((2, len(PAIR_COLUMNS) + 1)))
        with self.assertRaises(ValueError):
            rank_scores(np.full((2, len(PAIR_COLUMNS)), np.nan))

    def test_runtime_routes_match_benchmark_factory_metadata(self) -> None:
        for cat, subtype, comment in (
            ("Bass", "", ""),
            ("Brass & Winds", "", ""),
            ("Keys", "", ""),
            ("Keys", "Plucked Keys", ""),
            ("Keys", "Plucked Keys", "Electric piano"),
            ("Electric Piano", "", ""),
            ("Organ", "", ""),
            ("Strings", "", ""),
            ("Pad", "", ""),
            ("Lead", "", ""),
            ("Piano", "", ""),
        ):
            row = {"category": cat, "subtype": subtype, "comment": comment}
            expected = category(
                {"label": labeled_category(row), "category": cat, "factory_comment": comment}
            )
            self.assertEqual(candidate_label(row), expected)
        self.assertEqual(candidate_label({}), "synth")

    def test_stem_map_requires_complete_distinct_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            for name in STEM_NAMES:
                (root / f"{name}.wav").touch()
            manifest = root / "stems.json"
            paths = {name: f"{name}.wav" for name in STEM_NAMES - {"synth"}}
            manifest.write_text(json.dumps(paths))
            result = stem_paths(manifest, root / "synth.wav")
            self.assertEqual(set(result), STEM_NAMES)
            manifest.write_text(json.dumps({**paths, "keys": "bass.wav"}))
            with self.assertRaises(ValueError):
                stem_paths(manifest, root / "synth.wav")
            del paths["keys"]
            manifest.write_text(json.dumps(paths))
            with self.assertRaises(ValueError):
                stem_paths(manifest, root / "synth.wav")

    def test_stem_map_rejected_without_separated_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            preset = root / "patch.native"
            preset.write_bytes(b"preset")
            midi = root / "phrase.mid"
            midi.write_bytes(b"midi")
            target = root / "reference.wav"
            write_raw_wav(target, np.zeros((2, 4800), dtype=np.float32), 48000)
            stem_map = root / "stems.json"
            stem_map.write_text("{}")
            modes: tuple[FactoryRanking, ...] = ("baseline", "shared")
            for mode in modes:
                with self.subTest(mode=mode):
                    destination = root / mode
                    cache = root / "cache"
                    with self.assertRaisesRegex(
                        ValueError, "--stem-map requires --factory-ranking separated"
                    ):
                        match(
                            target, midi, destination, cache,
                            presets=(str(preset),),
                            factory_ranking=mode, stem_map=stem_map,
                        )
                    self.assertFalse(destination.exists())
                    self.assertFalse(cache.exists())

    def test_opt_in_changes_only_factory_order_and_records_frozen_features(self) -> None:
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("minifreak_lab.matcher.MiniFreakRenderer") as renderer_type,
            patch("minifreak_lab.matcher.catalog") as catalog,
            patch("minifreak_lab.matcher.paired_components") as pairs,
        ):
            root = Path(temporary).resolve()
            source_a, source_b = root / "a.native", root / "b.native"
            source_a.write_bytes(b"a")
            source_b.write_bytes(b"b")
            midi, target = root / "phrase.mid", root / "synth.wav"
            midi.write_bytes(b"midi")
            rate = 48000
            time = np.arange(rate) / rate
            spans = ((0.05, 0.35), (0.45, 0.75))
            gate = ((time >= 0.05) & (time < 0.35)) | ((time >= 0.45) & (time < 0.75))
            audio = np.stack([0.2 * gate * np.sin(2 * np.pi * 440 * time)] * 2).astype(np.float32)
            other = np.stack([0.15 * gate * np.sin(2 * np.pi * 560 * time)] * 2).astype(np.float32)
            write_raw_wav(target, audio, rate)
            for name in STEM_NAMES - {"synth"}:
                write_raw_wav(root / f"{name}.wav", audio * 0.1, rate)
            stem_map = root / "stem-map.json"
            stem_map.write_text(
                json.dumps({name: f"{name}.wav" for name in STEM_NAMES - {"synth"}})
            )
            catalog.return_value = [
                {"file_path": str(source_a), "category": "Bass"},
                {"file_path": str(source_b), "category": "Pad"},
            ]
            original = RenderedPhrase(audio, rate, b"a", {"Vcf_Cutoff": 0.4}, "test")
            selected = RenderedPhrase(other, rate, b"b", {"Vcf_Cutoff": 0.5}, "test")
            renderer = renderer_type.return_value.__enter__.return_value
            renderer.plugin_identity = "test"
            renderer.plugin_version = "test"
            renderer.midi_info = MidiPhrase((), spans, 0.8)
            renderer.inspect.return_value = PatchInspection("Test", {}, {}, (), ())
            renderer.render_candidate.side_effect = [original, selected] + [selected] * 8
            renderer.render.return_value = selected
            pairs.side_effect = [np.ones(len(PAIR_COLUMNS)), np.zeros(len(PAIR_COLUMNS))]
            out = root / "match"
            status = match(
                target,
                midi,
                out,
                root / "cache",
                presets=(str(source_a), str(source_b)),
                max_trials=0,
                tail_seconds=0.2,
                factory_ranking="separated",
                stem_map=stem_map,
            )
            self.assertEqual(status, "partial_shortlist")
            report = json.loads((out / "manifest.json").read_text())
            self.assertEqual(report["factory_ranking"]["config_sha256"], CONFIG_SHA)
            self.assertEqual(report["selected_source"]["source"], str(source_b))
            self.assertEqual(report["selected_source"]["ranking_route"], "pad")
            self.assertEqual(report["factory_candidates"][0]["score"], 0.0)
            self.assertGreater(report["tuning"]["baseline_score"], 0.0)
            self.assertEqual(set(report["stem_references"]), STEM_NAMES)
            self.assertTrue(report["A"]["reload_validation_passed"])
            self.assertTrue(report["B"]["reload_validation_passed"])
            self.assertEqual(pairs.call_count, 2)

    def test_native_stereo_stems_match_preconverted_ranking_and_preserve_inputs(self) -> None:
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("minifreak_lab.matcher.MiniFreakRenderer") as renderer_type,
            patch("minifreak_lab.matcher.catalog") as catalog,
        ):
            root = Path(temporary).resolve()
            native, converted = root / "native", root / "converted"
            native.mkdir()
            converted.mkdir()
            midi = root / "phrase.mid"
            midi.write_bytes(b"midi")
            native_rate, scoring_rate = 44100, 48000
            spans = ((0.05, 0.35), (0.45, 0.75))

            def tone(
                rate: int, frequency: float
            ) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
                time = np.arange(rate) / rate
                gate = ((time >= 0.05) & (time < 0.35)) | ((time >= 0.45) & (time < 0.75))
                return np.stack(
                    (
                        0.2 * gate * np.sin(2 * np.pi * frequency * time),
                        0.16 * gate * np.sin(2 * np.pi * frequency * time + 0.3),
                    )
                ).astype(np.float32)

            for name in STEM_NAMES:
                stem = tone(native_rate, 440 if name == "synth" else 900)
                path = native / f"{name}.wav"
                write_raw_wav(path, stem if name == "synth" else stem * 0.01, native_rate)
                resampled, rate = read_wav(path, scoring_rate)
                write_raw_wav(converted / path.name, resampled, rate)
            paths = {name: f"{name}.wav" for name in STEM_NAMES - {"synth"}}
            for directory in (native, converted):
                (directory / "stem-map.json").write_text(json.dumps(paths))
            source_paths = []
            for name in ("a", "b", "c"):
                source = root / f"{name}.native"
                source.write_bytes(name.encode())
                source_paths.append(source)
            catalog.return_value = [
                {"file_path": str(source), "category": label}
                for source, label in zip(source_paths, ("Lead", "Bass", "Pad"), strict=True)
            ]
            candidate_audio = [
                read_wav(converted / "synth.wav")[0],
                tone(scoring_rate, 650),
                tone(scoring_rate, 1200),
            ]
            candidates = [
                RenderedPhrase(
                    audio.astype(np.float32),
                    scoring_rate,
                    source.read_bytes(),
                    {"Vcf_Cutoff": 0.4},
                    "test",
                )
                for audio, source in zip(candidate_audio, source_paths, strict=True)
            ]
            renderer = renderer_type.return_value.__enter__.return_value
            renderer.plugin_identity = "test"
            renderer.plugin_version = "test"
            renderer.midi_info = MidiPhrase((), spans, 0.8)
            renderer.inspect.return_value = PatchInspection("Test", {}, {}, (), ())
            reports = []
            for directory in (native, converted):
                renderer.render_candidate.side_effect = candidates + [candidates[0]] * 8
                renderer.render.return_value = candidates[0]
                out = root / f"{directory.name}-match"
                status = match(
                    directory / "synth.wav",
                    midi,
                    out,
                    root / f"{directory.name}-cache",
                    presets=tuple(map(str, source_paths)),
                    max_trials=0,
                    tail_seconds=0.2,
                    factory_ranking="separated",
                    stem_map=directory / "stem-map.json",
                )
                report = json.loads((out / "manifest.json").read_text())
                self.assertEqual(status, "complete", report.get("error"))
                self.assertEqual(report["selected_source"]["source"], str(source_paths[0]))
                self.assertEqual(
                    report["reference"]["original_sample_rate"],
                    native_rate if directory == native else scoring_rate,
                )
                for name, row in report["stem_references"].items():
                    original = directory / f"{name}.wav"
                    self.assertEqual(row["sha256"], sha(original))
                    self.assertEqual(sha(out / row["file"]), sha(original))
                reports.append(report)
            before, after = reports
            for left, right in zip(
                before["factory_candidates"], after["factory_candidates"], strict=True
            ):
                self.assertEqual(left["ranking_components"], right["ranking_components"])
                self.assertEqual(left["ranking_score"], right["ranking_score"])
            self.assertEqual(
                [r["source"] for r in before["shortlist"]],
                [r["source"] for r in after["shortlist"]],
            )

            bad_inputs = {
                "rate": (tone(scoring_rate, 900), scoring_rate),
                "channels": (tone(native_rate, 900)[:1], native_rate),
                "frames": (tone(native_rate, 900)[:, :-1], native_rate),
            }
            for label, (audio, rate) in bad_inputs.items():
                with self.subTest(mismatch=label):
                    bad = native / f"bad-{label}.wav"
                    write_raw_wav(bad, audio, rate)
                    stem_map = native / f"bad-{label}.json"
                    stem_map.write_text(json.dumps({**paths, "keys": bad.name}))
                    renderer.render_candidate.reset_mock()
                    out = root / f"bad-{label}-match"
                    status = match(
                        native / "synth.wav",
                        midi,
                        out,
                        root / f"bad-{label}-cache",
                        presets=tuple(map(str, source_paths)),
                        max_trials=0,
                        tail_seconds=0.2,
                        factory_ranking="separated",
                        stem_map=stem_map,
                    )
                    report = json.loads((out / "manifest.json").read_text())
                    self.assertEqual(status, "failed")
                    self.assertIn(
                        "Stem keys does not match the synth WAV timeline", report["error"]
                    )
                    renderer.render_candidate.assert_not_called()

    def test_gate_uses_paired_interval_and_both_noninferiority_conditions(self) -> None:
        outcome = {
            "top1": {"delta": 0.04, "cluster_bootstrap_95": [0.01, 0.07]},
            "top5": {"delta": 0.0},
            "mae": {"delta": -0.001},
        }
        self.assertTrue(accept_ranker(outcome))
        for key, rejected in (
            ("top1", {"delta": 0.04, "cluster_bootstrap_95": [0.0, 0.07]}),
            ("top5", {"delta": -0.001}),
            ("mae", {"delta": 0.001}),
        ):
            self.assertFalse(accept_ranker({**outcome, key: rejected}))

    def test_selection_excludes_prior_names_and_renamed_parameter_copies(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            factory = root / "Factory"
            factory.mkdir()
            prior = root / "prior"
            prior.mkdir()
            rows = []
            for name in ("Old", "Renamed", "New Lead", "New Bass"):
                path = factory / name
                path.write_text(name)
                rows.append(
                    {
                        "name": name,
                        "file_path": str(path),
                        "category": "Lead",
                        "subtype": "",
                        "comment": "",
                    }
                )
            (prior / "selection.json").write_text(json.dumps([str(factory / "Old")]))
            (prior / "edited.vstpreset").write_text("different bytes")

            def state_hash(path: Path) -> str:
                return "copied" if path.name in {"Renamed", "edited.vstpreset"} else path.name

            with (
                patch("research.synth_stem_holdout.LIBRARY", root),
                patch("research.synth_stem_holdout.catalog", return_value=rows),
                patch("research.synth_stem_holdout._state_hash", side_effect=state_hash),
            ):
                selected = select_paths([prior], root / "out", total=2)
            self.assertEqual({path.name for path in selected}, {"New Lead", "New Bass"})
            receipt = json.loads((root / "out/exclusion.json").read_text())
            self.assertEqual(
                {item["name"] for item in receipt["excluded_factory"]}, {"Old", "Renamed"}
            )

    def test_holdout_excludes_failed_or_prior_state_before_one_shot_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            heldout = root / "heldout"
            heldout.mkdir()
            test = root / "test"
            test.mkdir()
            sources = [
                {
                    "path": f"source-{i}",
                    "name": f"name-{i}",
                    "source_sha256": f"sourcehash-{i}",
                    "state_sha256": f"native-{i}",
                }
                for i in range(61)
            ]
            (root / "exclusion.json").write_text(
                json.dumps(
                    {
                        "prior_hashes": ["old-edit"],
                        "prior_names": [],
                        "prior_paths": [],
                        "prior_state_sources": {},
                    }
                )
            )
            (root / "selection.json").write_text(
                json.dumps(
                    {
                        "sources": sources,
                        "exclusion_sha256": sha(root / "exclusion.json"),
                        "frozen_sha256": CONFIG_SHA,
                    }
                )
            )
            (heldout / "dataset.json").write_text(
                json.dumps(
                    {
                        "source_paths": [r["path"] for r in sources],
                    }
                )
            )
            (heldout / "performance.mid").touch()
            items = []
            for i, src in enumerate(sources):
                (heldout / f"{i:02}").mkdir()
                takes = {
                    kind: {"preset_sha256": f"{i}-{kind}"}
                    for kind in ("factory", "repeat", "single", "complex")
                }
                if i == 0:
                    takes["complex"]["preset_sha256"] = "old-edit"
                items.append(
                    {
                        "id": f"{i:02}",
                        "source": src["path"],
                        "name": src["name"],
                        "source_sha256": src["source_sha256"],
                        "takes": takes,
                    }
                )
            with (
                patch("research.synth_stem_holdout.load_items", return_value=items),
                patch(
                    "research.synth_stem_holdout._state_hash",
                    side_effect=lambda p: str(p.resolve()),
                ),
            ):
                validate_rendered(root)
            eligibility = json.loads((root / "eligible.json").read_text())
            self.assertEqual(len(eligibility["accepted"]), 60)
            self.assertEqual(eligibility["rejected"][0]["source"]["path"], "source-0")
            eligible = root / "heldout-eligible"
            self.assertEqual((eligible / "00").resolve(), heldout / "01")
            (test / "manifest.json").write_text(
                json.dumps(
                    {
                        "dataset": str(eligible),
                        "split": "test",
                        "model_sha256": MODEL_SHA,
                        "targets": list(TARGETS),
                    }
                )
            )
            eligible_items = [{**r, "id": f"{i:02}"} for i, r in enumerate(items[1:])]
            truth = np.repeat(np.arange(60), 3)
            rows = [
                {"target_index": int(i), "label": "lead", "kind": kind}
                for i in range(60)
                for kind in ("repeat", "single", "complex")
            ]
            receipt = {
                "columns": list(PAIR_COLUMNS),
                "features_sha256": "fixture",
                "query_rows": rows,
                "candidates": eligible_items,
            }
            pairs = np.ones((180, 60, len(PAIR_COLUMNS)))
            pairs[np.arange(180), truth] = 0
            # The ranker and both controls all retrieve the same true candidates.
            matrix = {"truth": truth, "pair": pairs}
            for key in ("mae", "fine_synth", "fine_route", "spectral", "mfcc"):
                matrix[key] = np.zeros((180, 60))
            with (
                patch("research.synth_stem_holdout.load_matrix", return_value=(receipt, matrix)),
                patch("research.synth_stem_holdout.load_items", return_value=eligible_items),
                patch(
                    "research.synth_stem_holdout._state_hash",
                    side_effect=lambda p: str(p.resolve()),
                ),
            ):
                evaluate(root)
                result = json.loads((test / "results.json").read_text())
                self.assertTrue(result["runtime_ranker_parity"])
                self.assertFalse(result["accept_as_default"])
                self.assertEqual(result["metrics"]["ranker"]["top1"], 1.0)
                with self.assertRaises(FileExistsError):
                    evaluate(root)


if __name__ == "__main__":
    unittest.main()
