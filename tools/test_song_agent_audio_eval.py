import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import song_agent_audio_eval as audio_eval


class ListeningScoreTests(unittest.TestCase):
    def test_key_mode_enharmonics_abstentions_and_attempt_count(self):
        rows = [
            {"type": "key", "clip_id": key, "truth": "C# minor"}
            for key in ("match", "wrong-mode", "abstain", "unattempted")
        ]
        scores = audio_eval.score_rows(
            rows,
            {
                "match": {"answer": "  d♭ MINOR "},
                "wrong-mode": {"answer": "C♯ major"},
                "abstain": None,
                "not-on-manifest": {"answer": "C# minor"},
            },
        )
        self.assertEqual(set(scores), {"key"})
        key = scores["key"]
        self.assertEqual(key["n"], 3)
        self.assertEqual([i["accuracy"] for i in key["items"]], [1.0, 0.0, 0.0])
        self.assertAlmostEqual(key["mean"], 1 / 3)
        self.assertAlmostEqual(key["sd"], 2**0.5 / 3)

    def test_synth_attack_is_scored_independently_of_sound_class(self):
        rows = [
            {
                "type": "sound_type",
                "clip_id": name,
                "truth": "pad",
                "attack_truth": "gradual",
            }
            for name in ("a", "b")
        ]
        scores = audio_eval.score_rows(
            rows,
            {"a": {"answer": " PAD "}, "b": {"answer": "pad", "attack": "Gradual "}},
        )["sound_type"]
        self.assertEqual(scores["mean"], 1)
        self.assertEqual(scores["attack_accuracy"], 0.5)
        self.assertIsNone(scores["items"][0]["attack_prediction"])

    def test_guitar_only_scores_requested_fields_and_does_not_coerce_types(self):
        truth = {"drive": "clean", "delay": False, "modulation": "chorus"}
        rows = [{"type": "guitar_fx", "clip_id": "g", "truth": truth}]
        answer = {"drive": " Clean ", "delay": 0, "extra": "chorus"}
        scores = audio_eval.score_rows(rows, {"g": answer})["guitar_fx"]
        self.assertAlmostEqual(scores["mean"], 1 / 3)
        self.assertEqual(
            scores["items"][0]["prediction"],
            {"drive": "clean", "delay": 0, "modulation": None},
        )

    def test_vocal_macro_f1_penalizes_abstentions_and_false_positives(self):
        rows = [
            {
                "type": "vocal_fx",
                "clip_id": name,
                "truth": {"delay": delay, "tune": False},
            }
            for name, delay in (("a", True), ("b", True), ("c", False))
        ]
        predictions = {
            "a": {"delay": True, "tune": False},
            "b": {"delay": None, "tune": False},
            "c": {"delay": True, "tune": False},
        }
        scores = audio_eval.score_rows(rows, predictions)["vocal_fx"]
        self.assertAlmostEqual(scores["macro_f1"], 0.25)
        self.assertAlmostEqual(scores["mean"], 2 / 3)


class ParseTests(unittest.TestCase):
    def test_multiline_media_type_fence_preserves_json_payload(self):
        text = '```application/json\n[{"id":"A","answer":"bass"}]\n```'
        self.assertEqual(audio_eval.parse(text), [{"id": "A", "answer": "bass"}])

    def test_fence_keeps_payload_on_the_first_line(self):
        for text, want in (
            ('```{"a":\n1}```', {"a": 1}),
            ('```json {"a":\n1}\n```', {"a": 1}),
            ("```123```", 123),
        ):
            self.assertEqual(audio_eval.parse(text), want)

    def test_fenced_answers_parse_on_one_or_many_lines(self):
        for text in (
            '[{"id": "A"}]',
            '```[{"id": "A"}]```',
            '```json [{"id": "A"}]```',
            '```json\n[{"id": "A"}]\n```',
            '```\n[{"id": "A"}]\n```',
        ):
            self.assertEqual(audio_eval.parse(text), [{"id": "A"}], text)
        self.assertIsNone(audio_eval.parse("```not json```"))


class ListeningLogTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.log = self.root / "events.jsonl"
        self.scores = self.root / "agy-instrument-scores.json"
        self.reads = []
        rows = []
        for clip_id, truth in (("A", "bass"), ("B", "piano")):
            path = str(self.root / f"{clip_id}.wav")
            rows.append(
                {
                    "type": "instrument",
                    "clip_id": clip_id,
                    "truth": truth,
                    "clip": {"path": path},
                }
            )
            self.reads.append(
                {
                    "event": "step_update",
                    "step_update": {
                        "tool_name": "read_file",
                        "state": "DONE",
                        "tool_info": {"parameters": {"Path": path}},
                    },
                }
            )
        (self.root / "manifest.json").write_text(json.dumps(rows))

    def write_log(self, response, *, reads=None, status="SUCCESS"):
        result = {"event": "result", "result": {"status": status, "response": response}}
        events = [*(self.reads if reads is None else reads), result]
        self.log.write_text("Local fixture\n" + "\n".join(map(json.dumps, events)))

    def test_cli_joins_fenced_answers_by_id_in_manifest_order(self):
        answers = [{"id": "B", "answer": "Piano "}, {"id": "A", "answer": "Guitar"}]
        self.write_log("```json\n" + json.dumps(answers) + "\n```")
        args = ["audio_eval", "agy-score", str(self.root), str(self.log), "instrument"]
        with patch.object(sys, "argv", args):
            audio_eval.main()
        result = json.loads(self.scores.read_text())["instrument"]
        self.assertEqual([item["id"] for item in result["items"]], ["A", "B"])
        self.assertEqual([item["accuracy"] for item in result["items"]], [0, 1])
        self.assertEqual(result["mean"], 0.5)

    def test_incomplete_or_duplicate_answers_do_not_publish_scores(self):
        for response in ("not JSON", '[{"id":"A"}]', '[{"id":"A"},{"id":"A"}]'):
            with self.subTest(response=response):
                self.write_log(response)
                with self.assertRaisesRegex(ValueError, "every unique sample"):
                    audio_eval.agy_score(self.root, self.log, "instrument")
                self.assertFalse(self.scores.exists())

    def test_missing_read_or_failed_result_does_not_publish_scores(self):
        for reads, status, reason in (
            ([], "SUCCESS", "no read_file"),
            (self.reads[:1], "SUCCESS", "paths differ"),
            (self.reads, "FAILED", "did not finish"),
        ):
            with self.subTest(reason=reason):
                self.write_log('[{"id":"A"},{"id":"B"}]', reads=reads, status=status)
                with self.assertRaisesRegex(ValueError, reason):
                    audio_eval.agy_score(self.root, self.log, "instrument")
                self.assertFalse(self.scores.exists())
