import json
import unittest
from pathlib import Path

from minifreak_lab.experiments import PROTOCOL, read_json
from minifreak_lab.intent import parse


class IntentTests(unittest.TestCase):
    def test_frozen_prompts_select_one_measured_axis(self) -> None:
        for family, prompt in read_json(PROTOCOL)["acceptance_prompts"].items():
            with self.subTest(family=family):
                result = parse(prompt)
                self.assertEqual(result["status"], "parsed")
                self.assertEqual(result["family"], family)
                self.assertEqual(len(result["axes"]), 1)
                self.assertEqual(len(result["unspecified_axes"]), 3)

    def test_unresolved_requirements_keep_original_offsets(self) -> None:
        cases = json.loads(
            Path(__file__)
            .with_name("data")
            .joinpath("tone-intent.json")
            .read_text(encoding="utf-8")
        )
        for case in cases:
            with self.subTest(prompt=case["prompt"]):
                result = parse(case["prompt"])
                self.assertEqual(result["status"], case["status"])
                for span in result["spans"] + result["unsupported_spans"]:
                    self.assertEqual(result["prompt"][span["start"] : span["end"]], span["text"])
                if "negation" in case:
                    self.assertIn(
                        case["negation"],
                        [span["text"] for span in result["spans"] if span["negated"]],
                    )
                if "conflict" in case:
                    self.assertIn(case["conflict"], result["conflicts"])
                if "unknown" in case:
                    self.assertIn(
                        case["unknown"], [span["text"] for span in result["unsupported_spans"]]
                    )

    def test_attached_unknown_text_does_not_turn_into_an_affirmation(self) -> None:
        self.assertEqual(parse("notbright bass")["axes"], {})
        self.assertEqual(parse("dark bass / bright pad")["status"], "needs_clarification")
