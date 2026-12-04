import random
import unittest
from typing import Any, ClassVar

import numpy as np

from acoustic import mantra_harmony as mh
from acoustic.features import RATE
from research import mantra_harmony_gate as gate
from research import vocal_harmony_decode as research


def random_notes(seed: int) -> tuple[list[mh.Note], list[mh.Note]]:
    rng = random.Random(seed)
    lead, backing = [], []
    t = 0.0
    shifts = rng.sample([-12, -5, -3, 3, 4, 7, 12], rng.randint(1, 3))
    for _ in range(12):
        d = rng.uniform(0.15, 0.6)
        p = rng.choice([55, 57, 59, 60, 62, 64, 65, 67])
        lead.append(mh.Note(t, t + d, p + rng.uniform(-0.2, 0.2), rng.random()))
        for s in shifts:
            if rng.random() < 0.85:
                backing.append(mh.Note(t + 0.02, t + d, p + s, rng.random()))
        t += d + rng.uniform(0, 0.1)
    return lead, backing


class CandidateParityTest(unittest.TestCase):
    def test_matches_frozen_research_candidate(self) -> None:
        for seed in range(25):
            for mode in ("major", "minor"):
                key = {"root": seed % 12, "mode": mode}
                lead, backing = random_notes(seed)
                old = research.mantra_candidate(
                    [research.Note(*vars(n).values()) for n in lead],
                    [research.Note(*vars(n).values()) for n in backing],
                    key,
                    0.35,
                )
                new = mh.harmony_candidate(lead, backing, key)
                self.assertEqual((new["mode"], new["voices"]), (old["mode"], old["voices"]))

    def test_lead_notes_match_research_lead_track(self) -> None:
        t = np.arange(RATE * 2) / RATE
        f = np.where(t < 1, 220.0, 261.63)
        x = (0.3 * np.sin(2 * np.pi * np.cumsum(f) / RATE)).astype(np.float64)
        _, expected = research.lead_track(research.spectrum(x))
        actual = mh.lead_notes(x)
        self.assertEqual([vars(n) for n in actual], [vars(n) for n in expected])
        self.assertEqual([round(n.pitch) for n in actual], [57, 60])


class GateTest(unittest.TestCase):
    key: ClassVar[dict[str, Any]] = {"root": 0, "mode": "major"}

    def test_abstains_without_backing(self) -> None:
        lead = [mh.Note(0, 1, 60)]
        report = mh.gated_report(lead, [], self.key)
        self.assertEqual(report["status"], "abstained")
        self.assertIsNone(report["mantra_fields"])
        self.assertEqual(report["confidence"], 0.0)

    def test_emits_unambiguous_chromatic_voice(self) -> None:
        # Lead notes whose minor third above is outside C major separate the modes.
        pitches = [61, 63, 66, 68, 70, 61, 66]
        lead = [mh.Note(i * 0.5, i * 0.5 + 0.45, p) for i, p in enumerate(pitches)]
        backing = [mh.Note(n.start, n.end, n.pitch + 3) for n in lead]
        report = mh.gated_report(lead, backing, self.key)
        self.assertEqual(report["status"], "emitted")
        self.assertEqual(report["candidate"]["voices"][0]["shift"], 3)
        fields = report["mantra_fields"]
        self.assertEqual(fields["parameters.scale"], "0")
        self.assertEqual(fields["voicePair1.voice1ChromaticInterval"], "3")
        self.assertEqual(fields["voicePair1.voice1Octave"], "1")
        self.assertEqual(fields["voicePair2.voice1Active"], "false")

    def test_threshold_controls_emission(self) -> None:
        pitches = [61, 63, 66, 68, 70, 61, 66]
        lead = [mh.Note(i * 0.5, i * 0.5 + 0.45, p) for i, p in enumerate(pitches)]
        backing = [mh.Note(n.start, n.end, n.pitch + 3) for n in lead]
        score = mh.gated_report(lead, backing, self.key)["confidence"]
        report = mh.gated_report(lead, backing, self.key, threshold=score + 1e-9)
        self.assertEqual(report["status"], "abstained")

    def test_backing_latency_alignment(self) -> None:
        pitches = [61, 63, 66, 68, 70, 61, 66]
        lead = [mh.Note(i * 0.5, i * 0.5 + 0.45, p) for i, p in enumerate(pitches)]
        late = [mh.Note(n.start + 0.055, n.end + 0.055, n.pitch + 3) for n in lead]
        a = mh.gated_report(lead, late, self.key, backing_latency=0.055)
        b = mh.gated_report(lead, [mh.Note(n.start, n.end, n.pitch + 3) for n in lead], self.key)
        self.assertEqual(a["candidate"]["voices"], b["candidate"]["voices"])

    def test_octave_fields(self) -> None:
        candidate = {
            "mode": "diatonic",
            "key": {"root": 9, "mode": "minor"},
            "voices": [{"shift": 9}, {"shift": -2}],
        }
        fields = mh.mantra_fields(candidate)
        self.assertEqual(fields["parameters.scale"], "2")
        self.assertEqual(fields["parameters.key"], "0")
        self.assertEqual(fields["voicePair1.voice1Octave"], "2")
        self.assertEqual(fields["voicePair1.voice1Interval"], "2")
        self.assertEqual(fields["voicePair2.voice1Octave"], "1")
        self.assertEqual(fields["voicePair2.voice1Interval"], "-2")


class GateScoreTest(unittest.TestCase):
    def test_exact_uses_scale_and_shift_sets(self) -> None:
        record = {"scale": 2, "shifts": [3, 12]}
        candidate: dict[str, Any] = {
            "mode": "diatonic",
            "key": {"root": 0, "mode": "minor"},
            "voices": [{"shift": 12}, {"shift": 3}],
        }
        self.assertEqual(gate.exact(candidate, record), 1.0)
        candidate["mode"] = "chromatic"
        self.assertEqual(gate.exact(candidate, record), 0.0)

    def test_summary_counts_abstentions(self) -> None:
        rows = [
            {
                "id": str(i),
                "group": f"g{i % 3}",
                "condition": "stems",
                "voices": [{"shift": 3}],
                "confidence": i / 10,
                "correct": float(i % 2 == 0),
            }
            for i in range(10)
        ]
        baseline = {(str(i), "stems"): 0.0 for i in range(10)}
        result = gate.summarize(rows, baseline, 0.5)
        self.assertEqual(result["emitted"], 5)
        self.assertAlmostEqual(result["abstention"], 0.5)
        self.assertAlmostEqual(result["precision"], 0.4)
        self.assertAlmostEqual(result["paired_vs_schema3"], 0.4)


if __name__ == "__main__":
    unittest.main()
