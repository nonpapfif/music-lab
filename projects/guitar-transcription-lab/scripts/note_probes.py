from __future__ import annotations

import json
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, sosfilt, stft

from scripts.continuous_research import timestamp, write_json
from scripts.diagnostic_artifacts import file_sha256
from scripts.evaluate_notes import score_notes
from scripts.note_model import decode_notes, note_targets
from scripts.prepare_research_data import OPEN_PITCHES
from scripts.research_model import HOP, LOW, PITCHES, ROOT, SR, decode, load_bank
from scripts.simulation_cases import event, render


def spectral_distance(reference: NDArray[np.float32], candidate: NDArray[np.float32]) -> float:
    values = []
    for length in (512, 2048, 8192):
        kwargs = dict(fs=SR, nperseg=length, noverlap=length - HOP)
        target = np.abs(stft(reference, **kwargs)[2]).astype(np.float64)
        estimate = np.abs(stft(candidate, **kwargs)[2]).astype(np.float64)
        gain = np.clip(np.sum(target * estimate) / max(np.sum(estimate**2), 1e-12), 0.1, 10)
        estimate *= gain
        convergence = np.linalg.norm(target - estimate) / max(np.linalg.norm(target), 1e-12)
        log_distance = np.mean(np.abs(np.log1p(100 * target) - np.log1p(100 * estimate)))
        values.append(float(convergence + log_distance))
    return float(np.mean(values))


def wet(audio: NDArray[np.float32], mode: str) -> NDArray[np.float32]:
    normalized = audio * 0.65 / max(float(np.max(np.abs(audio))), 1e-8)
    if mode == "clean":
        return normalized
    if mode == "drive":
        return sosfilt(butter(2, 5000, fs=SR, output="sos"), np.tanh(5 * normalized)).astype(
            np.float32
        )
    raise ValueError(f"Unknown known forward effect: {mode}")


def resynthesis_probe() -> dict[str, Any]:
    training = load_bank(ROOT / "data/continuous-v1/train_p1.npz")
    development = load_bank(ROOT / "data/continuous-v1/validation_p2.npz")
    canonical: dict[int, tuple[int, int]] = {}
    for string, fret in training:
        canonical.setdefault(OPEN_PITCHES[string] + fret, (string, fret))
    rows = []
    for source_position in list(development)[::6]:
        pitch = OPEN_PITCHES[source_position[0]] + source_position[1]
        pitches = [
            p for p in (pitch, pitch - 12, pitch + 12, pitch - 7, pitch + 7) if p in canonical
        ]
        observed = render([event(0.25, 0.55, pitch, source_position)], development)
        for mode in ("clean", "drive"):
            target = wet(observed, mode)
            ranked = []
            for candidate in pitches:
                hypothesis = render([event(0.25, 0.55, candidate, canonical[candidate])], training)
                ranked.append(
                    {
                        "midi_pitch": candidate,
                        "distance": spectral_distance(target, wet(hypothesis, mode)),
                    }
                )
            ranked.sort(key=lambda row: row["distance"])
            rank = next(i + 1 for i, row in enumerate(ranked) if row["midi_pitch"] == pitch)
            rows.append(
                {
                    "source_position": source_position,
                    "reference_pitch": pitch,
                    "mode": mode,
                    "correct_pitch_rank": rank,
                    "candidates": ranked,
                }
            )
    shape = [(6, 0), (5, 2), (4, 2), (3, 1), (2, 0), (1, 0)]
    chords = []
    if all(p in training and p in development for p in shape):
        truth = [
            event(0.25 + i * 0.01, 0.55, OPEN_PITCHES[s] + f, (s, f))
            for i, (s, f) in enumerate(shape)
        ]
        candidates = {
            "complete": truth,
            "missing_middle_voice": truth[:2] + truth[3:],
            "extra_semitone": truth + [event(0.3, 0.55, 65, canonical[65])],
        }
        for mode in ("clean", "drive"):
            target = wet(render(truth, development), mode)
            chord_ranked: list[dict[str, Any]] = [
                {
                    "hypothesis": name,
                    "distance": spectral_distance(target, wet(render(notes, training), mode)),
                }
                for name, notes in candidates.items()
            ]
            chord_ranked.sort(key=lambda row: row["distance"])
            chords.append({"mode": mode, "ranked": chord_ranked})
    return {
        "single_note_trials": len(rows),
        "single_note_top1": sum(row["correct_pitch_rank"] == 1 for row in rows),
        "single_note_results": rows,
        "strum_hypotheses": chords,
        "scope": "Controlled pitch ranking with fixture onset/offset and known forward effect",
        "renderer": "P1 canonical timbres; P2 observed timbres; no P2 template fitting",
        "gain_fit": "One scalar per STFT resolution bounded to [0.1, 10]",
        "limits": "No onset estimation, unknown-effect fitting or general transcription validation",
        "promotion": "Diagnostic only; reconstruction distance does not prove musical correctness",
    }


def oracle_probe() -> dict[str, Any]:
    source = ROOT / "runs/pre-review-v1/cases.json"
    cases = json.loads(source.read_text())
    rows = []
    for case in cases:
        notes = [n for n in case["notes"] if n["kind"] == "performed"]
        if any(n.get("curve") for n in notes):
            continue
        if any(not LOW <= round(n["midi_pitch"]) < LOW + PITCHES for n in notes):
            continue
        target = note_targets(notes, 0, 201)
        legacy = np.zeros((9, PITCHES, 201), dtype=np.float32)
        legacy[:3] = target
        scores = {
            "legacy": score_notes(notes, decode(legacy, 0), 0.05, True),
            "current": score_notes(notes, decode_notes(target, 2.0), 0.05, True),
        }
        rows.append({"id": case["id"], "group": case["group"], "scores": scores})
    return {
        "cases": len(rows),
        "source_sha256": file_sha256(source),
        "cases_with_missed_notes": {
            name: sum(row["scores"][name]["false_negatives"] > 0 for row in rows)
            for name in ("legacy", "current")
        },
        "failures": [r for r in rows if r["scores"]["current"]["false_negatives"] > 0],
        "rows": rows,
        "scope": "Same ideal frame/onset/offset maps; performed notes; continuous curves excluded",
        "limits": "Oracle decoding only; overlapping same-pitch sources remain unrepresented",
    }


if __name__ == "__main__":
    report: dict[str, Any] = {
        "created_at": timestamp(),
        "oracle": oracle_probe(),
        "resynthesis": resynthesis_probe(),
    }
    output = ROOT / "runs/note-v2/probes.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    print(
        json.dumps(
            {
                "oracle": report["oracle"]["cases_with_missed_notes"],
                "resynthesis_top1": report["resynthesis"]["single_note_top1"],
                "resynthesis_trials": report["resynthesis"]["single_note_trials"],
            }
        )
    )
