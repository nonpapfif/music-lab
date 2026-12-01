"""Verify rendered release presets and assemble the blinded listening copies."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard.io import AudioFile

from .match_features import distance, measure, read_wav
from .match_midi import read_midi


def transfer(root: Path) -> None:
    import secrets
    import time

    from pedalboard import load_plugin  # type: ignore[attr-defined]

    from .audio import snapshot
    from .matcher import blind_comparison
    from .presets import PLUGIN, digest, read_preset

    output = root / "release-evaluation"
    release = root / "release"
    perf = json.loads((root / "provenance/evaluation-reference.json").read_text())
    notes = perf["notes_onset_gate_pitch_velocity"]
    events = sorted(
        (tick / 960, [status, note, vel])
        for start, gate, note, velocity in notes
        for tick, status, vel in [(start, 144, velocity), (start + gate, 128, 0)]
    )
    report = {}
    assert digest((output / "reference.wav").read_bytes()) == perf["reference_sha256"]
    for label in ("A", "B"):
        path = release / f"{label}.vstpreset"
        expected = read_preset(path)
        clock = time.perf_counter()
        plugin: Any = load_plugin(str(PLUGIN))
        plugin.load_preset(str(path))
        plugin.raw_state = plugin.raw_state
        loaded = snapshot(plugin)
        mismatches = [
            k
            for k, v in expected.values.items()
            if k not in loaded.values or abs(loaded.values[k] - v) > 0.0002
        ]
        assert not mismatches, (label, mismatches)
        assert loaded.name == expected.name, (label, loaded.name, expected.name)
        audio = plugin(
            [(msg, t) for t, msg in events],
            duration=perf["samples"] / 48000,
            sample_rate=48000,
            buffer_size=512,
            reset=True,
        )
        peak = float(np.max(np.abs(audio)))
        assert audio.shape == (2, perf["samples"]) and np.isfinite(audio).all()
        assert 1e-7 < peak < 1.0, (label, peak)
        wav = output / f"{label}.wav"
        with AudioFile(str(wav), "w", 48000, 2, bit_depth=24) as out:
            out.write(audio)
        report[label] = {
            "vstpreset_sha256": digest(path.read_bytes()),
            "wav_sha256": digest(wav.read_bytes()),
            "peak": peak,
            "direct_file_loader": "pedalboard.VST3Plugin.load_preset",
            "checked_control_count": len(expected.values),
            "mismatched_controls": mismatches,
            "render_count": 1,
            "render_and_verify_seconds": time.perf_counter() - clock,
        }
    blind_comparison(
        output, output / "reference.wav", output / "A.wav", output / "B.wav", secrets.randbits(64)
    )
    (output / "reload.json").write_text(json.dumps(report, indent=2) + "\n")


def assemble(root: Path) -> None:
    report: dict[str, Any] = {
        "role": "bass",
        "independent_reference_presets": 1,
        "listening_votes": {"B_win": 0, "tie": 0, "A_win": 0, "judgments": 0},
        "listening_status": "not_listening_reviewed",
        "phrases": {},
    }
    for name, fixture in [("release", "input"), ("release-evaluation", "release-evaluation")]:
        base = root / name
        phrase = read_midi(root / fixture / "phrase.mid")
        ref, rate = read_wav(root / fixture / "reference.wav")
        reference = measure(ref, rate, phrase.note_spans)
        scores = {}
        for patch in ("A", "B"):
            samples, sr = read_wav(base / f"{patch}.wav")
            assert sr == rate and ref.shape == samples.shape, (ref.shape, samples.shape)
            scores[patch] = distance(reference, measure(samples, sr, phrase.note_spans))
        takes = sorted((base / "blind").glob("*.wav"))
        assert len(takes) == 3, takes
        segments = []
        stats: list[dict[str, Any]] = []
        for track in takes:
            audio, sr = read_wav(track)
            assert sr == rate and audio.shape == ref.shape, (track, sr, audio.shape)
            assert np.isfinite(audio).all() and 0 < np.max(np.abs(audio)) < 1
            stats.append(
                {
                    "file": track.name,
                    "rms_dbfs": float(10 * np.log10(np.mean(audio**2))),
                    "peak": float(np.max(np.abs(audio))),
                }
            )
            segments.append(audio)
        # A listening copy may differ from its raw recording by one scalar and PCM rounding.
        ref64 = ref.astype(np.float64)
        first64 = segments[0].astype(np.float64)
        gain = np.sum(first64 * ref64) / np.sum(ref64**2)
        assert gain > 0 and np.max(np.abs(first64 - gain * ref64)) < 2e-5
        levels = [row["rms_dbfs"] for row in stats]
        assert max(levels) - min(levels) < 0.05, (name, levels)
        silence = np.zeros((2, rate * 3 // 4), dtype=np.float32)
        playlist = np.concatenate([segments[0], silence, segments[1], silence, segments[2]], axis=1)
        with AudioFile(str(base / "listen.wav"), "w", rate, 2, bit_depth=24) as handle:
            handle.write(playlist)
        report["phrases"][name] = {
            "score_lower_is_better": scores,
            "blind_wavs": stats,
            "listener_choices": ["first_candidate", "second_candidate", "tie"],
            "file_order": ["reference", "first_candidate", "second_candidate"],
        }
    (root / "release-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
