"""Concatenate level-matched anonymous takes in their existing playback order."""

import json
from pathlib import Path

import numpy as np
from pedalboard.io import AudioFile

from minifreak_lab.match_features import distance, measure, read_wav
from minifreak_lab.match_midi import read_midi

ROOT = Path(__file__).resolve().parents[1]


def main():
    report = {"role": "bass", "independent_reference_presets": 1,
              "listening_votes": {"B_win": 0, "tie": 0, "A_win": 0, "judgments": 0},
              "listening_status": "not_listening_reviewed", "phrases": {}}
    for name, fixture in [("release", "input"), ("release-evaluation", "release-evaluation")]:
        base = ROOT / name
        phrase = read_midi(ROOT / fixture / "phrase.mid")
        ref, rate = read_wav(ROOT / fixture / "reference.wav")
        reference = measure(ref, rate, phrase.note_spans)
        scores = {}
        for patch in ("A", "B"):
            samples, sr = read_wav(base / f"{patch}.wav")
            assert sr == rate and ref.shape == samples.shape, (ref.shape, samples.shape)
            scores[patch] = distance(reference, measure(samples, sr, phrase.note_spans))
        takes = sorted((base / "blind").glob("*.wav"))
        assert len(takes) == 3, takes
        segments = []
        stats = []
        for track in takes:
            audio, sr = read_wav(track)
            assert sr == rate and audio.shape == ref.shape, (track, sr, audio.shape)
            assert np.isfinite(audio).all() and 0 < np.max(np.abs(audio)) < 1
            stats.append({"file":track.name, "rms_dbfs": float(10*np.log10(np.mean(audio**2))),
                          "peak":float(np.max(np.abs(audio)))})
            segments.append(audio)
        # A listening copy may differ from its raw recording by one scalar and PCM rounding.
        ref64 = ref.astype(np.float64)
        first64 = segments[0].astype(np.float64)
        gain = np.sum(first64 * ref64) / np.sum(ref64 ** 2)
        assert gain > 0 and np.max(np.abs(first64 - gain * ref64)) < 2e-5
        levels = [row["rms_dbfs"] for row in stats]
        assert max(levels)-min(levels) < 0.05, (name, levels)
        silence = np.zeros((2, rate*3//4), dtype=np.float32)
        playlist = np.concatenate([segments[0], silence, segments[1], silence, segments[2]],axis=1)
        with AudioFile(str(base / "listen.wav"), "w", rate, 2, bit_depth=24) as handle:
            handle.write(playlist)
        report["phrases"][name] = {"score_lower_is_better": scores, "blind_wavs": stats,
                                   "listener_choices": ["first_candidate","second_candidate","tie"],
                                   "file_order": ["reference","first_candidate","second_candidate"]}
    (ROOT / "release-comparison.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
