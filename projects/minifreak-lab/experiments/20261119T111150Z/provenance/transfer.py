"""Verify delivered VST3 files with the host file loader and play an unseen phrase."""

import json
import secrets
import time
from pathlib import Path

import numpy as np
from pedalboard import load_plugin
from pedalboard.io import AudioFile

from minifreak_lab.matcher import blind_comparison
from minifreak_lab.audio import snapshot
from minifreak_lab.presets import PLUGIN, digest, read_preset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "release-evaluation"
MATCH = ROOT / "release"


def main():
    perf = json.loads((ROOT / "provenance/evaluation-reference.json").read_text())
    notes = perf["notes_onset_gate_pitch_velocity"]
    events = sorted((tick / 960, [status, note, vel])
                    for start, gate, note, velocity in notes
                    for tick, status, vel in [(start, 144, velocity), (start+gate, 128, 0)])
    report = {}
    assert digest((OUT / "reference.wav").read_bytes()) == perf["reference_sha256"]
    for label in ("A", "B"):
        path = MATCH / f"{label}.vstpreset"
        expected = read_preset(path)
        clock = time.perf_counter()
        plugin = load_plugin(str(PLUGIN))
        plugin.load_preset(str(path))
        plugin.raw_state = plugin.raw_state
        loaded = snapshot(plugin)
        mismatches = [k for k, v in expected.values.items()
                      if k not in loaded.values or abs(loaded.values[k] - v) > 0.0002]
        assert not mismatches, (label, mismatches)
        assert loaded.name == expected.name, (label, loaded.name, expected.name)
        audio = plugin([(msg, t) for t, msg in events],
                       duration=perf["samples"]/48000, sample_rate=48000, buffer_size=512,
                       reset=True)
        peak = float(np.max(np.abs(audio)))
        assert audio.shape == (2, perf["samples"]) and np.isfinite(audio).all()
        assert 1e-7 < peak < 1.0, (label, peak)
        wav = OUT / f"{label}.wav"
        with AudioFile(str(wav), "w", 48000, 2, bit_depth=24) as out:
            out.write(audio)
        report[label] = {"vstpreset_sha256": digest(path.read_bytes()),
                         "wav_sha256": digest(wav.read_bytes()), "peak": peak,
                         "direct_file_loader": "pedalboard.VST3Plugin.load_preset",
                         "checked_control_count": len(expected.values),
                         "mismatched_controls": mismatches, "render_count": 1,
                         "render_and_verify_seconds": time.perf_counter()-clock}
    blind_comparison(OUT, OUT / "reference.wav", OUT / "A.wav", OUT / "B.wav", secrets.randbits(64))
    (OUT / "reload.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
