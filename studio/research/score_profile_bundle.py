"""Score an actual live-profile stem bundle using retained component renders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from research.separation_benchmark import DEFAULT, MEGA, Audio, dump, evaluate, read_audio
from stem_separation.runtime import file_sha256


def delivery_gain(data: Audio) -> float:
    peak = float(np.max(np.abs(data)))
    return min(1.0, 0.98 / peak) if peak else 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--recording", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mono-evaluation", action="store_true")
    args = parser.parse_args()
    recording = json.loads((args.recording / "manifest.json").read_text())
    result = json.loads((args.bundle / "manifest.json").read_text())
    source = args.recording / recording["audio"]["path"]
    if file_sha256(source) != result["source_audio_sha256"]:
        raise ValueError("Stem bundle does not use this prepared recording")
    frames = sf.info(source).frames
    gain = 10 ** (float(recording["source"]["gain_db"]) / 20)
    mix = read_audio(args.references / "mixture.wav", frames)
    prepared = read_audio(source, frames)
    error = float(np.max(np.abs(prepared - mix * gain)))
    if error > 2e-5:
        raise ValueError(f"Prepared mix does not match scaled reference clock: {error}")
    scores: dict[str, dict[str, dict[str, Any]]] = {}
    identity = {}
    for name in ("guitar", "piano", "keys"):
        if name not in result["stems"]:
            continue
        route = result["model"]["routes"].get(name)
        if route == "mega":
            continue
        if route not in (
            "sw",
            "sw-delivery-gain-and-mega-equal-average",
            "sw-piano-delivery-gain-and-mega-keys-equal-average",
        ):
            raise ValueError(f"Unexpected profile route: {route}")
        ref = read_audio(args.references / f"{name}.wav", frames) * gain
        if not np.any(ref):
            continue
        sw_name = "piano" if name == "keys" else name
        left = read_audio(
            args.bundle / "local-worker/bs-roformer-sw-fixed-installed" / f"{sw_name}.wav", frames
        )
        baseline = left * delivery_gain(left)
        estimate = read_audio(args.bundle / result["stems"][name]["path"], frames)
        candidates = [(DEFAULT, baseline), ("live-video-ensemble", estimate)]
        if route == "sw":
            expected = baseline
        else:
            right = read_audio(args.bundle / "local-worker/mvsep-mega-53" / f"{name}.wav", frames)
            expected = (baseline + right) / 2 * result["stems"][name]["listening_gain"]
            candidates.append((MEGA, right * delivery_gain(right)))
        identity[name] = float(np.max(np.abs(expected - estimate)))
        if identity[name] > 2e-6:
            raise ValueError(f"Published profile does not match its retained components: {name}")
        mono = args.mono_evaluation
        for method, data in candidates:
            ref_eval = ref.mean(axis=1, keepdims=True) if mono else ref
            estimate_eval = data.mean(axis=1, keepdims=True) if mono else data
            scores.setdefault(method, {}).update(
                evaluate({name: ref_eval}, {name: estimate_eval}, sdr_only=True)
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump(
        args.output,
        {
            "reference_available": True,
            "recording_sha256": file_sha256(source),
            "prepared_mix_max_abs_error": error,
            "prepared_gain_db": recording["source"]["gain_db"],
            "profile_sample_max_abs_error": identity,
            "scores": scores,
            "note": "SW and Mega comparison reconstructs normal delivery headroom from retained raw "
            "components; profile is the actual published FLAC.",
        },
    )


if __name__ == "__main__":
    main()
