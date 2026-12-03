"""Compare fixed live-mixture preprocessing and overlap trials."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from research.separation_benchmark import (
    DEFAULT,
    RATE,
    Audio,
    dump,
    evaluate,
    read_audio,
    render_default,
    render_worker,
)
from stem_separation.registry import PACKAGED_REGISTRY, read_models
from stem_separation.runtime import assets_root


def spectral_subtraction(data: Audio) -> Audio:
    """Fixed noise estimate: quietest 10% of STFT frames, with a 25% mask floor."""
    output = np.empty_like(data)
    for channel in range(data.shape[1]):
        _, _, spectrum = signal.stft(
            data[:, channel], fs=RATE, nperseg=2048, noverlap=1536, boundary="zeros"
        )
        power = np.abs(spectrum) ** 2
        quiet = np.argsort(power.sum(axis=0))[: max(1, power.shape[1] // 10)]
        noise = np.median(power[:, quiet], axis=1, keepdims=True)
        mask = np.sqrt(np.maximum(0.25**2, 1 - noise / np.maximum(power, 1e-20)))
        _, restored = signal.istft(spectrum * mask, fs=RATE, nperseg=2048, noverlap=1536)
        output[:, channel] = restored[: len(data)]
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument(
        "--trial", action="append", choices=("denoise", "overlap4", "vocal-subtract"), required=True
    )
    parser.add_argument("--mono-evaluation", action="store_true")
    args = parser.parse_args()
    model = next(
        m for m in read_models(PACKAGED_REGISTRY) if m["id"] == "bs-roformer-sw-fixed-installed"
    )
    source = args.track / "mixture.wav"
    frames = sf.info(source).frames
    mix = read_audio(source, frames)
    python = assets_root() / "environments/msst/bin/python"
    base_paths = render_default(source, args.baseline / DEFAULT, python, model)
    args.output.mkdir(parents=True, exist_ok=True)
    references = {
        name: read_audio(args.track / f"{name}.wav", frames, args.mono_evaluation)
        for name in ("guitar", "piano", "other")
        if (args.track / f"{name}.wav").exists()
    }

    def score(paths: dict[str, Path], name: str) -> None:
        results = {}
        for stem, ref in references.items():
            if np.any(ref):
                estimate = read_audio(paths[stem], frames, args.mono_evaluation)
                results.update(evaluate({stem: ref}, {stem: estimate}, sdr_only=True))
        dump(args.output / f"metrics-{name}.json", {"method": name, "scores": results})

    score(base_paths, DEFAULT)
    for trial in args.trial:
        output = args.output / trial
        output.mkdir(exist_ok=True)
        trial_model = copy.deepcopy(model)
        trial_source = source
        if trial == "overlap4":
            cfg = Path(model["config"])
            text = cfg.read_text()
            if text.count("num_overlap: 2") != 1:
                raise ValueError("Unexpected baseline overlap setting")
            replacement = output / "overlap4.yaml"
            replacement.write_text(text.replace("num_overlap: 2", "num_overlap: 4"))
            trial_model["config"] = str(replacement)
            for asset in trial_model["assets"]:
                if asset["path"] == str(cfg):
                    asset["path"] = str(replacement)
        else:
            preprocessed = (
                spectral_subtraction(mix)
                if trial == "denoise"
                else mix - read_audio(base_paths["vocals"], frames)
            )
            trial_source = output / "preprocessed.wav"
            sf.write(trial_source, preprocessed, RATE, subtype="FLOAT")
        paths = render_worker(
            trial_source, output / "worker", python, trial_model, list(references)
        )
        score(paths, trial)


if __name__ == "__main__":
    main()
