"""Reuse the production worker with cached model loading and swept note biases."""

from __future__ import annotations

import importlib
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from musiccopy.runtime import assets_root
from musiccopy.transcription.audio_worker import transcribe


class Runner:
    def __init__(self) -> None:
        sys.path.insert(0, str(assets_root() / "vendor/tsumugi"))
        self.infer: Any = importlib.import_module("instrument_agnostic_amt.amt.cli.infer")
        self.loader = self.infer._load_model_and_settings
        self.cache: dict[Path, Any] = {}

    def run(self, source: Path, part: str, target: Path, bias: float) -> list[dict[str, Any]]:
        # Separate paths per bias are required because the production receipt has
        # no bias field. Each call otherwise uses the unmodified Music Copy worker.
        def load(checkpoint_path: Path, **kwargs: Any) -> Any:
            if checkpoint_path not in self.cache:
                self.cache[checkpoint_path] = self.loader(checkpoint_path, **kwargs)
            model, cfg, settings = self.cache[checkpoint_path]
            return model, cfg, replace(settings, note_bias=bias)

        import json

        self.infer._load_model_and_settings = load
        try:
            transcribe(source, target, part)
        finally:
            self.infer._load_model_and_settings = self.loader
        return [
            {"start": n["start_seconds"], "end": n["end_seconds"], "pitch": n["pitch"]}
            for n in json.loads(target.read_text())["notes"]
            if n["end_seconds"] > n["start_seconds"]
        ]
