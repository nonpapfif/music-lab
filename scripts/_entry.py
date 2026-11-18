"""Support existing direct script paths while keeping implementations in packages."""

import runpy
import sys
from importlib import import_module
from pathlib import Path

COMMANDS = {
    "audio_storage": "separation.audio_storage",
    "audio_worker": "transcription.audio_worker",
    "check_keyboard_staff": "verification.check_keyboard_staff",
    "check_real_score": "verification.check_real_score",
    "check_tablature_export": "verification.check_tablature_export",
    "cleanup_verified_wavs": "separation.cleanup_verified_wavs",
    "download_separation_models": "separation.download_separation_models",
    "local_separate": "separation.local_separate",
    "mvsep_batch": "separation.mvsep_batch",
    "prepare_score_pilot": "verification.prepare_score_pilot",
    "score_pilot_candidate": "verification.score_pilot_candidate",
    "separation_model_worker": "separation.separation_model_worker",
    "separation_orchestrator": "separation.separation_orchestrator",
    "setup_separation_environments": "separation.setup_separation_environments",
    "test_supervisor": "verification.supervisor",
    "transcribe_tabcnn": "transcription.transcribe_tabcnn",
}

if Path(__file__).stem in COMMANDS:
    module = f"musiccopy.{COMMANDS[Path(__file__).stem]}"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if __name__ == "__main__":
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    else:
        sys.modules[__name__] = import_module(module)
