import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from stem_separation import cleanup_verified_wavs
from stem_separation.audio_storage import verify_flac


@pytest.mark.parametrize(
    ("subtype", "sample", "gain"),
    [("PCM_24", 0.25 + 2**-23, 1), ("FLOAT", 0.25 + 2**-24, 1), ("FLOAT", 0.5, 0.5)],
)
def test_cleanup_requires_the_original_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtype: str, sample: float, gain: float
) -> None:
    run = tmp_path / "runs"
    run.mkdir()
    raw, exact = run / "guitar.wav", run / "drums.wav"
    for wav, value in [(raw, sample), (exact, 0.25)]:
        sf.write(wav, np.full((32, 2), value), 44100, subtype=subtype)
        sf.write(wav.with_suffix(".flac"), np.full((32, 2), 0.25), 44100, subtype="PCM_16")
    before = raw.read_bytes()
    assert verify_flac(raw, raw.with_suffix(".flac"), gain)["status"] == "passed"
    (run / "workflow.json").write_text(
        json.dumps(
            {
                "jobs": {
                    "complete": {
                        "status": "complete",
                        "outputs": [{"raw": str(raw), "listening_gain": gain}],
                    }
                }
            }
        )
    )
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"work_dir": str(run), "local_jobs": []}))
    monkeypatch.setenv("STEM_ANALYSIS_ASSETS_ROOT", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["cleanup_verified_wavs", "--plan", str(plan)])

    cleanup_verified_wavs.main()

    report = json.loads((run / "audio-storage-cleanup/report.json").read_text())
    assert report["counts"] == {"retained_validation_failed": 1, "deleted": 1}
    assert raw.read_bytes() == before
    assert not exact.exists()
    assert exact.with_suffix(".flac").is_file()
