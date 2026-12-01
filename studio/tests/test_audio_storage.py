from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from stem_separation.audio_storage import verify_flac


@pytest.mark.parametrize(
    ("subtype", "sample", "gain"),
    [("PCM_24", 0.25 + 2**-23, 1), ("FLOAT", 0.25 + 2**-24, 1), ("FLOAT", 0.5, 0.5)],
)
def test_flac_verification_accepts_rounding_and_recorded_gain(
    tmp_path: Path, subtype: str, sample: float, gain: float
) -> None:
    raw, flac = tmp_path / "guitar.wav", tmp_path / "guitar.flac"
    sf.write(raw, np.full((32, 2), sample), 44100, subtype=subtype)
    sf.write(flac, np.full((32, 2), 0.25), 44100, subtype="PCM_16")
    assert verify_flac(raw, flac, gain)["status"] == "passed"
