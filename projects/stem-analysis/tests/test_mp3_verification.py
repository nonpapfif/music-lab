import hashlib
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

from stem_separation.separation_orchestrator import make_mp3, valid_mp3

RATE = 44100
PADDED_FRAMES = 1153


def stereo(frames: int) -> np.ndarray:
    t = np.arange(frames)
    return np.column_stack(
        (
            0.28 * np.sin(0.09 * t) + 0.14 * np.cos(0.21 * t),
            0.36 * np.cos(0.039 * t) + 0.08 * np.sin(0.64 * t),
        )
    )


@pytest.fixture
def decoded_mp3(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    audio = MagicMock(format="MP3", channels=2, samplerate=RATE)
    audio.__enter__.return_value = audio
    monkeypatch.setattr(sf, "SoundFile", MagicMock(return_value=audio))
    return audio


@pytest.mark.parametrize(("rate", "frame_size"), [(32000, 1152), (24000, 576)])
@pytest.mark.parametrize(
    ("remainder", "padding"), [(0, 0), (1, 46), (2, 45), (44, 3), (45, 2), (46, 1), (47, 0)]
)
def test_valid_mp3_decoded_length(
    tmp_path: Path, decoded_mp3: MagicMock, rate: int, frame_size: int, remainder: int, padding: int
) -> None:
    frames = 3 * frame_size + remainder
    decoded_mp3.samplerate = rate
    info = SimpleNamespace(frames=frames, samplerate=rate, channels=2)
    accepted = {-2, -1, 0, 1, 2, padding}
    offsets = {-3, 3, 46, padding - 1, padding + 1} | accepted

    for extra in sorted(offsets):
        decoded_mp3.blocks.reset_mock()
        decoded_mp3.blocks.return_value = iter((range(frames - 100), range(100 + extra)))
        assert valid_mp3(tmp_path / "stem.mp3", info) is (extra in accepted), extra
        decoded_mp3.blocks.assert_called_once_with(blocksize=441000)


def test_valid_mp3_rejects_mpeg2_padding_at_mpeg1_rate(
    tmp_path: Path, decoded_mp3: MagicMock
) -> None:
    frames = 3 * 576 + 1
    decoded_mp3.samplerate = 32000
    decoded_mp3.blocks.return_value = iter((range(frames + 46),))
    info = SimpleNamespace(frames=frames, samplerate=32000, channels=2)

    assert not valid_mp3(tmp_path / "stem.mp3", info)


def test_valid_mp3_rejects_zero_decoded_frames(tmp_path: Path, decoded_mp3: MagicMock) -> None:
    decoded_mp3.blocks.return_value = iter(())
    info = SimpleNamespace(frames=1, samplerate=RATE, channels=2)

    assert not valid_mp3(tmp_path / "stem.mp3", info)


def test_make_mp3_keeps_alignment_at_lame_padding_boundary(tmp_path: Path) -> None:
    source = tmp_path / "source.flac"
    audio = stereo(PADDED_FRAMES)
    sf.write(source, audio, RATE, subtype="PCM_24")

    path = make_mp3(source)
    decoded, _ = sf.read(path, always_2d=True)
    assert len(decoded) - PADDED_FRAMES in {-2, -1, 0, 1, 2, 46}
    lags = range(-64, 65)
    for beginning, end in ((64, 400), (PADDED_FRAMES - 400, PADDED_FRAMES - 66)):
        scores = [
            np.sum((audio[beginning:end] - decoded[beginning + lag : end + lag]) ** 2)
            for lag in lags
        ]
        assert lags[int(np.argmin(scores))] == 0


@pytest.mark.parametrize(
    ("kind", "frames", "channels"),
    [
        ("noise", 10000, 2),
        ("silence", 1153, 2),
        ("short", 1, 2),
        ("quiet", 1153, 2),
        ("mono", 1153, 1),
    ],
)
def test_make_mp3_accepts_encodable_stems(
    tmp_path: Path, kind: str, frames: int, channels: int
) -> None:
    source = tmp_path / "source.flac"
    audio = stereo(frames)[:, :channels]
    if kind == "noise":
        audio = np.random.default_rng(5).uniform(-0.95, 0.95, (frames, channels))
    elif kind == "silence":
        audio.fill(0)
    elif kind == "quiet":
        audio *= 1e-5
    sf.write(source, audio, RATE, subtype="PCM_24")

    assert make_mp3(source).is_file()


def test_valid_mp3_rejects_bad_format_dimensions_path_and_hash(tmp_path: Path) -> None:
    source = tmp_path / "source.flac"
    sf.write(source, stereo(10000), RATE, subtype="PCM_24")
    path = make_mp3(source)
    info = sf.info(source)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    undecodable = tmp_path / "undecodable.mp3"
    undecodable.write_bytes(b"not audio")
    symlink = tmp_path / "symlink.mp3"
    symlink.symlink_to(path)

    assert valid_mp3(path, info, digest)
    assert not valid_mp3(path, info, "0" * 64)
    assert not valid_mp3(symlink, info, digest)
    assert not valid_mp3(undecodable, info)
    assert not valid_mp3(source, info)
    assert not valid_mp3(path, SimpleNamespace(frames=info.frames, channels=1, samplerate=RATE))
    assert not valid_mp3(path, SimpleNamespace(frames=info.frames, channels=2, samplerate=48000))


def test_failed_mp3_verification_preserves_existing_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.flac"
    sf.write(source, stereo(10000), RATE, subtype="PCM_24")
    path = make_mp3(source)
    existing = path.read_bytes()

    def write_unreadable_output(command: list[str], *, check: bool) -> None:
        assert check
        Path(command[-1]).write_bytes(b"not audio")

    monkeypatch.setattr(subprocess, "run", write_unreadable_output)
    with pytest.raises(RuntimeError, match="MP3 conversion failed verification"):
        make_mp3(source, force=True)

    assert path.read_bytes() == existing
    assert list(tmp_path.glob("*.mp3")) == [path]
