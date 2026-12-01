import hashlib
import subprocess
from pathlib import Path

import imageio_ffmpeg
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


def encode(source: Path, target: Path) -> None:
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-c:a",
            "libmp3lame",
            "-b:a",
            "320k",
            str(target),
        ],
        check=True,
    )


def test_make_mp3_accepts_lame_end_padding(tmp_path: Path) -> None:
    source = tmp_path / "source.flac"
    audio = stereo(PADDED_FRAMES)
    sf.write(source, audio, RATE, subtype="PCM_24")

    path = make_mp3(source)
    decoded, _ = sf.read(path, always_2d=True)
    assert len(decoded) == PADDED_FRAMES + 46
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert valid_mp3(path, sf.info(source), digest)
    assert not valid_mp3(path, sf.info(source), "0" * 64)
    for beginning, end in ((2, 400), (PADDED_FRAMES - 400, PADDED_FRAMES - 2)):
        scores = [
            np.sum((audio[beginning:end] - decoded[beginning + lag : end + lag]) ** 2)
            for lag in range(-2, 3)
        ]
        assert int(np.argmin(scores)) == 2


@pytest.mark.parametrize(
    ("frames", "level"),
    [(1, 1.0), (1, 0.0), (5, 1e-5), (1153, 0.0), (1153, 1e-5), (1153, 2e-7), (10000, 1.0)],
)
def test_make_mp3_accepts_short_quiet_and_silent_stems(
    tmp_path: Path, frames: int, level: float
) -> None:
    source = tmp_path / "source.flac"
    sf.write(source, stereo(frames) * level, RATE, subtype="PCM_24")

    assert make_mp3(source).is_file()


@pytest.mark.parametrize(
    ("change", "frames"),
    [
        ("early", 10000),
        ("late", 10000),
        ("late", 5),
        ("late_constant", 10000),
        ("early", PADDED_FRAMES),
        ("late", PADDED_FRAMES),
        ("cut", 10000),
        ("cut_with_same_decoded_length", PADDED_FRAMES + 1),
        ("replaced", 10000),
        ("extra_audio", PADDED_FRAMES),
        ("wrong_rate", 10000),
        ("wrong_channel_count", 10000),
        ("swapped_channels", 10000),
        ("undecodable", 10000),
    ],
)
def test_rejects_mp3_that_does_not_match_source(tmp_path: Path, change: str, frames: int) -> None:
    original = np.full((frames, 2), 0.25) if change == "late_constant" else stereo(frames)
    source = tmp_path / "source.flac"
    alternate = tmp_path / "alternate.flac"
    path = tmp_path / "alternate.mp3"
    sf.write(source, original, RATE, subtype="PCM_24")
    rate = RATE
    audio = original
    match change:
        case "early":
            audio = np.concatenate((original[1:], np.zeros((1, 2))))
        case "late" | "late_constant":
            audio = np.concatenate((np.zeros((1, 2)), original[:-1]))
        case "cut":
            audio = original[:-32]
        case "cut_with_same_decoded_length":
            audio = original[:-1]
        case "replaced":
            audio = 0.4 * np.sin(np.arange(frames)[:, None] * [0.31, 0.47])
        case "extra_audio":
            audio = stereo(frames + 46)
        case "wrong_rate":
            rate = 48000
        case "wrong_channel_count":
            audio = original[:, :1]
        case "swapped_channels":
            audio = original[:, ::-1]
    if change == "undecodable":
        path.write_bytes(b"not audio")
    else:
        sf.write(alternate, audio, rate, subtype="PCM_24")
        encode(alternate, path)
    if change in {"cut_with_same_decoded_length", "extra_audio"}:
        assert sf.info(path).frames == PADDED_FRAMES + 46

    assert not valid_mp3(path, sf.info(source))


def test_accepts_transients_across_block_boundaries(tmp_path: Path) -> None:
    source = tmp_path / "source.flac"
    audio = np.zeros((131100, 2))
    audio[65536] = [0.5, -0.75]
    sf.write(source, audio, RATE, subtype="PCM_24")

    assert make_mp3(source).is_file()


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
