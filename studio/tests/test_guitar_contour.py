import numpy as np

from acoustic.features import RATE
from acoustic.guitar_contour import HOP, contour


def test_tone_clock_and_octave() -> None:
    t = np.arange(RATE) / RATE
    phase = 2 * np.pi * 440 * 2 ** ((76 - 69) / 12) * t
    x = (0.6 * np.sin(phase) + np.sin(2 * phase)) * 0.1
    c = contour(x)
    assert np.allclose(np.diff(c.times), HOP / RATE)
    assert np.nanmedian(abs(c.pitch[10:-10] - 76)) < 0.12
    other = contour(x)
    np.testing.assert_array_equal(c.pitch, other.pitch)


def test_glide_and_vibrato() -> None:
    t = np.arange(RATE * 2) / RATE
    pitch = 60 + np.minimum(t * 2, 2) + 0.2 * np.sin(2 * np.pi * 5 * t)
    phase = 2 * np.pi * np.cumsum(440 * 2 ** ((pitch - 69) / 12)) / RATE
    c = contour(0.1 * np.sin(phase))
    truth = np.interp(c.times, t, pitch)
    assert np.nanmedian(abs(c.pitch[10:-10] - truth[10:-10])) < 0.12


def test_silence() -> None:
    c = contour(np.zeros(RATE))
    assert np.isnan(c.pitch).all()
    assert not c.periodicity.any()
