import numpy as np
import pytest

from research.guitar_sep_wiener import grid, istft, select, stft, wiener_guitar

RATE = 44100


def tones() -> tuple[np.ndarray, np.ndarray]:
    time = np.arange(RATE) / RATE
    guitar = 0.3 * np.sin(2 * np.pi * 440 * time)
    rest = 0.3 * np.sin(2 * np.pi * 3000 * time)
    return np.stack([guitar, 0.5 * guitar], 1), np.stack([rest, rest], 1)


def test_stft_round_trip_is_exact() -> None:
    data = np.random.default_rng(0).normal(size=(10000, 2))
    assert np.allclose(istft(stft(data, 2048), 2048, len(data)), data, atol=1e-9)


def test_perfect_estimate_recovers_guitar_and_stays_mixture_consistent() -> None:
    guitar, rest = tones()
    mixture = guitar + rest
    noisy = guitar + 0.05 * rest
    result = wiener_guitar(mixture, [guitar, noisy], [0.5, 0.5], n_fft=2048, iterations=1)
    middle = slice(4096, -4096)
    assert np.max(np.abs(result[middle] - guitar[middle])) < 0.01
    remainder = wiener_guitar(mixture, [rest], [1.0], n_fft=2048)
    assert np.allclose(result + remainder, mixture, atol=0.02)


def test_level_match_uses_weighted_waveform_rms() -> None:
    guitar, rest = tones()
    estimate = 0.5 * guitar
    result = wiener_guitar(guitar + rest, [estimate], [1.0], n_fft=2048, level="match")
    assert np.isclose(np.sqrt(np.mean(result**2)), np.sqrt(np.mean(estimate**2)))


def test_invalid_weights_are_rejected() -> None:
    guitar, rest = tones()
    with pytest.raises(ValueError):
        wiener_guitar(guitar + rest, [guitar], [0.5])


def test_grid_is_small_and_unique() -> None:
    settings = grid()
    assert len(settings) < 50
    assert len({item["id"] for item in settings}) == len(settings)


def test_select_requires_both_means_non_negative() -> None:
    def entry(sdr: float, si: float) -> dict[str, object]:
        means = {"sdr": sdr, "si_sdr": si, "mean_sdr_si": (sdr + si) / 2}
        return {
            "setting": {},
            "summary": {key: {"mean_delta_db": value} for key, value in means.items()},
        }

    results = {"a": entry(-0.1, 3.0), "b": entry(0.1, 0.5), "c": entry(0.2, 0.2)}
    assert select(results)["selected"] == "b"
    assert select({"a": entry(-0.1, 3.0)})["selected"] is None
