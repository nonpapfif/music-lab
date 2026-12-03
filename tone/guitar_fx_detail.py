"""Targeted delay, modulation and nonlinear-spectrum measurements for guitar FX."""

from __future__ import annotations

from typing import Any

import numpy as np

from guitar_fx import SR, Audio

DELAY_FEATURES = 248
MOD_TRACKS = 20
MOD_TRACK_WIDTH = 11


def _peak(curve: np.ndarray, lo: int, hi: int) -> int:
    return lo + int(np.argmax(curve[lo:hi]))


def _lag_profile(curve: np.ndarray, lag: int) -> list[float]:
    # Local peak prominence is less sensitive to sustained pitched notes.
    radius = max(round(.004*SR), 1)
    side = curve[max(0, lag-radius):lag+radius+1]
    base = float(np.median(side))
    return [
        lag*1000/SR, float(curve[lag]), float(curve[lag]-base),
        float(curve[2*lag]), float(curve[3*lag]),
        float(curve[2*lag]/max(abs(curve[lag]), .001)),
    ]


def delay_features(audio: Audio) -> tuple[list[float], dict[str, float]]:
    """Whitened correlation and cepstrum, with competing lag/multiple evidence."""
    # Pad short clips so that 3x the largest candidate lag is defined.
    n = max(audio.shape[1], 4*SR)
    size = 1 << (2*n-1).bit_length()
    signal = np.diff(audio, axis=1)
    spectrum = np.abs(np.fft.rfft(signal, size, axis=1))**2
    weight = np.maximum(spectrum.mean(axis=1, keepdims=True), 1e-12)
    normalized = spectrum/weight
    # Fractional whitening suppresses musical harmonics without discarding all energy.
    curves = []
    for exponent in (1., .5, .15):
        corr = np.fft.irfft(np.maximum(normalized, 1e-12)**exponent, axis=1)
        corr /= np.maximum(corr[:, :1], 1e-12)
        curves.append(corr.mean(axis=0))
    cep = np.fft.irfft(np.log(np.maximum(normalized, 1e-7)), axis=1).mean(axis=0)
    cep /= max(float(np.linalg.norm(cep[1:SR])), 1e-12)
    curves.append(cep)
    lo, hi = round(.070*SR), round(1.*SR)
    vector: list[float] = []
    peaks = []
    for curve in curves:
        # Penalize nearby pitch-cycle repetition using the local broad background.
        # Keep raw maxima as well, for short percussive notes.
        width = round(.003*SR)
        smooth = np.convolve(curve[:4*SR], np.ones(2*width+1)/(2*width+1), mode="same")
        prominence = curve[:4*SR]-smooth
        # The self echo at 2T and 3T favors the fundamental over its multiples.
        lag_grid = np.arange(lo, hi)
        comb = prominence[lag_grid] + .35*prominence[2*lag_grid] + .15*prominence[3*lag_grid]
        lag = int(lag_grid[np.argmax(comb)])
        raw = _peak(curve, lo, hi)
        peaks.append(lag)
        vector.extend(_lag_profile(curve, lag))
        vector.extend(_lag_profile(curve, raw))
        for lower, upper in ((70, 160), (160, 320), (320, 500), (500, 700), (700, 1000)):
            i = _peak(prominence, round(lower*SR/1000), round(upper*SR/1000))
            vector.extend(_lag_profile(curve, i))
    # Evaluate each lag across the other types of whitening.
    for lag in peaks:
        for curve in curves:
            vector.extend(_lag_profile(curve, lag)[1:])
    # The fully whitened peak and its amplitude ratios give a direct candidate.
    # For a geometric impulse train convolved with a white input, R(2T)/R(T)=feedback.
    lag = peaks[2]
    corr = curves[0]
    feedback = float(np.clip(corr[2*lag]/max(abs(corr[lag]), .001), 0., .95))
    # Invert the ideal linear, wet/dry autocorrelation by a one-dimensional search.
    mixes = np.linspace(0, 1, 101)
    den = (1-mixes)**2 + mixes**2/(1-feedback**2)
    first = ((1-mixes)*mixes + mixes**2*feedback/(1-feedback**2))/den
    mix = float(mixes[np.argmin(abs(first-corr[lag]))])
    return vector, {"detail_echo_ms": lag*1000/SR, "detail_echo_feedback": feedback,
                    "detail_echo_mix": mix, "detail_echo_peak": float(curves[2][lag])}


def _active_stft(audio: Audio, n: int, hop: int) -> tuple[Audio, np.ndarray, np.ndarray]:
    """Keep fitted framing, but recover support when a sparse tail misses every frame."""
    x = audio.mean(axis=0)
    if float(np.mean(x**2)) < float(np.mean(audio**2))*.01:
        x = audio[0]

    def transform(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        stft = np.fft.rfft(
            np.lib.stride_tricks.sliding_window_view(signal, n)[::hop]*np.hanning(n))
        total = (np.abs(stft)**2).sum(axis=1)
        return stft, total > max(float(total.max())*.001, 1e-12)

    stft, active = transform(x)
    if not active.any():
        # Include the sparse onset in the interior of a Hann window, not at its zero edge.
        audio = np.pad(audio, ((0, 0), (0, n)))
        stft, active = transform(np.pad(x, (0, n)))
    if not active.any():
        raise ValueError("No active detailed audio frames")
    return audio, stft, active


def spectral_features(audio: Audio) -> tuple[list[float], dict[str, float]]:
    """Modulation spectra of timbre, periodicity, level and harmonic structure."""
    n, hop = 2048, 240
    _, stft, active = _active_stft(audio, n, hop)
    power = np.abs(stft)**2
    total = power.sum(axis=1)
    log_total = np.log(np.maximum(total, float(total.max())*1e-7))
    relative = power/np.maximum(total[:, None], 1e-12)
    freqs = np.fft.rfftfreq(n, 1/SR)
    centroid = relative@freqs
    flatness = np.exp(np.mean(np.log(np.maximum(relative, 1e-12)), axis=1))*relative.shape[1]
    # Per-frame fundamental estimate from normalized autocorrelation of the waveform.
    ac = np.fft.irfft(power, n, axis=1)
    ac /= np.maximum(ac[:, :1], 1e-12)
    min_lag, max_lag = round(SR/800), round(SR/55)
    peak = ac[:, min_lag:max_lag].max(axis=1)
    # The shortest sufficiently strong peak avoids octave multiples.
    loc = ((ac[:, min_lag:max_lag] >= .9*peak[:, None])
           & (ac[:, min_lag:max_lag] >= np.roll(ac, 1, axis=1)[:, min_lag:max_lag])
           & (ac[:, min_lag:max_lag] >= np.roll(ac, -1, axis=1)[:, min_lag:max_lag]))
    lag = np.where(loc.any(axis=1), loc.argmax(axis=1), ac[:, min_lag:max_lag].argmax(axis=1))
    fundamental = SR/(lag+min_lag)
    harmonic = np.rint(freqs[None, :]/fundamental[:, None])
    distance = abs(freqs[None, :] - harmonic*fundamental[:, None])
    # Relative upper harmonic energy and inharmonic energy are distortion cues;
    # input pickup and cabinet response remain confounders.
    harmonic_mask = distance <= 1.5*SR/n
    tracks = [
        log_total, np.log(np.maximum(centroid, 1)), np.log(np.maximum(flatness, 1e-10)),
        peak, np.log(fundamental),
    ]
    for lo, hi in ((1, 2), (2, 3), (3, 5), (5, 9), (9, 17), (17, 1000)):
        h = (relative*harmonic_mask*(harmonic >= lo)*(harmonic < hi)).sum(axis=1)
        tracks.append(np.log(np.maximum(h, 1e-10)))
    tracks.append(np.log(np.maximum((relative*~harmonic_mask).sum(axis=1), 1e-10)))
    for low, high in ((60, 140), (140, 300), (300, 600), (600, 1200), (1200, 2400),
                      (2400, 4800), (4800, 9600), (9600, 12001)):
        v = relative[:, (freqs >= low) & (freqs < high)].sum(axis=1)
        tracks.append(np.log(np.maximum(v, 1e-10)))
    vector: list[float] = []
    # Notch out slow note decay with local trend removal; interpolate inactive frames.
    grid = np.arange(len(total))
    spectra = []
    for track in tracks:
        clean = track[active]
        vector.extend(float(v) for v in np.quantile(clean, [.1, .5, .9]))
        signal = np.interp(grid, grid[active], clean)
        # A linear trend is removed before zero-padding for sub-bin rate interpolation.
        centered = grid - grid.mean()
        signal = signal - signal.mean() - centered*(centered@signal)/max(centered@centered, 1.)
        p = np.abs(np.fft.rfft(signal*np.hanning(len(signal)), 2048))**2
        rates = np.fft.rfftfreq(2048, hop/SR)
        mask = (rates >= .3) & (rates <= 10)
        p = p[mask]
        rates = rates[mask]
        p /= max(float(p.sum()), 1e-12)
        spectra.append(p)
        vector.extend([float(rates[p.argmax()]), float(p.max())])
        for low_rate, high_rate in ((.3, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 10.1)):
            vector.append(float(p[(rates >= low_rate) & (rates < high_rate)].sum()))
    strongest = np.asarray(spectra)
    for group in (strongest[:1], strongest[1:5], strongest[5:], strongest):
        pooled = group.mean(axis=0)
        vector.extend([float(rates[pooled.argmax()]), float(pooled.max())])
    pooled = strongest.mean(axis=0)
    return vector, {"detail_mod_rate_hz": float(rates[pooled.argmax()]),
                    "detail_mod_peak": float(pooled.max()),
                    "detail_upper_harmonic_ratio": float(np.median(
                        (relative*harmonic_mask*(harmonic >= 3)).sum(axis=1)[active]))}


def detail_features(audio: Audio) -> tuple[list[float], dict[str, float]]:
    delay, measured = delay_features(audio)
    spectral, other = spectral_features(audio)
    return delay+spectral, measured | other


def parameter_candidates(name: str, extra: list[float], baseline: float
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Represent physically suggested lags/rates and a v2 fallback for ranking."""
    if name == "delay_ms":
        profiles = np.asarray(extra[:168]).reshape(28, 6)
        lag = profiles[:, 0]
        evidence = profiles[:, 1:]
        group = np.repeat(np.arange(4), 7)
        slot = np.tile(np.arange(7), 4)
        tol = 8.
    elif name == "mod_rate_hz":
        pooled_start = DELAY_FEATURES+MOD_TRACKS*MOD_TRACK_WIDTH
        indices = [DELAY_FEATURES+MOD_TRACK_WIDTH*i+3 for i in range(MOD_TRACKS)]
        indices += [pooled_start+2*i for i in range(4)]
        profiles = np.asarray([[extra[i], extra[i+1]] for i in indices])
        lag = profiles[:, 0]
        evidence = profiles[:, 1:]
        group = np.asarray([0]+[1]*4+[2]*7+[3]*8+[0, 1, 2, 4])
        slot = np.zeros(len(lag), dtype=int)
        tol = .25
    else:
        raise ValueError(f"Unsupported parameter candidate: {name}")
    # Candidate agreement across independent representations; near-identical
    # candidates can corroborate a lag but repeated slots are not separate samples.
    agree = np.abs(lag[:, None]-lag[None, :]) <= tol
    group_agreement = np.stack([np.any(agree[:, group == i], axis=1)
                               for i in range(int(group.max())+1)], axis=1)
    nearest = abs(lag-baseline)
    x = np.c_[lag, evidence, group_agreement, np.eye(int(group.max())+1)[group],
              np.eye(int(slot.max())+1)[slot], nearest]
    # A learned confidence score can fall back to the prior estimate rather than
    # forcing an acoustic peak when no stable delay or modulation cycle is present.
    return lag, x


def rank_parameter(name: str, extra: list[float], baseline: float,
                   head: dict[str, Any]) -> float:
    values, features = parameter_candidates(name, extra, baseline)
    normalized = np.clip((features-head["mean"])/head["scale"], -8, 8)
    score = np.c_[np.ones(len(features)), normalized]@np.asarray(head["weights"])
    best = int(score.argmax())
    return float(values[best]) if score[best] >= head["threshold"] else baseline


def evaluate_detail(vector: list[float], extra: list[float], measurements: dict[str, Any],
                    original: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    """Evaluate optional fitted heads without changing legacy predictions."""
    if model["version"] != 1:
        raise ValueError("Unsupported guitar FX detail model")
    result = dict(original)
    x = np.asarray(vector+extra)
    if len(x) != len(model["mean"]):
        raise ValueError("Incompatible guitar FX detail features")
    z = np.clip((x-model["mean"])/model["scale"], -8, 8)
    distances: dict[tuple[int, ...], np.ndarray] = {}
    kernels: dict[tuple[tuple[int, ...], float], np.ndarray] = {}
    for name, head in model["heads"].items():
        method = head["method"]
        if method == "direct":
            value = measurements[head["key"]]
        elif method == "constant":
            value = head["value"]
        elif method == "rank":
            value = rank_parameter(name, extra, float(original[name]), head)
        elif method == "gated_direct":
            value = (measurements[head["key"]] if measurements[head["confidence"]] >=
                     head["threshold"] else original[name])
        elif method in ("ridge", "kernel"):
            indices = tuple(head.get("indices", ()))
            projection = np.asarray(indices, dtype=int) if indices else slice(None)
            representation = z[projection]
            if method == "kernel":
                # Gaussian RBF centered on training examples only.
                if indices not in distances:
                    centers = np.asarray(model["centers"])[:, projection]
                    distances[indices] = np.mean((centers-representation)**2, axis=1)
                gamma = float(head["gamma"])
                key = (indices, gamma)
                if key not in kernels:
                    kernels[key] = np.exp(-distances[indices]*gamma)
                representation = kernels[key]
            values = np.r_[1., representation] @ np.asarray(head["weights"])
            value = head["classes"][int(np.argmax(values))] if "classes" in head else float(values)
        else:
            raise ValueError(f"Unknown detail estimator: {method}")
        result[name] = (value if "classes" in head else
                        float(np.clip(value, head["min"], head["max"])))
    for family in ("drive", "compression", "modulation", "delay", "reverb"):
        active = f"active_{family}"
        if active in result:
            subtype = result.pop(active)
            result[family] = "none" if result[f"presence_{family}"] == "none" else subtype
    return result


def modulation_features(audio: Audio) -> tuple[np.ndarray, list[float]]:
    """Modulation spectra of cepstrum, inter-channel phase and instantaneous frequency."""
    n, hop = 2048, 240
    window = np.hanning(n)
    audio, stft, active = _active_stft(audio, n, hop)
    power = np.abs(stft)**2
    total = power.sum(axis=1)
    logp = np.log(np.maximum(power/np.maximum(total[:, None], 1e-12), 1e-9))
    cepstrum = np.fft.irfft(logp, n, axis=1)
    tracks: list[np.ndarray] = []
    for lo, hi in ((.5, 1.5), (1.5, 3), (3, 6), (6, 12), (12, 24)):
        cut = cepstrum[:, round(lo*SR/1000):round(hi*SR/1000)]
        # Follow a moving comb notch without depending on the level of the dry note.
        tracks.extend((np.max(abs(cut), axis=1), np.mean(cut**2, axis=1),
                       np.argmax(abs(cut), axis=1).astype(float)))
    # Local instantaneous spectral frequency, using phase rather than FFT-bin resolution.
    residual = np.angle(stft[1:]*stft[:-1].conj()
                        * np.exp(-2j*np.pi*np.arange(stft.shape[1])*hop/n))
    freq = np.fft.rfftfreq(n, 1/SR)
    for lo, hi in ((60, 300), (300, 600), (600, 1200), (1200, 2400), (2400, 6000)):
        mask = (freq >= lo) & (freq < hi)
        p = np.sqrt(power[1:, mask]*power[:-1, mask])
        weight = p/np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        phase = residual[:, mask]
        tracks.extend((np.r_[0., np.sum(weight*phase, axis=1)],
                       np.r_[0., np.sum(weight*abs(phase), axis=1)]))
    mono_tracks = len(tracks)
    if len(audio) == 2:
        st = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(
            audio, n, axis=1)[:, ::hop]*window, axis=2)
        side = abs(st[0]-st[1])**2
        mid = abs(st[0]+st[1])**2
        cross = st[0]*st[1].conj()
        for lo, hi in ((60, 300), (300, 600), (600, 1200), (1200, 2400), (2400, 6000)):
            mask = (freq >= lo) & (freq < hi)
            side_energy = side[:, mask].sum(axis=1)
            mid_energy = mid[:, mask].sum(axis=1)
            ratio = side_energy/np.maximum(side_energy+mid_energy, 1e-12)
            c = cross[:, mask].sum(axis=1)
            total_cross = abs(cross[:, mask]).sum(axis=1)
            tracks.extend((ratio, np.real(c)/np.maximum(total_cross, 1e-12),
                           np.imag(c)/np.maximum(total_cross, 1e-12)))
        corr = np.fft.irfft(cross/np.maximum(abs(cross), 1e-8), n, axis=1)
        radius = round(.015*SR)
        lag = np.c_[corr[:, -radius:], corr[:, :radius+1]]
        tracks.extend((lag.argmax(axis=1).astype(float)-radius, lag.max(axis=1)))
    else:
        tracks.extend(np.zeros(len(total)) for _ in range(17))

    grid = np.arange(len(total))
    rates = np.fft.rfftfreq(2048, hop/SR)
    band = (rates >= .3) & (rates <= 10)
    rates = rates[band]
    spectra = []
    result = []
    for track in tracks:
        z = np.interp(grid, grid[active], track[active])
        trend = grid-grid.mean()
        z = z-z.mean()-trend*(trend@z)/max(trend@trend, 1.)
        p = abs(np.fft.rfft(z*np.hanning(len(z)), 2048))[band]**2
        p /= max(float(p.sum()), 1e-12)
        spectra.append(p)
        result.extend([float(rates[p.argmax()]), float(p.max()), float(np.std(z))])
        for lo, hi in ((.3, .75), (.75, 1.25), (1.25, 2), (2, 3), (3, 5), (5, 10.1)):
            result.append(float(p[(rates >= lo) & (rates < hi)].sum()))
    spectra_array = np.asarray(spectra)
    direct = []
    for indices in (slice(0, 15), slice(15, mono_tracks), slice(mono_tracks, None),
                    slice(0, mono_tracks), slice(None)):
        pooled = spectra_array[indices].mean(axis=0)
        direct.append(float(rates[pooled.argmax()]))
        result.extend([direct[-1], float(pooled.max())])
        # Retain the detailed pooled power envelope instead of just a strongest peak.
        for lo in np.arange(.3, 10., .25):
            result.append(float(pooled[(rates >= lo) & (rates < lo+.25)].sum()))
    return np.asarray(result), direct


def predict_modulation_rate(vector: list[float], extra: list[float], modulation: list[float],
                            direct: list[float], model: dict[str, Any], fallback: float) -> float:
    """Apply a rate-only head without replacing effect presence or subtype."""
    method = model["method"]
    if method in {"v2", "grid"}:
        return fallback
    if method == "direct":
        return float(direct[model["index"]])
    if method not in {"ridge", "kernel"}:
        raise ValueError(f"Unknown modulation-rate estimator: {method}")
    raw = np.asarray(modulation if model["block"] == "new" else vector+extra+modulation)
    if len(raw) != len(model["mean"]):
        raise ValueError("Incompatible modulation-rate feature vector")
    z = np.clip((raw-model["mean"])/model["scale"], -8, 8)
    if method == "kernel":
        centers = np.asarray(model["centers"])
        z = np.exp(-np.mean((centers-z)**2, axis=1)*model["gamma"])
    return float(np.clip(np.r_[1., z]@np.asarray(model["weights"]), model["min"], model["max"]))
