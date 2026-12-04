"""Opt-in multi-family guitar tone audition with measured independent cabinets."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import zipfile
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard import Chorus

from guitar_fx import Audio
from guitar_tone_features import RATE, Profile, distance, profile
from guitar_tone_match import (
    AMPS,
    WEIGHTS,
    Renderer,
    Settings,
    choose_probe,
    estimate,
    from_estimates,
    normalize,
    output_channels,
    prepare_di,
    read,
    sha,
    write,
)
from guitar_tone_rigs import (
    EDGES,
    EQ_FREQUENCIES,
    FAMILIES,
    HPFS,
    LPFS,
    AmpHost,
    CabLibrary,
    PostHost,
    SilentRenderError,
    convolve,
    fit_eq,
)

REPEAT_FLOOR = .013
RIDGES = {"flat": float("inf"), "strong": 16., "weak": 1.}
MIN_BUDGET = 40
TOP_K = 12


@dataclass(frozen=True)
class Rig:
    family: str = "nolly:Crunch"
    gain: float = 50.
    bass: float = 50.
    treble: float = 50.
    cab: str = "nolly:Crunch"
    mic: str = "Dynamic 57"
    mic_raw: float | None = None
    position: float = .35
    distance: float = .1
    comp: float = 0.
    drive: float = 0.
    eq: tuple[float, ...] = (0.,)*9
    hpf: float = 20.
    lpf: float = 20000.
    chorus_mix: float = 0.
    chorus_rate: float = 1.5
    delay_mix: float = 0.
    delay_ms: float = 300.
    delay_feedback: float = 30.
    reverb_mix: float = 0.
    reverb_decay: float = 1.4


def from_v1(s: Settings) -> Rig:
    values = asdict(s)
    values["family"] = "nolly:"+values.pop("amp")
    values["cab"] = "nolly:"+values["cab"]
    return Rig(**values)


def to_v1(rig: Rig) -> Settings:
    values = {f.name: getattr(rig, f.name) for f in fields(Settings) if f.name != "amp"}
    values["amp"] = rig.family.removeprefix("nolly:")
    values["cab"] = rig.cab.removeprefix("nolly:")
    return Settings(**values)


def chorus(audio: Audio, rig: Rig) -> Audio:
    if not rig.chorus_mix:
        return audio
    return np.asarray(Chorus(rate_hz=rig.chorus_rate, depth=.65, centre_delay_ms=8,
                             feedback=.15, mix=rig.chorus_mix/100)(audio, RATE), np.float32)


def power_spectrum(audio: Audio) -> np.ndarray:
    n = 8192
    x = audio.mean(axis=0)
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::1920]
    levels = np.mean(frames**2, axis=1)
    active = levels > levels.max()*10**(-3.2)
    return np.mean(abs(np.fft.rfft(frames[active]*np.hanning(n), axis=1))**2, axis=0)


def envelope(power: np.ndarray) -> np.ndarray:
    f = np.fft.rfftfreq(2*(power.shape[-1]-1), 1/RATE)
    total = np.maximum(power.sum(axis=-1), 1e-12)
    return np.stack([np.maximum(10*np.log10(np.maximum(
        power[..., (f >= a) & (f < b)].sum(axis=-1)/total, 1e-12)), -65.)
        for a, b in zip(EDGES[:-1], EDGES[1:], strict=True)], axis=-1)


def target_envelope(target: Profile) -> np.ndarray:
    # Average-power 8192-bin envelope, not median frame-band statistics.
    return target["envelope"][24:36]*10.


def prescreen(audio: Audio, target: np.ndarray, ir_power: np.ndarray,
              indices: np.ndarray, k: int = TOP_K) -> np.ndarray:
    power = power_spectrum(audio)
    scores = np.empty(len(indices), np.float64)
    # Bound temporary spectral matrices; this preserves the exact pre-screen score.
    for offset in range(0, len(indices), 256):
        selected = indices[offset:offset+256]
        predictions = envelope(ir_power[selected]*power[None, :])
        scores[offset:offset+len(selected)] = np.mean(abs(predictions-target), axis=1)
    return indices[np.argsort(scores, kind="stable")[:k]]


def model_filter(audio: Audio, response: np.ndarray) -> Audio:
    # Zero-phase approximation used for search only; the final candidate uses the real EQ.
    n = audio.shape[-1]
    size = 1 << n.bit_length()
    freq = np.fft.rfftfreq(size, 1/RATE)
    gain = 10**(np.interp(freq, EQ_FREQUENCIES, response)/20.)
    return np.asarray(np.fft.irfft(np.fft.rfft(audio, size)*gain[None, :], size)[:, :n],
                      np.float32)


def choose_eq(library: CabLibrary, candidate: Audio, target: np.ndarray,
              ridge: float) -> tuple[tuple[float, ...], float, float]:
    if np.isinf(ridge):
        return (0.,)*9, HPFS[0], LPFS[0]
    power = power_spectrum(candidate)
    slopes = library.slopes[:, ::2]
    band_matrix = []
    f = EQ_FREQUENCIES[::2]
    total = max(float(power.sum()), 1e-12)
    normalization = slopes@power/total
    for low, high in zip(EDGES[:-1], EDGES[1:], strict=True):
        mask = (f >= low) & (f < high)
        band_power = power[mask]
        band_matrix.append(slopes[:, mask]@band_power/max(float(band_power.sum()), 1e-12)
                           - normalization)
    matrix = np.asarray(band_matrix)
    best: tuple[float, tuple[float, ...], float, float] = (float("inf"), (0.,)*9, HPFS[0], LPFS[0])
    for hpf in HPFS:
        for lpf in LPFS:
            filters = library.eq_response((0.,)*9, hpf, lpf)[::2]
            filtered = power * 10**(filters/10)
            gains = fit_eq(matrix, target-envelope(filtered), ridge)
            eq = library.eq_response(gains, hpf, lpf)[::2]
            error = float(np.mean(abs(envelope(power*10**(eq/10))-target)))
            if error < best[0]:
                best = (error, gains, hpf, lpf)
    return best[1:]


class RigRenderer:
    def __init__(self, library: CabLibrary, reference: Audio, *, cache: bool = False) -> None:
        self.library = library
        self.reference = reference
        self.amp = AmpHost()
        self.post = PostHost()
        self.ir_power = np.asarray(abs(np.fft.rfft(library.irs, 8192, axis=1))**2,
                                   np.float32)
        self.cache = cache
        self.render_cache: OrderedDict[tuple[Any, ...], Audio] = OrderedDict()
        self.fit_cache: dict[tuple[Any, ...], tuple[Rig, float]] = {}

    def memo_render(self, key: tuple[Any, ...], callback: Callable[[], Audio]) -> Audio:
        if self.cache and key in self.render_cache:
            self.render_cache.move_to_end(key)
            return self.render_cache[key]
        audio: Audio = callback()
        if self.cache:
            self.render_cache[key] = audio
            if len(self.render_cache) > 96:
                self.render_cache.popitem(last=False)
        return audio

    def audition(self, audio: Audio) -> Audio:
        return normalize(output_channels(audio, self.reference), .1)

    def nearest(self, rig: Rig) -> int:
        compatible = [(i, row) for i, row in enumerate(self.library.rows)
                      if row["cab"] == rig.cab and row["mic"] == rig.mic]
        if not compatible:
            raise ValueError(f"No IR for {rig.cab} / {rig.mic}")
        # A named v1 start uses the canonical last raw member; fitted settings
        # contain the exact measured member and must reload that member.
        if rig.mic_raw is not None:
            compatible = [pair for pair in compatible
                          if pair[1].get("mic_raw") == rig.mic_raw]
            if not compatible:
                raise ValueError(f"No IR for raw microphone member {rig.mic_raw}")
        return min(compatible, key=lambda pair: (
            abs(pair[1]["position"]-rig.position)+abs(pair[1]["distance"]-rig.distance),
            -float(pair[1].get("mic_raw") or 0.)))[0]

    def fixed(self, di: Audio, rig: Rig) -> tuple[Rig, Audio]:
        index = self.nearest(rig)
        row = self.library.rows[index]
        actual = replace(rig, mic_raw=row.get("mic_raw"),
                         **{k: row[k] for k in ("cab", "mic", "position", "distance")})
        a = self.amp.render(di, actual)
        b = self.post.render(a, actual)
        return actual, self.audition(chorus(convolve(b, self.library.irs[index]), actual))

    def finish(self, audio: Audio, rig: Rig) -> Audio:
        post = self.post.render(audio, rig)
        return self.audition(chorus(convolve(post, self.library.irs[self.nearest(rig)]), rig))


def linear_fit(renderer: RigRenderer, audio: Audio, rig: Rig, target: Profile, ridge: float,
               restricted: bool = False, weights: tuple[float, ...] = WEIGHTS,
               k: int = TOP_K) -> tuple[Rig, Audio, float]:
    library = renderer.library
    indices = np.asarray([i for i, row in enumerate(library.rows)
                          if not restricted or row["cab"] == rig.family])
    shortlist = prescreen(audio, target_envelope(target), renderer.ir_power, indices, k)
    winner = (rig, audio, float("inf"))
    n = audio.shape[-1]
    size = 1 << (n + library.irs.shape[1] - 2).bit_length()
    signal = np.fft.rfft(audio, size)
    for i in shortlist:
        row = library.rows[i]
        candidate = np.asarray(np.fft.irfft(signal*np.fft.rfft(library.irs[i], size),
                                             size)[..., :n], np.float32)
        gains, hp, lp = choose_eq(library, candidate, target_envelope(target), ridge)
        s = replace(rig, eq=gains, hpf=hp, lpf=lp, mic_raw=row.get("mic_raw"),
                    **{key: row[key] for key in ("cab", "mic", "position", "distance")})
        if any(gains) or hp != HPFS[0] or lp != LPFS[0]:
            candidate = model_filter(candidate, library.eq_response(gains, hp, lp))
        candidate = renderer.audition(chorus(candidate, s))
        loss = distance(target, profile(candidate), weights)
        if loss < winner[2]:
            winner = (s, candidate, loss)
    return winner


def quantize_switch_dials(rig: Rig) -> Rig:
    # Integer AU effect controls must not remain active at a rounded-zero dial.
    return replace(rig, comp=float(round(rig.comp)), drive=float(round(rig.drive)),
                   delay_mix=float(round(rig.delay_mix)), reverb_mix=float(round(rig.reverb_mix)))


def amp_key(rig: Rig) -> tuple[Any, ...]:
    return (rig.family, rig.gain, rig.bass, rig.treble, rig.comp, rig.drive)


def effect_key(rig: Rig) -> tuple[Any, ...]:
    return (rig.delay_mix, rig.delay_ms, rig.delay_feedback,
            rig.reverb_mix, rig.reverb_decay)


def delay_peaks(reference: Audio) -> list[float]:
    x = np.diff(reference.mean(axis=0))
    size = 1 << (2*len(x)-1).bit_length()
    corr = np.fft.irfft(abs(np.fft.rfft(x, size))**2)
    lo, hi = int(.1*RATE), int(.7*RATE)
    values = corr[lo:hi].copy()
    peaks = []
    for _ in range(3):
        index = int(np.argmax(values))
        peaks.append(float(round((index+lo)*1000/RATE)))
        values[max(0, index-960):index+960] = -np.inf
    return peaks


def search2(reference: Audio, di: Audio, initial: Rig, renderer: RigRenderer,
            ridge: float, starts: int, budget: int, restricted: bool = False,
            weights: tuple[float, ...] = WEIGHTS
            ) -> tuple[Rig, Audio, list[dict[str, Any]]]:
    if budget < MIN_BUDGET or starts not in (1, 3):
        raise ValueError(f"Need budget >= {MIN_BUDGET} and starts 1 or 3")
    target = profile(reference)
    trace: list[dict[str, Any]] = []
    a_cache: dict[tuple[Any, ...], Audio | None] = {}
    b_cache: dict[tuple[Any, ...], Audio | None] = {}
    hits: dict[tuple[Any, ...], tuple[Rig, Audio, float]] = {}
    failed_amp: set[tuple[Any, ...]] = set()
    failed_post: set[tuple[Any, ...]] = set()
    used = 0
    best = (initial, di, float("inf"))

    def checked_stage(stage: str, key: tuple[Any, ...], s: Rig,
                      callback: Callable[[], Audio],
                      *, fresh: bool = False, reserve: int = 2) -> Audio | None:
        nonlocal used
        try:
            return callback() if fresh else renderer.memo_render(key, callback)
        except SilentRenderError as exc:
            trace.append({"phase": "silent_render", "stage": stage, "settings": asdict(s),
                          "error": str(exc), "au_renders": used})
            if used+1+reserve <= budget:
                if stage == "amp":
                    renderer.amp.invalidate(s.family)
                else:
                    renderer.post.invalidate()
                used += 1
                try:
                    recovered = callback() if fresh else renderer.memo_render(key, callback)
                except SilentRenderError as retry_exc:
                    trace.append({"phase": "silent_reload_failed", "stage": stage,
                                  "settings": asdict(s), "error": str(retry_exc),
                                  "au_renders": used})
                else:
                    trace.append({"phase": "silent_reload_recovered", "stage": stage,
                                  "settings": asdict(s), "au_renders": used})
                    return recovered
            trace.append({"phase": "rejected_silent", "stage": stage, "settings": asdict(s),
                          "au_renders": used})
            return None

    def attempt(s: Rig, phase: str, *, promote: bool = True
                ) -> tuple[Rig, Audio, float] | None:
        nonlocal used, best
        s = quantize_switch_dials(s)
        ak = amp_key(s)
        ek = effect_key(s)
        # Inactive effects are equivalent regardless of unused times/decays.
        ek = ((ek[0], ek[1] if ek[0] else 0., ek[2] if ek[0] else 0.,
               ek[3], ek[4] if ek[3] else 0.))
        bk = ak+ek
        key = bk+(s.chorus_mix, s.chorus_rate if s.chorus_mix else 0.)
        if ak in failed_amp or bk in failed_post:
            return None
        if key in hits:
            result = hits[key]
            if promote and result[2] < best[2]:
                best = result
            return result
        cost_a = int(ak not in a_cache)
        cost_b = int((s.delay_mix > 0 or s.reverb_mix > 0) and bk not in b_cache)
        if used+cost_a+cost_b+2 > budget:
            return None
        used += cost_a
        # Across tuning options, already scored candidates still count toward the
        # logical render budget, but their exact cached search scores need no new AU call.
        fit_key = key+(ridge, restricted, weights)
        if renderer.cache and fit_key in renderer.fit_cache and phase != "v1_start":
            used += cost_b
            a_cache.setdefault(ak, None)
            if s.delay_mix or s.reverb_mix:
                b_cache.setdefault(bk, None)
            cached_rig, cached_score = renderer.fit_cache[fit_key]
            result = (cached_rig, di, cached_score)
        else:
            a = a_cache.get(ak)
            if a is None:
                a = checked_stage("amp", ak, s, lambda: renderer.amp.render(di, s),
                                  reserve=2+cost_b)
                if a is None:
                    failed_amp.add(ak)
                    return None
                a_cache[ak] = a
            used += cost_b
            if s.delay_mix or s.reverb_mix:
                b = b_cache.get(bk)
                if b is None:
                    amp_audio = a
                    b = checked_stage("post", bk, s,
                                      lambda: renderer.post.render(amp_audio, s, model_eq=True))
                    if b is None:
                        failed_post.add(bk)
                        return None
                    b_cache[bk] = b
                a = b
            result = linear_fit(renderer, a, s, target, ridge, restricted, weights)
            if renderer.cache:
                renderer.fit_cache[fit_key] = (result[0], result[2])
            # Only the final actual AU audition is returned; keep score/settings,
            # not hundreds of redundant candidate waveforms.
            result = (result[0], di, result[2])
        hits[key] = result
        trace.append({"phase": phase, "requested": asdict(s), "settings": asdict(result[0]),
                      "loss": result[2], "au_renders": used})
        if promote and result[2] < best[2]:
            best = result
        return result

    baseline = attempt(initial, "v1_start")
    if baseline is None:
        raise RuntimeError("Initial estimate has no valid rendered audio within budget")
    idx = renderer.nearest(initial)
    row = renderer.library.rows[idx]
    initial = quantize_switch_dials(initial)
    fixed = replace(initial, mic_raw=row.get("mic_raw"),
                    **{k: row[k] for k in ("cab", "mic", "position", "distance")})
    fixed_a = a_cache[amp_key(initial)]
    if initial.delay_mix or initial.reverb_mix:
        ek = (initial.delay_mix, initial.delay_ms if initial.delay_mix else 0.,
              initial.delay_feedback if initial.delay_mix else 0., initial.reverb_mix,
              initial.reverb_decay if initial.reverb_mix else 0.)
        fixed_a = b_cache[amp_key(initial)+ek]
    if fixed_a is None:
        raise RuntimeError("Initial estimate has no rendered audio")
    fixed_audio = renderer.audition(chorus(convolve(fixed_a, renderer.library.irs[idx]), fixed))
    fixed_loss = distance(target, profile(fixed_audio), weights)
    trace.append({"phase": "v1_fixed_cab", "settings": asdict(fixed), "loss": fixed_loss,
                  "au_renders": used})
    if fixed_loss < best[2]:
        best = (fixed, fixed_audio, fixed_loss)
        baseline = best
    family_best: dict[str, tuple[Rig, Audio, float]] = {}
    for family in FAMILIES:
        if restricted and not family.startswith("nolly:"):
            continue
        spec = FAMILIES[family]
        default_cab = "none" if spec.amp == "Roses" else f"{spec.plugin}:{spec.amp}"
        default_mic = "none" if default_cab == "none" else "Dynamic 57"
        for gain in (25., 55., 85.):
            candidate = attempt(Rig(family=family, gain=gain, cab=default_cab,
                                    mic=default_mic), "screen")
            if candidate and (family not in family_best
                              or candidate[2] < family_best[family][2]):
                family_best[family] = candidate
    seeds = sorted(family_best.values(), key=lambda x: x[2])[:starts]+[baseline]
    dials = (("gain", 20.), ("comp", 30.), ("drive", 30.), ("bass", 20.), ("treble", 20.))

    def refine(current: tuple[Rig, Audio, float], dial: str, step: float,
               low: float, high: float, phase: str
               ) -> tuple[tuple[Rig, Audio, float], float]:
        nonlocal best
        s = current[0]
        middle = getattr(s, dial)
        points = [(middle, current)]
        for x in (max(low, middle-step), min(high, middle+step)):
            if x == middle:
                continue
            result = attempt(replace(s, **{dial: x}), phase, promote=False)
            if result:
                points.append((x, result))
        spread = max(r[2] for _, r in points)-min(r[2] for _, r in points)
        trace.append({"phase": "sensitivity", "family": s.family, "dial": dial,
                      "step": step, "spread": spread, "skipped": spread < REPEAT_FLOOR,
                      "au_renders": used})
        if spread < REPEAT_FLOOR:
            return current, spread
        winner = min((r for _, r in points), key=lambda r: r[2])
        if len(points) == 3:
            xs, ys = zip(*[(x, r[2]) for x, r in points], strict=True)
            a, b, _ = np.polyfit(xs, ys, 2)
            if a > 0:
                x = float(np.clip(-b/(2*a), min(xs), max(xs)))
                result = attempt(replace(s, **{dial: x}), phase, promote=False)  # type: ignore[arg-type]
                if result and result[2] < winner[2]:
                    winner = result
        if winner[2] < best[2]:
            best = winner
        return winner, spread

    for start in seeds:
        current = start
        sensitivities = []
        for dial, step in dials:
            current, spread = refine(current, dial, step, 0., 100., "dial")
            sensitivities.append((spread, dial, step))
        for spread, dial, step in sorted(sensitivities, reverse=True)[:2]:
            if spread >= REPEAT_FLOOR:
                current, _ = refine(current, dial, step/2, 0., 100., "dial_fine")
    seed = best[0]
    attempt(replace(seed, delay_mix=0.), "delay_off")
    for delay_ms in (initial.delay_ms, *delay_peaks(reference)):
        attempt(replace(seed, delay_mix=35., delay_ms=delay_ms, delay_feedback=35.), "delay_time")
    for dial, step, lo, hi in (("delay_mix", 25., 0., 65.),
                               ("delay_feedback", 20., 10., 65.)):
        if dial == "delay_mix" or best[0].delay_mix:
            refine(best, dial, step, lo, hi, "delay_dial")
    seed = best[0]
    for mix in (0., 25., 50.):
        for decay in (1.2, 2.8):
            attempt(replace(seed, reverb_mix=mix, reverb_decay=decay), "reverb")
    seed = best[0]
    for mix, rate in ((0., 1.5), (40., 1.2), (40., 2.7)):
        attempt(replace(seed, chorus_mix=mix, chorus_rate=rate), "chorus")
    s, _, modeled_loss = best
    # Fresh A and actual B; these two renders were reserved in the budget.
    need_post = bool(any(s.eq) or s.hpf != HPFS[0] or s.lpf != LPFS[0]
                     or s.delay_mix or s.reverb_mix)
    used += 1
    a = checked_stage("amp", amp_key(s), s, lambda: renderer.amp.render(di, s),
                      fresh=True, reserve=int(need_post))
    if a is None:
        raise SilentRenderError("Selected amp yielded no valid final render")
    if need_post:
        used += 1
        final_audio = checked_stage("post", (), s, lambda: renderer.finish(a, s),
                                    fresh=True, reserve=0)
        if final_audio is None:
            raise SilentRenderError("Selected post stage yielded no valid final render")
        matched = final_audio
    else:
        matched = renderer.finish(a, s)
    selected_family = FAMILIES[s.family]
    amp = renderer.amp.readback
    post = renderer.post.readback
    if amp:
        def tone_value(key: str) -> float:
            value = float(amp[key])
            return value/.24+50. if selected_family.amp == "Funk" else value
        s = replace(s, gain=float(amp[selected_family.gain]), bass=tone_value(selected_family.bass),
                    treble=tone_value(selected_family.treble),
                    comp=float(amp[selected_family.comp+"_compression"]),
                    drive=float(amp[selected_family.drive+"_drive"]))
    if post:
        s = replace(s, delay_ms=float(post["delay_2_time"]),
                    delay_mix=float(post["delay_2_mix"]),
                    delay_feedback=float(post["delay_2_feedback"]),
                    reverb_mix=float(post["reverb_mix"]),
                    reverb_decay=float(post["reverb_decay"].rstrip("s")))
        if "clean_amp_eq_band_1" in post:
            s = replace(s, eq=tuple(float(post[f"clean_amp_eq_band_{i}"])
                                    for i in range(1, 10)))
    trace.append({"phase": "reload", "settings": asdict(s), "model_loss": modeled_loss,
                  "loss": distance(target, profile(matched), weights), "au_renders": used,
                  "amp_readback": renderer.amp.readback, "post_readback": renderer.post.readback})
    return s, matched, trace


AMP_NAMES = {f"nolly:{amp}": f"Nolly {amp}" for amp in AMPS} | {
    "cory:Funk": "Cory Wong D.I. Funk Console", "cory:Clean": "Cory Wong The Clean Machine",
    "cory:Snob": "Cory Wong The Amp Snob", "cory:Snob+drive": "Cory Wong The Amp Snob",
    "tim:Roses": "Acoustic Amp", "tim:Cherubs I": "Crunch Amp Ch1",
    "tim:Cherubs II": "Crunch Amp Ch2", "tim:Pink": "Lead Amp"}
CAB_NAMES = {f"nolly:{amp}": f"Nolly Cab {i+1} (M) & (ST)"
             for i, amp in enumerate(AMPS)} | {
    f"cory:{amp}": f"Cory Wong Cab {i+1} (M) & (ST)"
    for i, amp in enumerate(("Funk", "Clean", "Snob"))} | {
    "tim:Cherubs": "Cab 1", "tim:Pink": "Cab 2"}
PRE_NAMES = {"nolly": ("Nolly Compressor", "Nolly Overdrive-1"),
             "cory": ("Cory Wong The 4th Position Compressor", "Cory Wong The Tuber"),
             "tim": ("Compressor", "Overdrive")}
LICENSED = {"nolly": "Archetype: Nolly X", "cory": "Archetype: Cory Wong X",
            "tim": "Archetype: Tim Henson X"}


def load_qc_sheet(sheet: Path) -> frozenset[tuple[str, str]]:
    """Validate every block the search can emit; retain a snapshot for reporting."""
    with (sheet/"QC_4.1.1_Plugins.csv").open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"QC Block", "Required Plugin"}.issubset(reader.fieldnames or []):
            raise ValueError("Missing QC Block or Required Plugin column in QC plugin sheet")
        by_name = {(r["QC Block"], r["Required Plugin"]) for r in reader}
    with (sheet/"Devices.csv").open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if "Name" not in (reader.fieldnames or []):
            raise ValueError("Missing Name column in QC device sheet")
        by_name.update((r["Name"], "") for r in reader)
    required = (
        {(name, LICENSED[FAMILIES[family].plugin]) for family, name in AMP_NAMES.items()}
        | {(name, LICENSED[cab.split(":")[0]]) for cab, name in CAB_NAMES.items()}
        | {(name, LICENSED[key]) for key, names in PRE_NAMES.items() for name in names}
        | {(name, LICENSED["nolly"])
           for name in ("Nolly Graphic-9", "Nolly Delay-2", "Nolly Reverb")}
        | {("Vintage Chorus", "")}
    )
    missing = required - by_name
    if missing:
        name, plugin = min(missing)
        raise ValueError(f"Missing QC block: {name} ({plugin})")
    return frozenset(by_name)


def qc_candidates2(rig: Rig, sheet: Path | frozenset[tuple[str, str]]) -> dict[str, Any]:
    by_name = load_qc_sheet(sheet) if isinstance(sheet, Path) else sheet
    plugin = LICENSED[FAMILIES[rig.family].plugin]
    names: list[tuple[str, str, dict[str, Any]]] = []
    comp, drive = PRE_NAMES[FAMILIES[rig.family].plugin]
    if rig.comp:
        names.append((comp, plugin, {"compression": rig.comp}))
    if rig.drive:
        names.append((drive, plugin, {"drive": rig.drive}))
    names.append((AMP_NAMES[rig.family], plugin, {"gain": rig.gain, "bass": rig.bass,
                                         "treble": rig.treble, "family": rig.family}))
    if rig.cab != "none":
        names.append((CAB_NAMES[rig.cab], LICENSED[rig.cab.split(":")[0]],
                      {"mic": rig.mic, "mic_raw_au_member": rig.mic_raw,
                       "position": rig.position, "distance": rig.distance}))
    if any(rig.eq) or rig.hpf != HPFS[0] or rig.lpf != LPFS[0]:
        names.append(("Nolly Graphic-9", LICENSED["nolly"], {"gains_db": rig.eq, "hpf_hz": rig.hpf,
                                         "lpf_hz": rig.lpf}))
    if rig.delay_mix:
        names.append(("Nolly Delay-2", LICENSED["nolly"], {"mix": rig.delay_mix, "ms": rig.delay_ms,
                                        "feedback": rig.delay_feedback}))
    if rig.reverb_mix:
        names.append(("Nolly Reverb", LICENSED["nolly"],
                      {"mix": rig.reverb_mix, "decay": rig.reverb_decay}))
    if rig.chorus_mix:
        names.append(("Vintage Chorus", "", {"mix": rig.chorus_mix, "rate_hz": rig.chorus_rate}))
    blocks = []
    for name, required_plugin, settings in names:
        if (name, required_plugin) not in by_name:
            raise ValueError(f"Missing QC block: {name} ({required_plugin})")
        blocks.append({"name": name, "settings": settings,
                       "required_plugin": required_plugin})
    return {"blocks": blocks, "status": "pending_user_listening",
            "basis": "QC 4.1.1 names; cabinet ordinal assumed, not verified on hardware; "
                     "QC acoustic and dial parity unverified; raw microphone member is AU-only"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cab-irs", type=Path, required=True)
    p.add_argument("--qc-sheet", type=Path)
    p.add_argument("--di", type=Path)
    p.add_argument("--probe-library", type=Path)
    p.add_argument("--reference-di-id")
    p.add_argument("--reference-di-sha256")
    p.add_argument("--model", type=Path)
    p.add_argument("--start", type=float, default=0.)
    p.add_argument("--di-start", type=float, default=0.)
    p.add_argument("--duration", type=float, default=4.)
    p.add_argument("--preserve-di-level", action="store_true")
    p.add_argument("--budget", type=int, default=200)
    p.add_argument("--starts", type=int, choices=(1, 3), default=3)
    p.add_argument("--ridge", choices=tuple(RIDGES), default="strong")
    a = p.parse_args()
    if a.di is None and a.probe_library is None and os.environ.get("GUITAR_TONE_DI_LIBRARY"):
        a.probe_library = Path(os.environ["GUITAR_TONE_DI_LIBRARY"])
    if (a.di is None) == (a.probe_library is None):
        p.error("Supply either your own --di or --probe-library (not both)")
    if a.reference_di_id is not None and a.probe_library is None:
        p.error("--reference-di-id requires --probe-library")
    if a.reference_di_sha256 is not None:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", a.reference_di_sha256):
            p.error("--reference-di-sha256 must be a 64-digit hexadecimal SHA-256")
        a.reference_di_sha256 = a.reference_di_sha256.lower()
    if a.preserve_di_level and a.di is None:
        p.error("--preserve-di-level requires your own DI")
    if not 1 <= a.duration <= 20 or min(a.start, a.di_start) < 0 or a.budget < MIN_BUDGET:
        p.error(f"Use 1–20 seconds, nonnegative starts and budget >= {MIN_BUDGET}")
    try:
        match(p, a)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, csv.Error,
            zipfile.BadZipFile) as exc:
        p.exit(1, f"{p.prog}: {exc}\n")


def match(p: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    qc_sheet = load_qc_sheet(a.qc_sheet) if a.qc_sheet else None
    if a.output.exists():
        raise FileExistsError(f"Output already exists: {a.output}")
    ref = read(a.reference, a.start, a.duration)
    if ref.shape[1] < RATE:
        p.error("Reference window must contain at least one second of audio")
    reference_hash = sha(a.reference)
    excluded = frozenset(h for h in (reference_hash, a.reference_di_sha256) if h)
    di_path, di_start = ((a.di, a.di_start) if a.di else choose_probe(
        ref, a.probe_library, ref.shape[1]/RATE, reference_di_id=a.reference_di_id,
        excluded_hashes=excluded))
    di_hash = sha(di_path)
    if di_hash in excluded or di_path.resolve() == a.reference.resolve():
        p.error("Reference file or known original DI cannot be the probe")
    dry = read(di_path, di_start, ref.shape[1]/RATE)
    frames = min(ref.shape[1], dry.shape[1])
    if frames < RATE:
        p.error("Common reference/DI window must contain at least one second of audio")
    duration = frames/RATE
    ref = ref[:, :frames]
    ref_profile = profile(ref)
    ref_audio = normalize(ref, .1)
    di = prepare_di(dry[:, :frames], level=None if a.preserve_di_level else .12)
    try:
        library = CabLibrary.load(a.cab_irs)
    except (ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile) as exc:
        detail = (
            "expected a measured NPZ archive" if "pickled data" in str(exc) else str(exc)
        )
        raise ValueError(f"Invalid cabinet asset {a.cab_irs}: {detail}") from exc
    cab_hash = sha(a.cab_irs)
    model = json.loads(a.model.read_text()) if a.model else None
    model_hash = sha(a.model) if a.model else None
    prediction = estimate(a.reference, a.start, duration, model)
    initial = from_v1(from_estimates(prediction))
    a.output.mkdir(parents=True, exist_ok=False)
    renderer = RigRenderer(library, ref)
    orig = Renderer()
    baseline = renderer.audition(orig.render(di, to_v1(initial)))
    default = renderer.audition(orig.factory_audio(di))
    best, matched, trace = search2(ref, di, initial, renderer, RIDGES[a.ridge], a.starts, a.budget)
    audios = {"reference": ref_audio, "initial": baseline, "matched": matched,
              "default": default}
    receipt = {
        "source": str(a.reference), "source_sha256": reference_hash,
        "di": str(di_path), "di_sha256": di_hash, "di_start_s": di_start,
        "probe_mode": "own_di" if a.di else "library_di", "probe_independence": "unverified",
        "reference_di_exclusion": {"id": a.reference_di_id, "sha256": a.reference_di_sha256},
        "input_level_convention": "preserved" if a.preserve_di_level else "RMS 0.12",
        "output_channels": ref.shape[0], "start_s": a.start, "duration_s": duration,
        "requested_duration_s": a.duration, "model_window_s": model.get("window_seconds")
        if model else None, "model_window_matches": round(float(model["window_seconds"])*RATE)
        == frames if model and "window_seconds" in model else None,
        "audition_rms_dbfs": {name: float(20*np.log10(np.sqrt(np.mean(x*x))))
                             for name, x in audios.items()},
        "model": str(a.model) if a.model else None,
        "model_sha256": model_hash,
        "cab_irs": str(a.cab_irs), "cab_irs_sha256": cab_hash,
        "renderer_binary_sha256": library.metadata["plugin_hashes"],
        "weights": WEIGHTS, "budget": a.budget, "ridge": a.ridge, "starts": a.starts,
        "estimates": prediction, "initial": asdict(initial), "matched": asdict(best),
        "readback": {"amp": renderer.amp.readback, "post": renderer.post.readback},
        "trace": trace, "initial_loss": distance(ref_profile, profile(baseline), WEIGHTS),
        "matched_reload_loss": trace[-1]["loss"], "status": "pending_user_listening",
        "qc": qc_candidates2(best, qc_sheet) if qc_sheet is not None else None,
    }
    (a.output/"match.json").write_text(json.dumps(receipt, indent=2))
    for name, audio in audios.items():
        write(a.output/f"{name}.wav", audio)


if __name__ == "__main__":
    main()
