"""Opt-in inverse guitar tone audition using a Nolly X AU proxy and rendered candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard import (  # type: ignore[attr-defined]
    Chorus,
    load_plugin,
)
from pedalboard.io import AudioFile

import guitar_fx
from guitar_fx import Audio
from guitar_tone_features import RATE, distance, profile
from quad_cortex.qc_catalog import CHAINS, add_native_chain, load_catalog

AMPS = ("Clean", "Crunch", "Rhythm", "Lead")
MICS = ("Dynamic 57", "Dynamic 421", "Ribbon 121")
AU = Path("/Library/Audio/Plug-Ins/Components/Archetype Nolly X.component")
# Selected on the disjoint tuning split by the benchmark; never changes guitar_fx defaults.
WEIGHTS = (1., 1., 1., 1., 1.)
BUDGET = 36
DISABLED = (
    "gate_active", "doubler_active", "overdrive_2_active", "delay_1_active",
    "room_l_active", "room_r_active",
)


@dataclass(frozen=True)
class Settings:
    amp: str = "Crunch"
    gain: float = 50.
    bass: float = 50.
    treble: float = 50.
    cab: str = "Crunch"
    mic: str = "Dynamic 57"
    position: float = .35
    distance: float = .1
    comp: float = 0.
    drive: float = 0.
    chorus_mix: float = 0.
    chorus_rate: float = 1.5
    delay_mix: float = 0.
    delay_ms: float = 300.
    delay_feedback: float = 30.
    reverb_mix: float = 0.
    reverb_decay: float = 1.4


def read(path: Path, start: float, duration: float) -> Audio:
    with AudioFile(str(path)).resampled_to(RATE) as f:
        f.seek(round(start*RATE))
        audio = f.read(round(duration*RATE))
    return np.asarray(audio, np.float32)


def write(path: Path, audio: Audio) -> None:
    with AudioFile(str(path), "w", RATE, audio.shape[0], bit_depth=32) as f:
        f.write(audio)


def normalize(audio: Audio, rms: float) -> Audio:
    if not np.isfinite(audio).all() or float(np.mean(audio**2)) < 1e-10:
        raise ValueError("Cannot normalize a silent or nonfinite signal")
    return np.asarray(audio*min(rms/float(np.sqrt(np.mean(audio**2))),
                                .95/float(np.max(np.abs(audio)))), np.float32)


def prepare_di(audio: Audio, tail: float = 0., level: float | None = .12) -> Audio:
    """Use a stated input-level convention; a calibrated DI may preserve its level."""
    mono = audio.mean(axis=0, keepdims=True)
    if level is not None:
        mono = normalize(mono, level)
    elif not np.isfinite(mono).all() or float(np.mean(mono**2)) < 1e-10:
        raise ValueError("Invalid or silent DI")
    return np.pad(np.repeat(mono, 2, axis=0), ((0, 0), (0, round(tail*RATE))))


def output_channels(audio: Audio, reference: Audio) -> Audio:
    """A mono source (such as QC Out 3) must be compared with the same output fold-down."""
    return audio.mean(axis=0, keepdims=True) if reference.shape[0] == 1 else audio


class Renderer:
    """One read-only local AU instance, with explicit candidate state and readback."""

    def __init__(self, path: Path = AU) -> None:
        self.plugin: Any = load_plugin(str(path))
        self.path = path
        p: Any = self.plugin
        self.factory = {key: str(getattr(p, key)) for key in p.parameters}
        self.readback: dict[str, Any] = {}

    def actual_settings(self, s: Settings) -> Settings:
        r = self.readback
        prefix = s.amp.lower()+"_amp"
        return replace(s, gain=r[prefix+"_gain"], bass=r[prefix+"_bass"],
                       treble=r[prefix+"_treble"], position=r["cab_l_position"],
                       distance=r["cab_l_distance"], comp=r["compressor_compression"],
                       drive=r["overdrive_1_drive"], delay_ms=r["delay_2_time"],
                       delay_feedback=r["delay_2_feedback"], delay_mix=r["delay_2_mix"],
                       reverb_decay=float(r["reverb_decay"].rstrip("s")),
                       reverb_mix=r["reverb_mix"])

    def factory_audio(self, di: Audio) -> Audio:
        # Fresh instance: the actual installed default, not a search-initialized state.
        plugin = load_plugin(str(self.path))
        result = np.asarray(plugin(di, RATE, reset=True), np.float32)
        return normalize(result, .1)

    def render(self, di: Audio, s: Settings) -> Audio:
        if s.cab != s.amp:
            raise ValueError("This AU host only verified the amp-matched cabinet family")
        # The unlinked family selector was acoustically ineffective in this AU host.
        # Its active amp's mic is audible when link is off (link-on mic edits were inert).
        p = self.plugin
        prefix = s.amp.lower()+"_amp"
        cab_prefix = prefix
        values: dict[str, Any] = {key: False for key in DISABLED}
        values.update(
            input_gain=0., output_gain=-8., transpose="0 st",
            active_pre_fx_section=True, active_amp_section=True, active_cab_section=True,
            active_eq_section=False, active_post_fx_section=True, amp_cab_linked=False,
            amp_type=s.amp, cab_type_unlinked=s.amp,
            cab_l_active=True, cab_r_active=False, cab_l_position=s.position,
            cab_l_distance=s.distance, cab_l_level=0., cab_l_pan="C", cab_l_phase=False,
            compressor_active=s.comp > 0, compressor_compression=max(s.comp, 0.),
            compressor_level=50., compressor_attack="Smooth",
            overdrive_1_active=s.drive > 0, overdrive_1_drive=max(s.drive, 0.),
            overdrive_1_tone=50., overdrive_1_level=61., overdrive_1_bright=True,
            delay_2_active=s.delay_mix > 0, delay_2_sync="Free", delay_2_time=s.delay_ms,
            delay_2_feedback=s.delay_feedback, delay_2_mix=s.delay_mix,
            reverb_active=s.reverb_mix > 0, reverb_mix=s.reverb_mix,
        )
        values.update({prefix+"_gain": s.gain, prefix+"_bass": s.bass,
                       prefix+"_treble": s.treble,
                       cab_prefix+"_cab_mic_l_type": s.mic})
        values["reverb_decay"] = min(p.parameters["reverb_decay"].valid_values,
                                     key=lambda v: abs(float(v.rstrip("s"))-s.reverb_decay))
        actual: dict[str, Any] = {}
        for key, value in values.items():
            if key not in p.parameters:
                raise ValueError(f"Missing AU parameter: {key}")
            if getattr(p, key) != value:
                setattr(p, key, value)
        for key, value in values.items():
            got = getattr(p, key)
            if isinstance(value, (float, int)) and not isinstance(value, bool):
                if abs(float(got)-value) > (2 if key == "delay_2_time" else .51):
                    raise ValueError(f"AU readback mismatch: {key} {got} != {value}")
                actual[key] = float(got)
            elif str(got) != str(value):
                raise ValueError(f"AU readback mismatch: {key} {got} != {value}")
            else:
                actual[key] = value
        # Pre-roll silence allows parameter smoothing; discard it from the comparison.
        padded = np.pad(di, ((0, 0), (RATE//2, 0)))
        result = np.asarray(p(padded, RATE, reset=True)[:, RATE//2:], np.float32)
        for key, value in actual.items():
            got = getattr(p, key)
            unchanged = (abs(float(got)-value) < 1e-6 if isinstance(value, float)
                         else str(got) == str(value))
            if not unchanged:
                raise ValueError(f"AU state changed during render: {key} {got} != {value}")
        self.readback = actual
        if s.chorus_mix:
            result = np.asarray(Chorus(rate_hz=s.chorus_rate, depth=.65, centre_delay_ms=8,
                                       feedback=.15, mix=s.chorus_mix/100)(result, RATE),
                                np.float32)
        return normalize(result, .1)


def from_estimates(e: dict[str, Any]) -> Settings:
    """Project v2's different physical/subtype quantities onto proxy starting coordinates."""
    gain = {"clean": ("Clean", 35.), "edge": ("Crunch", 35.),
            "crunch": ("Crunch", 60.), "high": ("Rhythm", 65.)}
    amp, drive_gain = gain[e["gain"]]
    eq = {"dark": 30., "flat": 50., "bright": 70.}[e["eq"]]
    position = {"dark": .7, "open": .4, "bright": .15}[e["cab"]]
    return Settings(
        amp=amp, gain=drive_gain, bass=50., treble=eq, cab=amp, position=position,
        comp=50. if e["compression"] == "on" else 0.,
        drive=50. if e["drive"] != "none" else 0.,
        chorus_mix=40. if e["modulation"] != "none" else 0.,
        chorus_rate=float(np.clip(e["mod_rate_hz"], .4, 4.)),
        delay_mix=float(np.clip(e["delay_mix"]*100, 10, 65)) if e["delay"] == "on" else 0.,
        delay_ms=float(np.clip(e["delay_ms"], 100, 700)),
        delay_feedback=float(np.clip(e["delay_feedback"]*100, 10, 65)),
        reverb_mix=30. if e["reverb"] != "none" else 0.,
        reverb_decay=float(np.clip(e["reverb_decay_s"], 1., 4.)),
    )


def estimate(path: Path, start: float, duration: float,
             model: dict[str, Any] | None) -> dict[str, Any]:
    v, measured = guitar_fx.features(guitar_fx.read_audio(path, start, duration))
    return guitar_fx.predict(v, model, measured)[0] if model else guitar_fx.rules(measured)


def proposals(s: Settings, stage: int) -> list[Settings]:
    """Block coordinate proposals; separate effect groups may all survive one pass."""
    if stage == 0:
        return [replace(s, amp=amp, cab=amp, gain=gain) for amp in AMPS
                for gain in (30., 65.)]
    if stage == 1:
        return [replace(s, mic=mic, position=position)
                for mic in MICS for position in (.2, .65)]
    if stage == 2:
        return [replace(s, bass=b, treble=t) for b, t in
                ((30., 50.), (70., 50.), (50., 30.), (50., 75.))]
    if stage == 3:
        return [replace(s, comp=c, drive=d) for c, d in
                ((0., 0.), (60., 0.), (0., 60.), (60., 60.))]
    if stage == 4:
        return [replace(s, delay_mix=m, delay_ms=t, delay_feedback=f) for m, t, f in
                ((0., s.delay_ms, s.delay_feedback), (40., 170., 35.), (40., 320., 35.),
                 (40., 550., 35.), (s.delay_mix, s.delay_ms, 55.))]
    if stage == 5:
        return [replace(s, reverb_mix=m, reverb_decay=d) for m, d in
                ((0., 1.4), (35., 1.2), (35., 2.8))]
    if stage == 6:
        return [replace(s, chorus_mix=m, chorus_rate=r) for m, r in
                ((0., 1.5), (50., 1.2), (50., 2.7))]
    return [
        replace(s, **{key: float(np.clip(getattr(s, key)+delta, lo, hi))})  # type: ignore[arg-type]
        for key, step, lo, hi in (("gain", 15., 10., 90.), ("treble", 15., 10., 90.),
                                  ("bass", 15., 10., 90.), ("position", .2, 0., 1.),
                                  ("distance", .25, 0., .8), ("comp", 25., 0., 90.),
                                  ("drive", 25., 0., 90.), ("delay_ms", 75., 100., 700.),
                                  ("delay_mix", 20., 0., 65.), ("delay_feedback", 15., 10., 65.),
                                  ("chorus_mix", 20., 0., 65.), ("chorus_rate", .7, .4, 4.),
                                  ("reverb_mix", 20., 0., 65.), ("reverb_decay", .6, 1., 4.))
        for delta in (-step, step)
        if key not in ("delay_ms", "delay_feedback") or s.delay_mix > 0
        if key != "chorus_rate" or s.chorus_mix > 0
        if key != "reverb_decay" or s.reverb_mix > 0
    ]


def search(reference: Audio, di: Audio, initial: Settings,
           render: Callable[[Audio, Settings], Audio], weights: tuple[float, ...] = WEIGHTS,
           budget: int = BUDGET) -> tuple[Settings, Audio, list[dict[str, Any]]]:
    """Bounded render-in-the-loop block coordinate descent; includes the original estimate."""
    if budget < 1:
        raise ValueError("Budget must be positive")
    target = profile(reference)
    hits: dict[Settings, float] = {}
    trace: list[dict[str, Any]] = []
    best, best_audio, best_score = initial, np.empty((2, 0), np.float32), float("inf")

    def attempt(s: Settings) -> None:
        nonlocal best, best_audio, best_score
        if s in hits or len(hits) >= budget:
            return
        result = render(di, s)
        score = distance(target, profile(result), weights)
        hits[s] = score
        trace.append({"settings": asdict(s), "loss": score})
        if score < best_score:
            best, best_audio, best_score = s, result, score

    attempt(initial)
    for stage in range(9):
        for candidate in proposals(best, stage):
            attempt(candidate)
            if len(hits) >= budget:
                return best, best_audio, trace
    return best, best_audio, trace


def qc_candidates(s: Settings, readback: dict[str, Any] | None = None) -> dict[str, Any]:
    if s.cab != s.amp:
        raise ValueError("No verified independent cabinet mapping for this renderer")
    chain = add_native_chain(AMPS.index(s.amp),
                             {"Gain": s.gain/10, "Bass": s.bass/10,
                              "Treble": s.treble/10}, "Proxy listening candidate", "", "", False)
    blocks = chain["blocks"]
    blocks[-1] = {"name": CHAINS[AMPS.index(s.cab)][1],
                  "starting_targets": {"Mic proxy": s.mic, "position fraction": s.position,
                                       "distance fraction": s.distance}}
    if s.drive:
        blocks.insert(0, {"name": "Green 808",
                          "starting_targets": {"Overdrive (0–10)": s.drive/10, "Tone": 5.}})
    if s.comp:
        blocks.insert(0, {"name": "VCA Comp",
                          "starting_targets": {"Compression proxy (0–100)": s.comp}})
    if s.delay_mix:
        blocks.append({"name": "Digital Delay", "starting_targets": {
            "Time (ms)": s.delay_ms, "Feedback (%)": s.delay_feedback, "Mix (%)": s.delay_mix}})
    if s.reverb_mix:
        blocks.append({"name": "Hall", "starting_targets": {
            "Decay (s)": s.reverb_decay, "Mix (%)": s.reverb_mix}})
    if s.chorus_mix:
        blocks.append({"name": "Vintage Chorus", "starting_targets": {
            "Rate (Hz)": s.chorus_rate, "Mix (%)": s.chorus_mix}})
    # The Pedalboard chorus is applied after the entire AU, including stock post FX.
    native = {r["name"]: r for r in load_catalog()
              if r["kind"] == "device" and not r["required_plugin"]}
    for block in blocks:
        block["catalog_basis"] = native[block["name"]]["official_basis"]
    ported_names = {"Green 808": "Nolly Overdrive-1", "VCA Comp": "Nolly Compressor",
                    "Digital Delay": "Nolly Delay-2", "Hall": "Nolly Reverb"}
    ported = []
    for b in blocks:
        name = b["name"]
        mapped = (f"Nolly {s.amp}" if name == CHAINS[AMPS.index(s.amp)][0] else
                  f"Nolly Cab {AMPS.index(s.cab)+1} (M) & (ST)"
                  if name == CHAINS[AMPS.index(s.cab)][1] else ported_names.get(name, name))
        ported.append({k: v for k, v in b.items() if k not in
                       ("cortex_control_name", "observed_control_names", "catalog_basis")}
                      | {"name": mapped})
    licensed = {r["name"]: r for r in load_catalog()
                if r["kind"] == "device" or r["required_plugin"]}
    for b in ported:
        entry = licensed[b["name"]]
        b["required_plugin"] = entry["required_plugin"]
        b["catalog_basis"] = entry["official_basis"]
        if readback:
            name = b["name"]
            prefixes = {
                "Nolly Compressor": ("compressor_",),
                "Nolly Overdrive-1": ("overdrive_1_",),
                f"Nolly {s.amp}": (s.amp.lower()+"_amp_",),
                f"Nolly Cab {AMPS.index(s.cab)+1} (M) & (ST)":
                    ("cab_l_", s.cab.lower()+"_amp_cab_mic_l_type"),
                "Nolly Delay-2": ("delay_2_",),
                "Nolly Reverb": ("reverb_",),
            }.get(name, ())
            if prefixes:
                b["au_parameter_readbacks"] = {k: v for k, v in readback.items()
                                               if k.startswith(prefixes)
                                               and not (name == f"Nolly {s.amp}" and
                                                        ("_cab_" in k or "_eq_" in k))}
    return chain | {"preferred_licensed_blocks": ported,
                    "licensed_mapping_basis": ("QC 4.1.1 plugin catalog; linked amp/cab ordinal "
                                              "mapping, actual QC sound/dial parity unverified"),
                    "status": "pending_user_listening",
                    "basis": ("Nolly X/Pedalboard proxy; "
                              "QC acoustic and dial equivalence unverified"),
                    "notes": ["Use the Miyavi Telecaster DI and compare at matched output level.",
                              "Stock alternatives are unranked; no spreadsheet tone tags.",
                              "Mic distances and compression proxy are not physical QC values.",
                              "Adjust for pickup, input level and rig; no hardware control."]}


def choose_probe(reference: Audio, library: Path, duration: float, *,
                 reference_di_id: str | None = None,
                 excluded_hashes: frozenset[str] = frozenset()) -> tuple[Path, float]:
    """Rank library recordings; acoustic similarity does not establish independent provenance."""
    rows = json.loads(library.read_text())
    if reference_di_id is not None and any(
            not isinstance(row.get("id"), str) or not row["id"] for row in rows):
        raise ValueError("Every library row needs an id to exclude a reference DI by id")
    target = profile(reference)
    options = []
    for row in rows:
        if reference_di_id is not None and row["id"] == reference_di_id:
            continue
        path = Path(row["path"]).expanduser()
        if not path.is_absolute():
            path = library.parent/path
        if excluded_hashes and sha(path) in excluded_hashes:
            continue
        audio = read(path, 1., duration)
        if audio.shape[1] < round(duration*RATE):
            continue
        try:
            p = profile(audio)
        except ValueError:
            continue
        # Coarse midband/range distribution and dynamics; ignore high-end coloration.
        score = float(np.mean(np.abs(target["envelope"][2:7]-p["envelope"][2:7]))
                      + .3*np.mean(np.abs(target["dynamics"]-p["dynamics"])))
        options.append((score, str(path)))
    if not options:
        raise ValueError("No usable DI probes in library")
    return Path(min(options)[1]), 1.


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--di", type=Path, help="Own dry performance, preferably same part")
    parser.add_argument("--probe-library", type=Path,
                        help="JSON manifest of neutral DI recordings (or GUITAR_TONE_DI_LIBRARY)")
    parser.add_argument("--reference-di-id", help="Known original DI id in the probe library")
    parser.add_argument("--reference-di-sha256", help="Known original DI file SHA-256 to exclude")
    parser.add_argument("--model", type=Path, help="Optional v2 guitar_fx model JSON")
    parser.add_argument("--qc-lookup", type=Path,
                        help="Optional schema-1 measured QC capture manifest")
    parser.add_argument("--qc-lookup-input", help="Recorded DI id for QC lookup")
    parser.add_argument("--start", type=float, default=0.)
    parser.add_argument("--di-start", type=float, default=0.)
    parser.add_argument("--preserve-di-level", action="store_true",
                        help="Use the recorded input level of a calibrated own DI")
    parser.add_argument("--duration", type=float, default=4.)
    parser.add_argument("--budget", type=int, default=BUDGET)
    a = parser.parse_args()
    if a.di is None and a.probe_library is None and os.environ.get("GUITAR_TONE_DI_LIBRARY"):
        a.probe_library = Path(os.environ["GUITAR_TONE_DI_LIBRARY"])
    if (a.di is None) == (a.probe_library is None):
        parser.error("Supply either your own --di or --probe-library (not both)")
    if a.reference_di_id is not None and a.probe_library is None:
        parser.error("--reference-di-id requires --probe-library")
    if a.reference_di_sha256 is not None:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", a.reference_di_sha256):
            parser.error("--reference-di-sha256 must be a 64-digit hexadecimal SHA-256")
        a.reference_di_sha256 = a.reference_di_sha256.lower()
    if a.qc_lookup_input and not a.qc_lookup:
        parser.error("--qc-lookup-input requires --qc-lookup")
    if a.preserve_di_level and a.di is None:
        parser.error("--preserve-di-level requires your own DI")
    if not 1 <= a.duration <= 20 or min(a.start, a.di_start) < 0 or a.budget < 1:
        parser.error("Use 1–20 seconds, nonnegative starts and positive budget")
    ref = read(a.reference, a.start, a.duration)
    if ref.shape[1] < RATE:
        parser.error("Reference window must contain at least one second of audio")
    reference_hash = sha(a.reference)
    excluded_hashes = frozenset(h for h in (reference_hash, a.reference_di_sha256) if h)
    di_path, di_start = (a.di, a.di_start) if a.di else choose_probe(
        ref, a.probe_library, ref.shape[1]/RATE, reference_di_id=a.reference_di_id,
        excluded_hashes=excluded_hashes)
    di_hash = sha(di_path)
    if di_hash in excluded_hashes or di_path.resolve() == a.reference.resolve():
        parser.error("Reference file or known original DI cannot be the probe")
    dry = read(di_path, di_start, ref.shape[1]/RATE)
    frames = min(ref.shape[1], dry.shape[1])
    if frames < RATE:
        parser.error("Common reference/DI window must contain at least one second of audio")
    duration = frames/RATE
    ref = ref[:, :frames]
    di = prepare_di(dry[:, :frames], level=None if a.preserve_di_level else .12)
    model = json.loads(a.model.read_text()) if a.model else None
    prediction = estimate(a.reference, a.start, duration, model)
    initial = from_estimates(prediction)
    measured_lookup = None
    if a.qc_lookup:
        from guitar_tone_lookup import rank_captures

        measured_lookup = rank_captures(ref, a.qc_lookup, WEIGHTS, input_id=a.qc_lookup_input)
    renderer = Renderer()
    a.output.mkdir(parents=True, exist_ok=False)

    def render(audio: Audio, settings: Settings) -> Audio:
        return normalize(output_channels(renderer.render(audio, settings), ref), .1)

    baseline = render(di, initial)
    best, _, trace = search(ref, di, initial, render, WEIGHTS, a.budget)
    matched = render(di, best)
    best = renderer.actual_settings(best)
    all_parameters = {key: str(getattr(renderer.plugin, key))
                      for key in renderer.plugin.parameters}
    ref_audio = normalize(ref, .1)
    default_audio = normalize(output_channels(renderer.factory_audio(di), ref), .1)
    write(a.output/"reference.wav", ref_audio)
    write(a.output/"initial.wav", baseline)
    write(a.output/"matched.wav", matched)
    write(a.output/"default.wav", default_audio)
    receipt = {"source": str(a.reference), "source_sha256": reference_hash,
               "di": str(di_path), "di_sha256": di_hash, "di_start_s": di_start,
               "probe_mode": "own_di" if a.di else "library_di",
               "probe_independence": "unverified",
               "reference_di_exclusion": {"id": a.reference_di_id,
                                          "sha256": a.reference_di_sha256},
               "input_level_convention": "preserved" if a.preserve_di_level else "RMS 0.12",
               "output_channels": ref.shape[0],
               "audition_rms_dbfs": {name: float(20*np.log10(np.sqrt(np.mean(x*x))))
                                    for name, x in (("reference", ref_audio),
                                                    ("initial", baseline),
                                                    ("matched", matched),
                                                    ("default", default_audio))},
               "start_s": a.start, "duration_s": duration,
               "requested_duration_s": a.duration,
               "model_window_s": model.get("window_seconds") if model else None,
               "model_window_matches": (round(float(model["window_seconds"])*RATE) == frames
                                        if model and "window_seconds" in model else None),
               "model": str(a.model) if a.model else None,
               "model_sha256": sha(a.model) if a.model else None,
               "renderer": str(renderer.path),
               "renderer_binary_sha256": sha(renderer.path/"Contents"/"MacOS"/"Archetype Nolly X"),
               "weights": WEIGHTS, "budget": a.budget, "estimates": prediction,
               "initial": asdict(initial), "matched": asdict(best),
               "readback": renderer.readback, "trace": trace,
               "initial_loss": distance(profile(ref), profile(baseline), WEIGHTS),
               "matched_reload_loss": distance(profile(ref), profile(matched), WEIGHTS),
               "all_au_parameters": all_parameters,
               "factory_au_parameters": renderer.factory,
               "qc": qc_candidates(best, all_parameters | renderer.readback),
               "status": "pending_user_listening"}
    if measured_lookup is not None:
        rows, capture = measured_lookup
        write(a.output/"qc-lookup-best.wav", capture)
        receipt["measured_qc_lookup"] = {
            "manifest": str(a.qc_lookup), "manifest_sha256": sha(a.qc_lookup),
            "candidates": rows, "input_id": a.qc_lookup_input,
            "basis": "Fixed recorded DI capture; independence from reference is unverified. "
                     "No rendering of unmeasured stock QC settings or verified acoustic parity.",
        }
    (a.output/"match.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
