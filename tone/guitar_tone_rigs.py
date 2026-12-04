"""Measured cabinet and EQ assets and explicit offline AU hosts for guitar matching."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard import load_plugin  # type: ignore[attr-defined]

from guitar_fx import Audio
from guitar_tone_features import RATE
from guitar_tone_match import sha

PLUGINS = Path("/Library/Audio/Plug-Ins/Components")
PLUGIN_NAMES = {"nolly": "Nolly", "cory": "Cory Wong", "tim": "Tim Henson"}
CAB_PREFIXES = {
    "nolly": {a: a.lower() + "_amp" for a in ("Clean", "Crunch", "Rhythm", "Lead")},
    "cory": {"Funk": "d_i_funk_console", "Clean": "the_clean_machine", "Snob": "the_amp_snob"},
    "tim": {"Cherubs": "cherubs_amp", "Pink": "pink_amp"},
}
EQ_PREFIX = "clean_amp_eq_"
EQ_LAYOUT = "Original"
EQ_FREQUENCIES = np.fft.rfftfreq(16384, 1 / RATE)
EDGES = np.array([80, 140, 220, 350, 550, 850, 1300, 2000, 3000, 4500, 6500, 9500, 14000])
HPFS = (20., 100.)
LPFS = (20000., 8000., 5000., 3500.)
POSITIONS = (0., .2, .4, .6, .8, 1.)
DISTANCES = (0., .33, .67, 1.)
POSITION_STEPS = 10
DISTANCE_STEPS = 6
LINEARITY_LIMIT = 1e-4


@dataclass(frozen=True)
class Family:
    plugin: str
    amp: str
    gain: str
    bass: str
    treble: str
    comp: str
    drive: str
    switches: tuple[tuple[str, Any], ...] = ()


FAMILIES: dict[str, Family] = {}
for amp, prefix in CAB_PREFIXES["nolly"].items():
    FAMILIES[f"nolly:{amp}"] = Family("nolly", amp, prefix+"_gain", prefix+"_bass",
                                     prefix+"_treble", "compressor", "overdrive_1")
for amp, prefix in CAB_PREFIXES["cory"].items():
    FAMILIES[f"cory:{amp}"] = Family(
        "cory", amp, prefix+("_tube_sat" if amp == "Funk" else "_volume"),
        prefix+("_lows" if amp == "Funk" else "_bass"),
        prefix+("_highs" if amp == "Funk" else "_treble"),
        "the_4th_position_comp", "the_tuber",
        (("the_amp_snob_drive", False),) if amp == "Snob" else ())
FAMILIES["cory:Snob+drive"] = Family(
    "cory", "Snob", "the_amp_snob_volume", "the_amp_snob_bass", "the_amp_snob_treble",
    "the_4th_position_comp", "the_tuber", (("the_amp_snob_drive", True),))
for name, amp in (("Roses", "Roses"), ("Cherubs I", "Cherubs"),
                  ("Cherubs II", "Cherubs"), ("Pink", "Pink")):
    prefix = amp.lower()+"_amp"
    FAMILIES[f"tim:{name}"] = Family(
        "tim", amp, prefix+"_gain", prefix+"_bass", prefix+"_treble", "compressor", "overdrive",
        (("cherubs_amp_channel", "Channel "+name.split()[-1]),) if amp == "Cherubs" else ())


def plugin_path(key: str) -> Path:
    return PLUGINS / f"Archetype {PLUGIN_NAMES[key]} X.component"


def plugin_hashes() -> dict[str, str]:
    return {k: sha(plugin_path(k) / "Contents/MacOS" / f"Archetype {v} X")
            for k, v in PLUGIN_NAMES.items()}


def configure(plugin: Any, values: dict[str, Any], *, raw_mic: float | None = None
              ) -> dict[str, Any]:
    for key, value in values.items():
        if key not in plugin.parameters:
            raise ValueError(f"Missing AU parameter: {key}")
        if key.endswith("_cab_mic_l_type") and raw_mic is not None:
            plugin.parameters[key].raw_value = raw_mic
        elif key.endswith("_cab_mic_l_type") or getattr(plugin, key) != value:
            # Nolly has duplicate displayed mic names at different raw settings.
            # A named request must select its canonical string-mapped member explicitly.
            setattr(plugin, key, value)
    actual = {}
    for key, value in values.items():
        got = getattr(plugin, key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            tolerance = (2. if key == "delay_2_time" else
                         .006 if key in ("cab_l_position", "cab_l_distance") else .51)
            if abs(float(got) - value) > tolerance:
                raise ValueError(f"AU readback mismatch: {key}: {got}, requested {value}")
            actual[key] = float(got)
        else:
            if str(got) != str(value):
                raise ValueError(f"AU readback mismatch: {key}: {got}, requested {value}")
            actual[key] = value
    return actual


class SilentRenderError(ValueError):
    """A rendered candidate is silent or nonfinite and cannot be scored."""


def render(plugin: Any, audio: Audio, readback: dict[str, Any] | None = None) -> Audio:
    padded = np.pad(audio, ((0, 0), (RATE // 2, 0)))
    result = np.asarray(plugin(padded, RATE, reset=True)[:, RATE // 2:], np.float32)
    if not np.isfinite(result).all() or np.max(np.abs(result)) < 1e-7:
        raise SilentRenderError("Silent or nonfinite AU response")
    for key, value in (readback or {}).items():
        if isinstance(value, float):
            unchanged = abs(float(getattr(plugin, key)) - value) <= 1e-6
        else:
            unchanged = str(getattr(plugin, key)) == str(value)
        if not unchanged:
            raise ValueError(f"AU state changed during render: {key}")
    return result


def neutral_values(plugin: Any) -> dict[str, Any]:
    values: dict[str, Any] = {key: False for key in plugin.parameters
              if key.endswith("_active") and not key.startswith("multivoicer_voice_")}
    values.update(active_amp_section=False, active_cab_section=False,
                  active_eq_section=False, input_gain=0., output_gain=0., transpose="0 st")
    for key in ("active_wah_section", "active_multivoicer_section"):
        if key in plugin.parameters:
            values[key] = False
    return values


def amp_values(plugin: Any, rig: Any) -> dict[str, Any]:
    f = FAMILIES[rig.family]
    bass = rig.bass if f.amp != "Funk" else (rig.bass - 50.) * .24
    treble = rig.treble if f.amp != "Funk" else (rig.treble - 50.) * .24
    values = neutral_values(plugin)
    values.update(active_amp_section=True, amp_type=f.amp, output_gain=-8.)
    values.update({f.gain: rig.gain, f.bass: bass, f.treble: treble,
                   f.comp+"_active": bool(rig.comp), f.comp+"_compression": rig.comp,
                   f.drive+"_active": bool(rig.drive), f.drive+"_drive": rig.drive})
    values.update(f.switches)
    if f.plugin == "nolly":
        values.update(compressor_level=50., compressor_attack="Smooth",
                      overdrive_1_level=61., overdrive_1_tone=50., overdrive_1_bright=True)
    elif f.plugin == "cory":
        values.update(the_4th_position_comp_volume=50., the_4th_position_comp_blend=100.,
                      the_4th_position_comp_tone=50., the_tuber_tone=50., the_tuber_level=50.)
    else:
        values.update(compressor_level=50., compressor_attack="Fast",
                      overdrive_tone=50., overdrive_level=50.)
    return values


class AmpHost:
    def __init__(self) -> None:
        self.instances: dict[str, Any] = {}
        self.readback: dict[str, Any] = {}

    def plugin(self, key: str) -> Any:
        if key not in self.instances:
            self.instances[key] = load_plugin(str(plugin_path(key)))
        return self.instances[key]

    def invalidate(self, family: str) -> None:
        self.instances.pop(FAMILIES[family].plugin, None)

    def render(self, di: Audio, rig: Any) -> Audio:
        plugin = self.plugin(FAMILIES[rig.family].plugin)
        self.readback = configure(plugin, amp_values(plugin, rig))
        return render(plugin, di, self.readback)


def eq_values(key: str, amp: str, gains: tuple[float, ...], hpf: float, lpf: float,
              plugin: Any) -> dict[str, Any]:
    if key == "nolly":
        prefix = amp.lower() + "_amp_eq_"
    elif key == "cory":
        prefix = CAB_PREFIXES[key][amp] + "_eq_"
    else:
        prefix = amp.lower() + "_eq_"
    bands = (("65_hz", "125_hz", "250_hz", "500_hz", "1_khz", "2_khz", "4_khz",
              "8_khz", "16_khz") if key == "cory" else tuple(f"band_{i}" for i in range(1, 10)))
    values: dict[str, Any] = {prefix+"active": True, "active_eq_section": True}
    values.update({prefix+band: float(gain) for band, gain in zip(bands, gains, strict=True)})
    if key == "nolly":
        values[prefix+"type"] = EQ_LAYOUT
    if key == "tim":
        def nearest(name: str, hz: float, off: bool) -> Any:
            if off:
                return "OFF"
            choices = plugin.parameters[prefix+name].valid_values
            return min((v for v in choices if v != "OFF"), key=lambda v: abs(
                float(v.split()[0]) * (1000 if "kHz" in v else 1) - hz))
        values[prefix+"hpf"] = nearest("hpf", hpf, hpf == HPFS[0])
        values[prefix+"lpf"] = nearest("lpf", lpf, lpf == LPFS[0])
    else:
        values[prefix+"high_pass"] = hpf
        values[prefix+"low_pass"] = lpf
    return values


class PostHost:
    def __init__(self) -> None:
        self.plugin: Any = None
        self.readback: dict[str, Any] = {}

    def invalidate(self) -> None:
        self.plugin = None

    def instance(self) -> Any:
        if self.plugin is None:
            self.plugin = load_plugin(str(plugin_path("nolly")))
        return self.plugin

    def render(self, audio: Audio, rig: Any, *, model_eq: bool = False) -> Audio:
        use_eq = not model_eq and (any(rig.eq) or rig.hpf != HPFS[0] or rig.lpf != LPFS[0])
        if not (use_eq or rig.delay_mix or rig.reverb_mix):
            self.readback = {}
            return audio
        p = self.instance()
        values = neutral_values(p)
        values.update(amp_type="Clean", delay_2_active=bool(rig.delay_mix),
                      delay_2_sync="Free", delay_2_time=rig.delay_ms,
                      delay_2_feedback=rig.delay_feedback, delay_2_mix=rig.delay_mix,
                      reverb_active=bool(rig.reverb_mix), reverb_mix=rig.reverb_mix,
                      reverb_decay=min(p.parameters["reverb_decay"].valid_values,
                                       key=lambda v: abs(float(v.rstrip("s"))-rig.reverb_decay)))
        if use_eq:
            values.update(eq_values("nolly", "Clean", rig.eq, rig.hpf, rig.lpf, p))
        self.readback = configure(p, values)
        return render(p, audio, self.readback)


def cab_values(key: str, cab: str, mic: str, position: float, distance: float,
               *, select_amp: bool = False) -> dict[str, Any]:
    values: dict[str, Any] = dict(active_cab_section=True, cab_l_active=True, cab_r_active=False,
                                  cab_l_level=0., cab_l_pan="C", cab_l_phase=False,
                                  cab_l_position=position, cab_l_distance=distance)
    if key == "tim" or select_amp:
        values["amp_type"] = cab
    if key != "tim":
        values.update(amp_cab_linked=True, cab_type_unlinked=cab)
    values[CAB_PREFIXES[key][cab]+"_cab_mic_l_type"] = mic
    return values


def impulse(amplitude: float, length: int = 4096) -> Audio:
    x = np.zeros((2, length), np.float32)
    x[:, 1024] = amplitude
    return x


def convolve(audio: Audio, ir: np.ndarray) -> Audio:
    n = audio.shape[-1]
    size = 1 << (n + len(ir) - 2).bit_length()
    return np.asarray(np.fft.irfft(np.fft.rfft(audio, size) * np.fft.rfft(ir, size),
                                  size)[..., :n], np.float32)


def mic_raw_value(plugin: Any, values: dict[str, Any]) -> float:
    key = next(k for k in values if k.endswith("_cab_mic_l_type"))
    return float(plugin.parameters[key].raw_value)


def cab_impulse(plugin: Any, values: dict[str, Any], raw_mic: float | None = None
                ) -> tuple[np.ndarray, float]:
    actual = configure(plugin, values, raw_mic=raw_mic)
    # The first buffer after a new cab state can have unsettled latency compensation.
    render(plugin, impulse(.5), actual)
    a = render(plugin, impulse(.5), actual)
    b = render(plugin, impulse(.05), actual)
    error = float(np.max(np.abs(a - 10*b)) / np.max(np.abs(a)))
    if error > LINEARITY_LIMIT:
        raise ValueError(f"Cab response not linear: {error}")
    # Pedalboard compensates AU latency; the measured cabinet begins at the impulse mark.
    return np.asarray(a.mean(axis=0)[1024:2048] / .5, np.float32), error


def eq_measure(plugin: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    configure(plugin, neutral_values(plugin) | {"amp_type": "Clean"})

    def response(g: tuple[float, ...], hp: float = HPFS[0], lp: float = LPFS[0]) -> np.ndarray:
        actual = configure(plugin, eq_values("nolly", "Clean", g, hp, lp, plugin))
        audio = render(plugin, impulse(.25, 16384), actual)
        return 20*np.log10(np.maximum(np.abs(np.fft.rfft(audio.mean(axis=0)))/.25, 1e-9))

    zero = (0.,)*9
    flat = response(zero)
    curves = np.empty((9, 4, flat.size), np.float64)
    for band in range(9):
        for j, gain in enumerate((-12., -6., 6., 12.)):
            g = list(zero)
            g[band] = gain
            curves[band, j] = response(tuple(g)) - flat
    hp = np.array([response(zero, h) - flat for h in HPFS])
    lp = np.array([response(zero, lp=low) - flat for low in LPFS])
    slope = np.sum(curves * np.array([-12., -6., 6., 12.])[None, :, None], axis=1)/360.
    mask = (EQ_FREQUENCIES >= 80) & (EQ_FREQUENCIES <= 14000)
    trial = (0., 4., 0., -5., 0., 6., 0., 0., 0.)
    residual = response(trial) - flat - np.asarray(trial)@slope
    receipt = {
        "layout": EQ_LAYOUT, "flat_max_db": float(np.max(np.abs(flat[mask]))),
        "model_max_db": float(np.max(np.abs(residual[mask]))),
        "model_mean_db": float(np.mean(np.abs(residual[mask]))),
        "slope_fit_max_db": float(np.max(np.abs((curves-slope[:, None, :] *
            np.array([-12., -6., 6., 12.])[None, :, None])[:, :, mask]))),
    }
    return slope, hp, lp, receipt


@dataclass
class CabLibrary:
    irs: np.ndarray
    rows: list[dict[str, Any]]
    slopes: np.ndarray
    hp: np.ndarray
    lp: np.ndarray
    metadata: dict[str, Any]

    @classmethod
    def load(cls, path: Path) -> CabLibrary:
        with np.load(path, allow_pickle=False) as asset:
            metadata = json.loads(str(asset["metadata"]))
            if (metadata.get("plugin_hashes") != plugin_hashes()
                    or metadata.get("linearity_checked") is not True
                    or metadata.get("max_linearity_error", float("inf")) > LINEARITY_LIMIT
                    or metadata.get("eq_layout") != EQ_LAYOUT
                    or metadata.get("raw_mic_members") is not True):
                raise ValueError("Missing or incompatible plugin, linearity or EQ metadata")
            irs = asset["irs"]
            rows = json.loads(str(asset["rows"]))
            slopes, hp, lp = (asset[k] for k in ("slopes", "hp", "lp"))
            if (irs.shape != (len(rows), 1024) or slopes.shape != (9, len(EQ_FREQUENCIES))
                    or hp.shape != (len(HPFS), len(EQ_FREQUENCIES))
                    or lp.shape != (len(LPFS), len(EQ_FREQUENCIES))
                    or not all(np.isfinite(a).all() for a in (irs, slopes, hp, lp))):
                raise ValueError("Malformed cabinet or EQ asset")
            return cls(irs, rows, slopes, hp, lp, metadata)

    def eq_response(self, gains: tuple[float, ...], hpf: float, lpf: float) -> np.ndarray:
        return np.asarray(np.asarray(gains)@self.slopes + self.hp[HPFS.index(hpf)]
                          + self.lp[LPFS.index(lpf)])


def fit_eq(matrix: np.ndarray, residual: np.ndarray, ridge: float) -> tuple[float, ...]:
    if np.isinf(ridge):
        return (0.,)*int(matrix.shape[1])
    if ridge < 0:
        raise ValueError("Negative ridge strength")
    gains = np.linalg.lstsq(np.vstack((matrix, np.sqrt(ridge)*np.eye(matrix.shape[1]))),
                           np.concatenate((residual, np.zeros(matrix.shape[1]))), rcond=None)[0]
    return tuple(float(v) for v in np.clip(gains, -12., 12.))


def paired_cab_impulse(plugin: Any, values: dict[str, Any], pre: int = 4800,
                       raw_mic: float | None = None) -> tuple[np.ndarray, float]:
    """Two separated impulses share the same settled AU state."""
    actual = configure(plugin, values, raw_mic=raw_mic)
    selected_raw = mic_raw_value(plugin, values)
    x = np.zeros((2, 8192), np.float32)
    x[:, 2048], x[:, 4096] = .5, .05
    y = np.asarray(plugin(np.pad(x, ((0, 0), (pre, 0))), RATE, reset=True)[:, pre:],
                   np.float32)
    a, b = y[:, 2048:3072], y[:, 4096:5120]
    if not np.isfinite(y).all() or np.max(abs(a)) < 1e-7:
        raise ValueError("Silent or nonfinite cabinet")
    error = float(np.max(abs(a-10*b))/np.max(abs(a)))
    if error > LINEARITY_LIMIT:
        raise ValueError(f"Cab response not linear: {error} / {values}")
    for key, value in actual.items():
        got = getattr(plugin, key)
        unchanged = (abs(float(got)-value) <= 1e-6 if isinstance(value, float)
                     else str(got) == str(value))
        if not unchanged:
            raise ValueError(f"Cab state changed during render: {key}")
    if abs(mic_raw_value(plugin, values)-selected_raw) > 1e-6:
        raise ValueError("Cab raw microphone state changed during render")
    return np.asarray(a.mean(axis=0)*2, np.float32), error


def build_cab(key: str, cab: str, positions: tuple[float, ...], distances: tuple[float, ...],
              part_dir: Path) -> Path:
    plugin: Any = load_plugin(str(plugin_path(key)))
    configure(plugin, neutral_values(plugin))
    eq = eq_measure(plugin) if (key, cab) == ("nolly", "Clean") else None
    configure(plugin, neutral_values(plugin))
    rows: list[dict[str, Any]] = []
    irs = []
    prefix = CAB_PREFIXES[key][cab]
    # Nolly exposes two audibly different sets with the same display labels.
    # Measure every non-custom raw state rather than collapsing named duplicates.
    param = plugin.parameters[prefix+"_cab_mic_l_type"]
    mics = [(str(label), float((lo+hi)/2), float(lo), float(hi))
            for (lo, hi), label in param.ranges.items() if label != "Custom IR"]
    for mic, raw, lo, hi in mics:
        for position in positions:
            for dist in distances:
                values = cab_values(key, cab, mic, position, dist, select_amp=True)
                if not rows:
                    # Initial cab-enable changes the host's latency compensation.
                    cab_impulse(plugin, values, raw)
                # 100 ms pre-roll was verified against isolated impulses in all plugins.
                ir, error = paired_cab_impulse(plugin, values, raw_mic=raw)
                actual_raw = mic_raw_value(plugin, values)
                if not lo-.001 <= actual_raw <= hi+.001:
                    raise ValueError(f"Wrong raw mic member: {mic} {actual_raw}")
                rows.append(dict(cab=f"{key}:{cab}", mic=mic, mic_raw=actual_raw,
                                 position=position, distance=dist, linearity_error=error))
                irs.append(ir)
        print(f"{key}:{cab} / {mic} / raw {raw:.4f}: {len(rows)} IRs", flush=True)
    path = part_dir/f"{key}-{cab}.npz"
    arrays: dict[str, Any] = {} if eq is None else dict(slopes=eq[0], hp=eq[1], lp=eq[2],
                                        eq_receipt=json.dumps(eq[3]))
    np.savez_compressed(path, rows=json.dumps(rows), irs=np.asarray(irs, np.float32), **arrays)
    return path


def build_cab_library(path: Path,
                      positions: tuple[float, ...] = tuple(np.linspace(0, 1, POSITION_STEPS+1)),
                      distances: tuple[float, ...] = tuple(np.linspace(0, 1, DISTANCE_STEPS+1)),
                      workers: int = 1) -> None:
    if path.exists():
        raise FileExistsError(path)
    part_dir = path.with_suffix(".parts")
    part_dir.mkdir(exist_ok=False)
    tasks = [(key, cab) for key, cabs in CAB_PREFIXES.items() for cab in cabs]
    if workers == 1:
        for key, cab in tasks:
            build_cab(key, cab, positions, distances, part_dir)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(build_cab, key, cab, positions, distances, part_dir)
                    for key, cab in tasks]
            for job in as_completed(jobs):
                print("Completed", job.result(), flush=True)
    rows: list[dict[str, Any]] = []
    irs = []
    for key, cab in tasks:
        with np.load(part_dir/f"{key}-{cab}.npz", allow_pickle=False) as part:
            rows.extend(json.loads(str(part["rows"])))
            irs.append(part["irs"])
            if (key, cab) == ("nolly", "Clean"):
                slopes, hp, lp = (part[k] for k in ("slopes", "hp", "lp"))
                eq_receipt = json.loads(str(part["eq_receipt"]))
    max_error = max(row["linearity_error"] for row in rows)
    rows.append(dict(cab="none", mic="none", mic_raw=None, position=0., distance=0.,
                     linearity_error=0.))
    identity = np.zeros((1, 1024), np.float32)
    identity[0, 0] = 1.
    irs.append(identity)
    metadata = dict(plugin_hashes=plugin_hashes(), linearity_checked=True,
                    max_linearity_error=max_error, eq_layout=EQ_LAYOUT, eq_measurement=eq_receipt,
                    positions=positions, distances=distances, rate=RATE,
                    impulse_method="settled paired pulses, 100 ms pre-roll",
                    raw_mic_members=True)
    np.savez_compressed(path, irs=np.concatenate(irs), rows=json.dumps(rows), slopes=slopes,
                        hp=hp, lp=lp, metadata=json.dumps(metadata))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build-cabs",))
    parser.add_argument("output", type=Path)
    parser.add_argument("--position-steps", type=int, default=POSITION_STEPS)
    parser.add_argument("--distance-steps", type=int, default=DISTANCE_STEPS)
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2, 3, 4))
    args = parser.parse_args()
    if min(args.position_steps, args.distance_steps) < 1:
        parser.error("Position and distance steps must be positive")
    build_cab_library(args.output, tuple(np.linspace(0, 1, args.position_steps+1)),
                      tuple(np.linspace(0, 1, args.distance_steps+1)), args.workers)


if __name__ == "__main__":
    main()
