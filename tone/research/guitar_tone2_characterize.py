"""Measure the prerequisites for independent cabinet matching, using tuning DI only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard import load_plugin  # type: ignore[attr-defined]

from guitar_fx import Audio
from guitar_tone_features import RATE, distance, profile
from guitar_tone_match import prepare_di, read, sha, write
from research.guitar_tone_evaluate import EVAL_WEIGHTS

PLUGINS = Path("/Library/Audio/Plug-Ins/Components")
MARK = RATE // 4
GATE = .02


def configure(plugin: Any, values: dict[str, Any]) -> dict[str, Any]:
    for key, value in values.items():
        if key not in plugin.parameters:
            raise ValueError(f"Missing AU parameter: {key}")
        setattr(plugin, key, value)
    actual = {}
    for key, value in values.items():
        got = getattr(plugin, key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if abs(float(got) - value) > .51:
                raise ValueError(f"AU readback mismatch: {key}: {got}, requested {value}")
            actual[key] = float(got)
        else:
            if str(got) != str(value):
                raise ValueError(f"AU readback mismatch: {key}: {got}, requested {value}")
            actual[key] = value
    return actual


def render(plugin: Any, audio: Audio) -> Audio:
    padded = np.pad(audio, ((0, 0), (RATE // 2, 0)))
    y = np.asarray(plugin(padded, RATE, reset=True)[:, RATE // 2:], np.float32)
    if not np.isfinite(y).all() or np.max(np.abs(y)) < 1e-7:
        raise ValueError("Silent or nonfinite AU response")
    return y


def neutral(plugin: Any) -> None:
    values: dict[str, Any] = {key: False for key in plugin.parameters
              if key.endswith("_active") and not key.startswith("multivoicer_voice_")}
    values.update(active_amp_section=False, active_cab_section=False,
                  active_eq_section=False, input_gain=0., output_gain=0.)
    for key in ("active_wah_section", "active_multivoicer_section"):
        if key in plugin.parameters:
            values[key] = False
    configure(plugin, values)


def impulse(amplitude: float) -> Audio:
    x = np.zeros((2, RATE), np.float32)
    x[:, MARK] = amplitude
    return x


def convolve(audio: Audio, ir: np.ndarray) -> Audio:
    n = audio.shape[-1]
    size = 1 << (n + len(ir) - 2).bit_length()
    return np.asarray(np.fft.irfft(np.fft.rfft(audio, size) * np.fft.rfft(ir, size),
                                  size)[..., :n], np.float32)


def score(a: Audio, b: Audio) -> float:
    return distance(profile(a), profile(b), EVAL_WEIGHTS)


def equivalence(prior: Path, out: Path) -> None:
    # The first controlled tuning item is declared in PR55's original split.
    split = prior / "revision2/split.json"
    row = next(r for r in json.loads(split.read_text())
               if r["split"] == "tune" and r["domain"] == "controlled")
    source = Path(row["source"])
    if sha(source) != row["source_sha256"]:
        raise ValueError("Tuning source checksum mismatch")
    di = prepare_di(read(source, row["source_start"], 3.), tail=1.)
    write(out / "di.wav", di)
    path = PLUGINS / "Archetype Nolly X.component"
    binary = path / "Contents/MacOS/Archetype Nolly X"
    plugin = load_plugin(str(path))
    neutral(plugin)
    bypass = render(plugin, impulse(.5))
    write(out / "bypass.wav", bypass)
    rows: list[dict[str, Any]] = []
    for amp in ("Clean", "Rhythm"):
        prefix = amp.lower() + "_amp"
        for cab in ("Crunch", "Lead"):
            for mic in ("Dynamic 57", "Ribbon 121"):
                values = dict(active_amp_section=True, active_cab_section=False,
                              amp_cab_linked=True, amp_type=amp, cab_type_unlinked=cab,
                              cab_l_active=True, cab_r_active=False, cab_l_level=0.,
                              cab_l_pan="C", cab_l_phase=False, cab_l_position=.4,
                              cab_l_distance=.33)
                values.update({prefix + "_gain": 55., prefix + "_bass": 50.,
                               prefix + "_treble": 50.,
                               cab.lower() + "_amp_cab_mic_l_type": mic})
                actual = configure(plugin, values)
                a = render(plugin, di)
                actual.update(configure(plugin, {"active_cab_section": True}))
                direct = render(plugin, di)
                repeat = render(plugin, di)
                configure(plugin, {"active_amp_section": False})
                y = render(plugin, impulse(.5))
                y2 = render(plugin, impulse(.05))
                ir = y.mean(axis=0)[MARK:MARK + 1024] / .5
                external = convolve(a, ir)
                tag = f"{amp}-{cab}-{mic.replace(' ', '-')}"
                for name, audio in (("A", a), ("direct", direct), ("repeat", repeat),
                                    ("cab-impulse", y), ("external", external)):
                    write(out / f"{tag}-{name}.wav", audio)
                lin = float(np.max(np.abs(y - 10*y2)) / np.max(np.abs(y)))
                result = dict(amp=amp, cab=cab, mic=mic, distance=score(direct, external),
                              repeat_distance=score(direct, repeat), linearity_error=lin,
                              readback=actual)
                rows.append(result)
                print({k: v for k, v in result.items() if k != "readback"}, flush=True)
    receipt = dict(split_hash=sha(split), source=str(source), source_sha256=sha(source),
                   plugin_sha256=sha(binary), gate=GATE, rows=rows,
                   passed=all(r["distance"] <= GATE for r in rows))
    (out / "equivalence.json").write_text(json.dumps(receipt, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    equivalence(args.prior, args.output)


if __name__ == "__main__":
    main()
