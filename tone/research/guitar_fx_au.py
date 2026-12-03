"""Cross-renderer checks with installed Neural DSP Audio Units and exact parameter readbacks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard import load_plugin  # type: ignore[attr-defined]
from pedalboard.io import AudioFile

from guitar_fx import features, read_audio
from research.guitar_fx_evaluate import evaluate, normalize

PLUGINS: dict[str, dict[str, Any]] = {
    "Nolly": {
        "disable": ["gate_active", "doubler_active", "compressor_active",
                    "overdrive_1_active", "overdrive_2_active", "delay_1_active",
                    "delay_2_active", "reverb_active", "room_l_active", "room_r_active"],
        "base": {"amp_type": "Clean", "clean_amp_gain": 25.},
        "cases": [
            ({}, {}),
            ({"compressor_active": True, "compressor_compression": 70.}, {"compression": "on"}),
            ({"overdrive_1_active": True, "overdrive_1_drive": 70.}, {"drive": "overdrive"}),
        ],
    },
    "Cory Wong": {
        "disable": ["gate_active", "doubler_active", "the_postal_service_active",
                    "the_4th_position_comp_active", "the_tuber_active",
                    "the_big_rig_overdrive_active", "the_80s_chorus_active",
                    "delay_y_y_active", "the_wash_active", "room_l_active", "room_r_active"],
        "base": {},
        "cases": [
            ({}, {}),
            ({"the_4th_position_comp_active": True,
              "the_4th_position_comp_compression": 70.}, {"compression": "on"}),
            ({"the_80s_chorus_active": True, "the_80s_chorus_mix": 60.,
              "the_80s_chorus_rate": 2.0}, {"modulation": "chorus", "mod_rate_hz": 2.}),
        ],
    },
    "John Mayer": {
        "disable": ["gate_active", "doubler_active", "justa_boost_active",
                    "antelope_filter_active", "halfman_od_active", "tealbreaker_active",
                    "millipede_delay_active", "spring_reverb_active", "harmonic_tremolo_active",
                    "smooth_operator_compressor_active", "headroom_hero_compressor_active",
                    "signature_83_compressor_active", "three_in_one_compressor_active",
                    "post_fx_section_active", "room_l_active", "room_r_active"],
        "base": {},
        "cases": [
            ({}, {}),
            ({"harmonic_tremolo_active": True, "harmonic_tremolo_sync": False,
              "harmonic_tremolo_intensity": 80., "harmonic_tremolo_speed": 3.},
             {"modulation": "tremolo", "mod_rate_hz": 3.}),
            ({"millipede_delay_active": True, "millipede_delay_time": 240.,
              "millipede_delay_feedback": 45., "millipede_delay_blend": 40.},
             {"delay": "on", "delay_ms": 240., "delay_feedback": .45, "delay_mix": .4}),
        ],
    },
    "Tim Henson": {
        "disable": ["gate_active", "doubler_active", "boost_active", "compressor_active",
                    "overdrive_active", "active_multivoicer_section", "chorus_active",
                    "delay_active", "reverb_active", "room_l_active", "room_r_active"],
        "base": {},
        "cases": [
            ({}, {}),
            ({"chorus_active": True, "chorus_mix": 80.}, {"modulation": "chorus"}),
            ({"compressor_active": True, "compressor_compression": 70.}, {"compression": "on"}),
        ],
    },
}


def render(root: Path, name: str) -> None:
    config: dict[str, Any] = PLUGINS[name]
    folder = root/"au"
    folder.mkdir(exist_ok=True)
    path = Path(f"/Library/Audio/Plug-Ins/Components/Archetype {name} X.component")
    plugin: Any = load_plugin(str(path))
    rows = []
    manifest = json.loads((root/"data/guitarset/manifest.json").read_text())
    inputs = [r for r in manifest if r["split"] == "test"]
    for case, (settings, updates) in enumerate(config["cases"]):
        values = {key: False for key in config["disable"]}
        values.update(config["base"])
        values.update(settings)
        for key, value in values.items():
            if key not in plugin.parameters:
                raise ValueError(f"Missing parameter: {key}")
            setattr(plugin, key, value)
        actual = {key: getattr(plugin, key) for key in values}
        for key, value in values.items():
            if isinstance(value, float):
                if abs(actual[key]-value) > 1.:
                    raise ValueError(
                        f"Unexpected readback: {key} {actual[key]} != {value}"
                    )
            elif actual[key] != value:
                raise ValueError(f"Unexpected readback: {key} {actual[key]} != {value}")
        truth: dict[str, Any] = dict(
            drive="none", compression="none", modulation="none", delay="none",
            reverb="none", wah="none", pitch="none"
        )
        truth.update(updates)
        if "delay_ms" in truth:
            truth["delay_ms"] = float(actual["millipede_delay_time"])
            truth["delay_feedback"] = float(actual["millipede_delay_feedback"])/100
            truth["delay_mix"] = float(actual["millipede_delay_blend"])/100
        if "mod_rate_hz" in truth:
            truth["mod_rate_hz"] = float(actual[
                "the_80s_chorus_rate" if name == "Cory Wong" else "harmonic_tremolo_speed"])
        for item in (inputs[0], inputs[10]):
            with AudioFile(item["path"]).resampled_to(48000) as f:
                f.seek(48000)
                dry = f.read(8*48000)
            dry = np.pad(dry, ((0, 0), (0, 2*48000)))
            dry = normalize(dry, .12)
            result = plugin(np.repeat(dry, 2, axis=0), 48000, reset=True)
            result = normalize(result, .1)
            dest = folder/f"{name.replace(' ', '_')}-{case}-{item['id']}.wav"
            with AudioFile(str(dest), "w", 48000, result.shape[0]) as f:
                f.write(result)
            vector, m = features(read_audio(dest, 0, 10))
            rows.append({"id": dest.stem, "source": item["id"], "case": str(case),
                         "truth": dict(truth), "path": str(dest), "features": vector,
                         "measurements": m, "readbacks": actual,
                         "all_parameters": {key: getattr(plugin, key)
                                            for key in plugin.parameters}})
            print(name, case, item["id"], flush=True)
        (folder/f"{name}.json").write_text(json.dumps(rows, indent=2, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--plugin", choices=list(PLUGINS))
    args = parser.parse_args()
    if args.plugin:
        render(args.root, args.plugin)
    else:
        folder = args.root/"au"
        rows = [r for p in PLUGINS if (folder/f"{p}.json").exists()
                for r in json.loads((folder/f"{p}.json").read_text())]
        evaluate(rows, json.loads((args.root/"guitar_fx_model.json").read_text()), folder, "au")


if __name__ == "__main__":
    main()
