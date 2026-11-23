"""Build MiniFreak V presets and render previews for tone sets."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from zipfile import ZipFile

from tone_common import shifted

from minifreak_lab.audio import load_native, render, verify_changes
from minifreak_lab.exchange import write_mnfx
from minifreak_lab.presets import Preset, read_preset

ARTURIA = Path("/Library/Arturia/Presets/MiniFreak V/Factory/Factory")
SYNTH_TEMPLATES = {
    "pad": ("Geiz Pad", 0.33, 0.34, 62),
    "pluck": ("Crusty Pluck", 0.02, 0.13, 65),
    "bass": ("Wide Bass", 0.02, 0.15, 43),
    "lead": ("Daft Lead", 0.06, 0.18, 67),
    "bell": ("Belledonne", 0.02, 0.32, 68),
    "organ": ("Chapel Organ", 0.04, 0.17, 65),
    "strings": ("On The Edge", 0.30, 0.36, 68),
}


def build_synth(spec: dict[str, Any], cutoff: float, folder: Path) -> None:
    settings = dict(spec["settings"])
    settings["Vcf_Cutoff"] = shifted(settings["Vcf_Cutoff"], cutoff)
    source = read_preset(Path(spec["source"]))
    preset = source.change(settings, name=spec["name"])
    target = folder / (preset.name + ".mnfx")
    write_mnfx(target, preset)
    with ZipFile(target) as archive:
        exported = Preset.parse(archive.read(archive.namelist()[0]))
    plugin = load_native(exported)
    verify_changes(plugin, settings)
    render(plugin, target.with_suffix(".wav"), note=spec["note"])


def save_synth(
    target: Path,
    label: str,
    tone: dict[str, str],
    high: float,
    dynamics: float,
    profile: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    timbre = tone.get("timbre")
    if profile and not timbre:
        specs = list(profile["synth"].values())
    else:
        template, attack, release, note = SYNTH_TEMPLATES[
            timbre or ("pluck" if dynamics > 10 else "pad")
        ]
        specs = [
            {
                "name": label,
                "source": str(ARTURIA / template),
                "note": note,
                "settings": {
                    "Env_Attack": attack,
                    "Env_Release": release,
                    "Vcf_Cutoff": shifted(0.52, (high - 0.1) * 0.6),
                },
            }
        ]
    rows = []
    for spec in specs:
        settings = dict(spec["settings"])
        for key, param, values in (
            ("attack", "Env_Attack", {"fast": 0.025, "slow": 0.43}),
            ("release", "Env_Release", {"short": 0.10, "long": 0.52}),
            ("brightness", "Vcf_Cutoff", {"dark": 0.32, "bright": 0.72}),
        ):
            if key in tone:
                settings[param] = values[tone[key]]
        build_synth({**spec, "settings": settings}, 0, target)
        rows.append(
            {
                "file": spec["name"] + ".mnfx",
                "preview": spec["name"] + ".wav",
                "source": spec["source"],
                "settings": settings,
            }
        )
    return rows
