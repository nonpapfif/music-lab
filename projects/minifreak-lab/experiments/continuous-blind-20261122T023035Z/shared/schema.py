"""Define the bounded, editable search space without any factory patch values."""

from xml.etree import ElementTree

from presets import RESOURCES, parameter_definitions

GROUPS = {
    "oscillator": (
        "Osc1_Type", "Osc1_Param1", "Osc1_Param2", "Osc1_Param3", "Osc1_CoarseTune",
        "Osc2_Type", "Osc2_Param1", "Osc2_Param2", "Osc2_Param3", "Osc2_CoarseTune",
        "Osc2_FineTune", "Osc2_Volume", "Osc_Freerun", "Osc_Mixer_NonLinearity",
    ),
    "filter": ("Vcf_Type", "Vcf_Cutoff", "Vcf_Resonance", "Vcf_EnvAmount"),
    "envelope": ("Env_Attack", "Env_Decay", "Env_Sustain", "Env_Release", "VeloMod_VCA"),
    "unison": ("Gen_UnisonOn", "Gen_UnisonCount", "Gen_UnisonSpread"),
    "fx1": ("FX1_Enable", "FX1_Type", "FX1_Param1", "FX1_Param2", "FX1_Param3"),
    "fx2": ("FX2_Enable", "FX2_Type", "FX2_Param1", "FX2_Param2", "FX2_Param3"),
}
KEYS = tuple(key for group in GROUPS.values() for key in group)
INDEX = {key: index for index, key in enumerate(KEYS)}
ENGINE_SKIPS = {"Audio In", "Dummy"}
FX_SKIPS = {"Vocoder (Ext)"}


def domains():
    definitions = parameter_definitions()
    selections = {}
    for key in ("Osc1_Type", "Osc2_Type", "Vcf_Type", "FX1_Type", "FX2_Type"):
        definition = definitions[key]
        entries = list(definition["versions"].values())
        labels = entries[-1] if entries else definition["items"]
        skips = FX_SKIPS if key.startswith("FX") else ENGINE_SKIPS
        selections[key] = [(label, i / (len(labels) - 1)) for i, label in enumerate(labels)
                           if label not in skips]
    interface = ElementTree.parse(RESOURCES / "MiniFreak V.xml")
    tune = interface.find("item_list[@name='CoarseTuneList']/item")
    low, high = int(tune.attrib["from"]), int(tune.attrib["to"])
    for key in ("Osc1_CoarseTune", "Osc2_CoarseTune"):
        selections[key] = [(str(i), (i - low) / (high - low))
                           for i in (-24, -12, -7, 0, 7, 12, 19, 24)]
    for key in ("Osc_Freerun", "Gen_UnisonOn", "FX1_Enable", "FX2_Enable"):
        selections[key] = [("off", 0.0), ("on", 1.0)]
    return selections

EXTENDED_GROUPS = {
    "oscillator_detail": ("Osc1_Volume", "Osc1_FineTune", "Osc1_Opt1", "Osc2_Opt1"),
    "voice": ("Gen_LegatoMode", "Osc_Glide"),
    "modulation": ("LFO1_Wave", "LFO1_Rate", "Mx_Dot_11"),
    "fx3": ("FX3_Enable", "FX3_Type", "FX3_Param1", "FX3_Param2", "FX3_Param3"),
}
EXTENDED_KEYS = KEYS + tuple(key for group in EXTENDED_GROUPS.values() for key in group)


def domain_for(mode):
    selections = domains()
    if mode == "legacy":
        return KEYS, selections
    if mode != "extended":
        raise ValueError("Unknown renderer control schema")
    definitions = parameter_definitions()
    for key in ("FX3_Type", "Gen_LegatoMode", "LFO1_Wave", "FX3_Enable"):
        definition = definitions[key]
        entries = list(definition["versions"].values())
        labels = entries[-1] if entries else definition["items"]
        skips = FX_SKIPS if key.startswith("FX") else {"Shaper"}
        selections[key] = [
            (label, index / (len(labels) - 1)) for index, label in enumerate(labels)
            if label not in skips
        ]
    return EXTENDED_KEYS, selections
