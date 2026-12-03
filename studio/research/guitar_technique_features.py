"""Exploratory technique scores, including classes that are not safe to print yet."""

from acoustic.guitar_technique_features import FEATURES, Candidate


def physical_scores(candidate: Candidate) -> dict[str, float]:
    f = dict(zip(FEATURES, candidate.features))
    anchored = abs(f["initial"]) <= 0.38 and f["periodicity"] >= 0.8 and f["continuity"] >= 0.55
    bend = f["rise"] * f["monotonicity"] if anchored and f["fall"] < 0.35 else 0.0
    slide = f["fall"] * f["monotonicity"] if anchored and f["rise"] < 0.35 else 0.0
    vibrato = (
        f["vibrato_amplitude"] * f["vibrato_fit"]
        if anchored and f["vibrato_amplitude"] <= 0.8 and f["vibrato_cycles"] >= 1.65
        else 0.0
    )
    mute = max(0.0, f["decay_80"] + 0.5 * f["decay_160"]) if f["periodicity"] > 0.6 else 0.0
    legato = (
        max(0.0, 20 + f["preceding_energy"] - f["attack_flux"])
        if 0 < abs(f["pitch_gap"]) <= 5
        else 0.0
    )
    dead = max(0.0, f["decay_80"] * (1 - f["periodicity"]))
    return {
        "bend": bend,
        "slide": slide,
        "vibrato": vibrato,
        "palm_mute": mute,
        "hammer_on": legato if f["pitch_gap"] > 0 else 0.0,
        "pull_off": legato if f["pitch_gap"] < 0 else 0.0,
        "dead_note": dead,
    }
