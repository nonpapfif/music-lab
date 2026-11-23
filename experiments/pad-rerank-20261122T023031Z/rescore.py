"""Rerank prior proposals using only the public performance and evaluation metric."""

import json
import math
import statistics
import sys
from pathlib import Path

SOURCE = Path("/Volumes/external/MiniFreak/blind-factory-20261121T163938Z")
sys.path[:0] = [str(SOURCE / "runner"), str(SOURCE / "shared")]
from broker import check_vendor_descriptors, deny_probe, patch
from core import (RATE, apply_vst, atomic_bytes, atomic_json, current_init, digest,
                  float_wav, load_midi, plugin_state, raw_plugin, render, wrap_vstpreset)
from match_features import distance, measure, read_wav
from schema import KEYS, domains


def main(folder):
    inp, out = folder / "public", folder / "results"
    plugin = raw_plugin()
    base = current_init(plugin)
    check_vendor_descriptors()
    template = bytes(plugin.preset_data)
    valid = domains()
    probes = [
        SOURCE / "production" / folder.name / "private/heldout.wav",
        Path("/Library/Arturia/Presets/MiniFreak V/Factory/Factory/Default"),
    ]
    deny_probe(probes)
    midi = load_midi(inp / "public.mid")
    ref, rate = read_wav(inp / "reference.wav")
    if rate != RATE:
        raise ValueError("Unexpected reference rate")
    target = measure(ref, RATE, midi.note_spans)
    rows = json.loads((inp / "proposals.json").read_text())
    incumbent = (inp / "incumbent.vstpreset").read_bytes()
    states = {"incumbent": incumbent}
    for row in rows:
        state, _ = patch(plugin, base, valid, row["vector"])
        states[str(row["trial"])] = wrap_vstpreset(state.data, template)

    def evaluate(host, data):
        apply_vst(host, data)
        audio = render(host, midi)
        features = measure(audio, RATE, midi.note_spans)
        if features.status != "ok":
            raise ValueError("Invalid signal: " + features.status)
        return distance(target, features)["score"], audio

    first = {key: evaluate(plugin, data)[0] for key, data in states.items()}
    ranked = sorted(first, key=first.get)
    keys = list(dict.fromkeys(["incumbent", *ranked[:6]]))
    repeats = {key: [] for key in keys}
    for _ in range(3):
        for key in keys:
            value, _ = evaluate(plugin, states[key])
            repeats[key].append(value)
    pick = min(keys, key=lambda key: statistics.median(repeats[key]))
    final = {}
    for key in dict.fromkeys(["incumbent", pick]):
        values = []
        for index in range(5):
            host = raw_plugin()
            score, audio = evaluate(host, states[key])
            if index == 0:
                state = plugin_state(host)
                if key != "incumbent":
                    proposal = next(row["vector"] for row in rows if str(row["trial"]) == key)
                    if any(not math.isclose(state.values[k], v, abs_tol=2e-4)
                           for k, v in zip(KEYS, proposal, strict=True)):
                        raise ValueError("Reloaded settings differed")
                float_wav(out / f"public-{key}.wav", audio)
            values.append(score)
            del host
        final[key] = values
    winner = min(final, key=lambda key: statistics.median(final[key]))
    atomic_bytes(out / "winner.vstpreset", states[winner])
    atomic_json(out / "result.json", {
        "case": folder.name, "midi": "public only", "candidate_count_including_incumbent": len(states),
        "protected_probe_denials": len(probes), "initial_scores": first,
        "shortlist_repeats": repeats, "fresh_reload_distances": final,
        "incumbent_median": statistics.median(final["incumbent"]),
        "winner": winner, "winner_median": statistics.median(final[winner]),
        "winner_sha256": digest(states[winner]), "incumbent_sha256": digest(incumbent),
    })
    print(folder.name, winner, statistics.median(final["incumbent"]), statistics.median(final[winner]))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
