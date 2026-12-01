"""Select factory sources privately and independently score first submissions."""

import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))

import numpy as np

from core import (MIN_PEAK, RATE, Preset, apply_vst, atomic_bytes, atomic_json,
                  current_init, digest, export_mnfx, file_digest, float_wav,
                  load_midi, native_data, plugin_state, public_midi,
                  raw_plugin, read_json, render, same_state, wrap_vstpreset)
from match_features import distance, measure, read_wav
from presets import LIBRARY, catalog, enum_label, parameter_definitions, unwrap_vstpreset

REPEATS = 3


def role(row):
    if row["subtype"] == "Plucked Keys":
        return "pluck"
    category = row["category"]
    return category.lower() if category in {"Bass", "Lead", "Pad"} else None


def sound_key(state):
    return digest(str(sorted(state.values.items())).encode())


def private_selection(folder):
    if (folder / "private/truth.json").is_file():
        return read_json(folder / "private/truth.json")
    return None


def previous_cases():
    group = [ROOT / "pilot-01", ROOT / "pilot-02"]
    group.extend(sorted((ROOT / "production").glob("case-*")))
    return [private_selection(case) for case in group if private_selection(case) is not None]


def saved_version(state):
    header = state.data[:min(start for start, _ in state.spans.values())]
    match = re.search(rb" \d{10} \d+ (\d+\.\d+\.\d+\.\d+) ", header)
    return match[1].decode() if match else "0.0.0"


def eligible(state, definitions):
    if state.values.get("Seq_Mode", 1) > 1e-6:
        return False
    saved = saved_version(state)
    label = enum_label(definitions["Osc1_Type"], state.values["Osc1_Type"], saved)
    if label in (None, "Audio In"):
        return False
    for slot in (1, 2, 3):
        prefix = f"FX{slot}_"
        if state.values.get(prefix + "Enable", 0) > 0.5:
            key = prefix + "Type"
            if enum_label(definitions[key], state.values[key], saved) == "Vocoder (Ext)":
                return False
    return True


def trusted_render(data, midi):
    plugin = raw_plugin()
    apply_vst(plugin, data)
    audio = render(plugin, midi)
    if float(np.max(np.abs(audio))) < MIN_PEAK:
        raise ValueError("Unusable signal")
    return audio, plugin_state(plugin)


def prepare(folder, category):
    existing = private_selection(folder)
    if existing is not None:
        return
    private = folder / "private"
    public = folder / "public"
    for path in (private, public):
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    atomic_bytes(public / "public.mid", public_midi())
    atomic_bytes(private / "heldout.mid", Path(__file__).with_name("heldout.mid").read_bytes())
    fit = load_midi(public / "public.mid")
    hidden = load_midi(private / "heldout.mid")
    used = previous_cases()
    names = {row["normalized_name"] for row in used}
    signatures = {row["signature"] for row in used}
    entries = [row for row in catalog() if role(row) == category and
               Path(row["file_path"]).is_relative_to(LIBRARY / "Factory")]
    secrets.SystemRandom().shuffle(entries)
    definitions = parameter_definitions()
    base = raw_plugin()
    current_init(base)
    template = bytes(base.preset_data)
    del base
    for row in entries:
        try:
            source = Path(row["file_path"]).resolve(strict=True)
            if not source.is_relative_to(LIBRARY / "Factory"):
                continue
            state = Preset.parse(native_data(source))
            key = re.sub(r"[^a-z0-9]+", "", row["name"].casefold())
            signature = sound_key(state)
            if key in names or signature in signatures or not eligible(state, definitions):
                continue
            vst = wrap_vstpreset(state.data, template)
            public_audio, actual = trusted_render(vst, fit)
            hidden_audio, hidden_state = trusted_render(vst, hidden)
            if actual.name != state.name or hidden_state.name != state.name:
                continue
            if actual.values.get("Seq_Mode", 1) > 1e-6:
                continue
        except (FileNotFoundError, RuntimeError, ValueError, KeyError, UnicodeError):
            # Eligibility failures remain private and do not expose preset identity.
            continue
        atomic_bytes(private / "reference.native", state.data)
        float_wav(private / "heldout.wav", hidden_audio)
        float_wav(public / "reference.wav", public_audio)
        atomic_json(private / "truth.json", {
            "category": category, "name": row["name"], "normalized_name": key,
            "signature": signature, "factory_source": str(source), "bank": row["bank"],
            "native_sha256": digest(state.data),
            "factory_subtype": row["subtype"], "factory_file_sha256": file_digest(source),
            "public_wav_sha256": file_digest(public / "reference.wav"),
            "public_midi_sha256": file_digest(public / "public.mid"),
            "hidden_wav_sha256": file_digest(private / "heldout.wav"),
            "hidden_midi_sha256": file_digest(private / "heldout.mid"),
        })
        return
    raise RuntimeError("No eligible distinct and audible factory patch remained in a required role")


def matches_hashes(folder, detail):
    checks = (
        ("sealed/candidate.vstpreset", "candidate_sha256"),
        ("sealed/init.vstpreset", "baseline_sha256"),
        ("public/reference.wav", "public_wav_sha256"),
        ("public/public.mid", "public_midi_sha256"),
    )
    return all(file_digest(folder / path) == detail[key] for path, key in checks)


def score_runs(ref, audio, midi):
    feature = measure(ref, RATE, midi.note_spans)
    return [distance(feature, measure(item, RATE, midi.note_spans)) for item in audio]


def render_repeats(data, midi):
    rows = [trusted_render(data, midi) for _ in range(REPEATS)]
    return [row[0] for row in rows], rows[0][1]


def summarize(scores):
    return {
        "median": float(np.median([row["score"] for row in scores])),
        "repeats": scores,
    }


def listening_wave(audio, rms_goal):
    return audio * (rms_goal / np.sqrt(np.mean(audio.astype(np.float64) ** 2)))


def listening_comparison(output, ref, retake, candidate):
    signals = [ref, retake, candidate]
    ratios = [float(np.max(np.abs(item)) / np.sqrt(np.mean(item.astype(np.float64) ** 2)))
              for item in signals]
    goal = min(0.065, 0.90 / max(ratios))
    identities = ["factory-reference-retake", "first-submission"]
    secrets.SystemRandom().shuffle(identities)
    by_name = {"factory-reference-retake": retake, "first-submission": candidate}
    adjusted = [listening_wave(item, goal) for item in (ref, *(by_name[i] for i in identities))]
    for label, audio in zip(("reference", "X", "Y"), adjusted, strict=True):
        float_wav(output / f"listen-{label}.wav", audio)
    gap = np.zeros((2, RATE // 2), dtype=np.float32)
    float_wav(output / "listen-reference-X-Y.wav", np.concatenate(
        [adjusted[0], gap, adjusted[1], gap, adjusted[2]], axis=1
    ))
    return {"X": identities[0], "Y": identities[1], "common_rms": goal}


def evaluate(folder):
    private, output = folder / "private", folder / "results"
    detail = read_json(folder / "sealed/first.json")
    if not matches_hashes(folder, detail):
        raise RuntimeError("First submission does not match the sealed hashes")
    truth = private_selection(folder)
    if any(file_digest(path) != truth[name] for path, name in (
        (private / "reference.native", "native_sha256"),
        (folder / "public/reference.wav", "public_wav_sha256"),
        (folder / "public/public.mid", "public_midi_sha256"),
    )):
        raise RuntimeError("A's prepared inputs changed before evaluation")
    candidate = (folder / "sealed/candidate.vstpreset").read_bytes()
    baseline = (folder / "sealed/init.vstpreset").read_bytes()
    neutral = raw_plugin()
    current_init(neutral)
    reference = wrap_vstpreset((private / "reference.native").read_bytes(), neutral.preset_data)
    del neutral
    output.mkdir(mode=0o700, exist_ok=True)
    scores = {}
    blind_key = None
    for label, midi_path, audio_path in (
        ("public", folder / "public/public.mid", folder / "public/reference.wav"),
        ("heldout", private / "heldout.mid", private / "heldout.wav"),
    ):
        midi = load_midi(midi_path)
        ref_audio, rate = read_wav(audio_path)
        if rate != RATE:
            raise RuntimeError("Unexpected evaluation sample rate")
        if label == "heldout" and (
            file_digest(midi_path) != truth["hidden_midi_sha256"]
            or file_digest(audio_path) != truth["hidden_wav_sha256"]
        ):
            raise RuntimeError("Held-out inputs changed before evaluation")
        from_reference, ref_state = render_repeats(reference, midi)
        from_candidate, candidate_state = render_repeats(candidate, midi)
        from_baseline, _ = render_repeats(baseline, midi)
        if not same_state(candidate_state, Preset.parse(unwrap_vstpreset(candidate))):
            raise RuntimeError("Fresh reload changed the sealed patch controls")
        scores[label] = {
            "candidate": summarize(score_runs(ref_audio, from_candidate, midi)),
            "init": summarize(score_runs(ref_audio, from_baseline, midi)),
            "fresh_reference_variability": summarize(score_runs(ref_audio, from_reference, midi)),
            "reference_feature_summary": measure(ref_audio, RATE, midi.note_spans).summary(),
            "candidate_feature_summary": measure(from_candidate[0], RATE, midi.note_spans).summary(),
        }
        if label == "heldout":
            blind_key = listening_comparison(output, ref_audio, from_reference[0], from_candidate[0])
            float_wav(output / "heldout-reference-raw.wav", ref_audio)
            float_wav(output / "heldout-candidate-raw.wav", from_candidate[0])
            float_wav(output / "heldout-init-raw.wav", from_baseline[0])
            atomic_bytes(output / "heldout.mid", midi_path.read_bytes())
    definitions = parameter_definitions()
    comparisons = {}
    for name in ("Osc1_Type", "Osc2_Type", "Vcf_Type"):
        left = enum_label(definitions[name], ref_state.values[name], saved_version(ref_state))
        right = enum_label(definitions[name], candidate_state.values[name], saved_version(candidate_state))
        comparisons[name] = left == right
    atomic_json(private / "listening-key.json", blind_key)
    atomic_bytes(output / "first.vstpreset", candidate)
    export_mnfx(output / "first.mnfx", candidate)
    atomic_json(output / "evaluation.json", {
        "category": truth["category"], "blind_until_first_sha256": detail["candidate_sha256"],
        "fresh_reloads_per_condition": REPEATS, "editable_vst3_reload_passed": True,
        "enum_match": comparisons, "distances_lower_is_closer": scores,
        "hidden_midi_sha256": truth["hidden_midi_sha256"],
        "public_midi_sha256": detail["public_midi_sha256"],
        "listening_test": "Reference, then X and Y in random order; audition pending",
    })


def main():
    mode, folder, *args = sys.argv[1:]
    if mode == "prepare":
        prepare(Path(folder), args[0])
    elif mode == "evaluate":
        evaluate(Path(folder))
    else:
        raise ValueError("Unknown A stage")


if __name__ == "__main__":
    main()
