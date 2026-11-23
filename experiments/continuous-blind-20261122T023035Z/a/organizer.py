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
                  load_midi, midi_bytes, native_data, plugin_state, public_midi,
                  raw_plugin, read_json, render, same_state, wrap_vstpreset)
from match_features import distance, measure, read_wav
from presets import LIBRARY, catalog, enum_label, parameter_definitions, unwrap_vstpreset

HISTORIC = ROOT.parent / "blind-factory-20261121T163938Z"
REPEATS = 3
SIDES = ("incumbent", "challenger")
SELECTION_EMPTY = 35
LINEAGE_FIELDS = (
    "Osc1_Param1", "Osc1_Param2", "Osc1_Param3", "Osc1_CoarseTune", "Osc1_Volume",
    "Osc2_Param1", "Osc2_Param2", "Osc2_Param3", "Osc2_CoarseTune", "Osc2_Volume",
    "Vcf_Cutoff", "Vcf_Resonance", "Vcf_EnvAmount",
    "Env_Attack", "Env_Decay", "Env_Sustain", "Env_Release", "Mx_Dot_11",
)


def heldout_midi():
    random = secrets.SystemRandom()
    first = random.choice((40, 43, 47, 49))
    top = random.choice((59, 62, 65, 68))
    notes = [(first, 90, 815, 76), (first + 12, 970, 1165, 109),
             (top - 5, 1380, 2310, 66), (top, 1413, 2370, 86),
             (top + 4, 1490, 2450, 103),
             (top - 12, 2630, 2760, 70), (top, 2870, 3540, 93)]
    shifted = [(pitch, start + random.randrange(-15, 16),
                end + random.randrange(-22, 23), velocity + random.randrange(-6, 7))
               for pitch, start, end, velocity in notes]
    return midi_bytes(shifted, 3750)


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


def family_identity(state, row, definitions):
    name = row["name"].casefold()
    stem = re.sub(r"(?:[ _-]+(?:copy|version|alt|edit|variation|v) *[0-9]*|[ _-]+[0-9]+)$",
                  "", name)
    signature = [enum_label(definitions[key], state.values[key], saved_version(state))
                 for key in ("Osc1_Type", "Osc2_Type")]
    signature += [enum_label(definitions[f"FX{i}_Type"], state.values[f"FX{i}_Type"],
                             saved_version(state)) if state.values.get(f"FX{i}_Enable", 0) > .5
                  else None for i in (1, 2, 3)]
    vector = [round(state.values.get(key, .5), 6) for key in LINEAGE_FIELDS]
    if state.values.get("Osc2_Volume", 0) < .015:
        signature[1] = None
        vector[5:10] = [0] * 5
    return {"name": re.sub(r"[^a-z0-9]+", "", name),
            "stem": re.sub(r"[^a-z0-9]+", "", stem), "sound_hash": sound_key(state),
            "structure": signature, "vector": vector}


def same_family(left, right):
    if left["sound_hash"] == right["sound_hash"] or left["name"] == right["name"]:
        return True
    if left["stem"] and left["stem"] == right["stem"]:
        return True
    if left["structure"] != right["structure"]:
        return False
    difference = np.abs(np.asarray(left["vector"]) - right["vector"])
    return bool(np.max(difference) <= .12 and np.mean(difference) <= .025)


def previous_cases(definitions):
    historic = [*(HISTORIC / "production").glob("case-*"),
                HISTORIC / "pilot-01", HISTORIC / "pilot-02"]
    current = [*(ROOT / "pilot").glob("case-*"), *(ROOT / "pilot-final").glob("case-*"),
               *(ROOT / "pilot-reuse").glob("case-*"), *(ROOT / "generations").glob("g-*/cases/case-*")]
    if len(historic) != 10 or any(private_selection(case) is None for case in historic):
        raise RuntimeError("All eight historical tests and both pilot lineages are required")
    used = []
    for folder in [*historic, *current]:
        record = private_selection(folder)
        if record is None:
            continue
        family = record.get("family_identity")
        if family is None:
            state = Preset.parse((folder / "private/reference.native").read_bytes())
            family = family_identity(state, record, definitions)
        used.append(family)
    return used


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


def prepare(folder, category, split):
    private = folder / "private"
    public = folder / "public"
    existing = private_selection(folder)
    if existing is not None:
        if (existing["category"], existing["split"]) != (category, split):
            raise RuntimeError("A selected source cannot change split or role")
        for path, digest_key in (
            (private / "reference.native", "native_sha256"),
            (private / "heldout.mid", "hidden_midi_sha256"),
            (private / "heldout.wav", "hidden_wav_sha256"),
            (public / "public.mid", "public_midi_sha256"),
            (public / "reference.wav", "public_wav_sha256"),
        ):
            if file_digest(path) != existing[digest_key]:
                raise RuntimeError("Previously selected factory target was changed")
        if not (folder / "prepared.json").is_file():
            publish_prepared(folder, existing)
        return True
    for path in (private, public):
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    atomic_bytes(public / "public.mid", public_midi())
    if not (private / "heldout.mid").is_file():
        atomic_bytes(private / "heldout.mid", heldout_midi())
    fit = load_midi(public / "public.mid")
    hidden = load_midi(private / "heldout.mid")
    definitions = parameter_definitions()
    used = previous_cases(definitions)
    entries = [row for row in catalog() if role(row) == category and
               Path(row["file_path"]).is_relative_to(LIBRARY / "Factory")]
    secrets.SystemRandom().shuffle(entries)
    base = raw_plugin()
    current_init(base)
    template = bytes(base.preset_data)
    del base
    source_render_failures = 0
    for row in entries:
        try:
            source = Path(row["file_path"]).resolve(strict=True)
            if not source.is_relative_to(LIBRARY / "Factory"):
                continue
            state = Preset.parse(native_data(source))
            identity = family_identity(state, row, definitions)
            if not eligible(state, definitions) or any(same_family(identity, row) for row in used):
                continue
        except (FileNotFoundError, ValueError, KeyError, UnicodeError):
            continue
        try:
            vst = wrap_vstpreset(state.data, template)
            public_audio, actual = trusted_render(vst, fit)
            hidden_audio, hidden_state = trusted_render(vst, hidden)
            if actual.name != state.name or hidden_state.name != state.name:
                continue
            if actual.values.get("Seq_Mode", 1) > 1e-6:
                continue
        except (RuntimeError, ValueError):
            source_render_failures += 1
            continue
        atomic_bytes(private / "reference.native", state.data)
        float_wav(private / "heldout.wav", hidden_audio)
        float_wav(public / "reference.wav", public_audio)
        atomic_json(private / "truth.json", {
            "category": category, "split": split, "name": row["name"],
            "family_identity": identity, "prior_lineages_checked": len(used), "factory_source": str(source), "bank": row["bank"],
            "native_sha256": digest(state.data),
            "factory_subtype": row["subtype"], "factory_file_sha256": file_digest(source),
            "public_wav_sha256": file_digest(public / "reference.wav"),
            "public_midi_sha256": file_digest(public / "public.mid"),
            "hidden_wav_sha256": file_digest(private / "heldout.wav"),
            "hidden_midi_sha256": file_digest(private / "heldout.mid"),
        })
        publish_prepared(folder, private_selection(folder))
        return True
    if source_render_failures:
        raise RuntimeError("Distinct factory candidates could not render")
    return False


def publish_prepared(folder, record):
    atomic_json(folder / "prepared.json", {
        "prior_lineages_checked": record["prior_lineages_checked"],
        "public_midi_sha256": record["public_midi_sha256"],
        "public_wav_sha256": record["public_wav_sha256"],
        "new_heldout_midi_sha256": record["hidden_midi_sha256"],
    })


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


def listening_comparison(output, ref, compared):
    signals = [ref, *compared.values()]
    ratios = [float(np.max(np.abs(item)) / np.sqrt(np.mean(item.astype(np.float64) ** 2)))
              for item in signals]
    goal = min(0.065, 0.90 / max(ratios))
    identities = list(compared)
    secrets.SystemRandom().shuffle(identities)
    adjusted = [listening_wave(item, goal) for item in (ref, *(compared[i] for i in identities))]
    for label, audio in zip(("reference", "X", "Y"), adjusted, strict=True):
        float_wav(output / f"listen-{label}.wav", audio)
    gap = np.zeros((2, RATE // 2), dtype=np.float32)
    float_wav(output / "listen-reference-X-Y.wav", np.concatenate(
        [adjusted[0], gap, adjusted[1], gap, adjusted[2]], axis=1
    ))
    return {"X": identities[0], "Y": identities[1], "common_rms": goal}


def publish_equivalence(output, private, audio, rendered):
    alternate = output / "equivalence"
    alternate.mkdir(mode=0o700, exist_ok=True)
    key = listening_comparison(alternate, audio, {
        "factory_retake": rendered["factory_retake"], "challenger": rendered["challenger"],
    })
    atomic_json(private / "equivalence-listening-key.json", key)


def evaluate(folder):
    private, output, public = folder / "private", folder / "results", folder / "public"
    truth = private_selection(folder)
    if any(file_digest(path) != truth[name] for path, name in (
        (private / "reference.native", "native_sha256"),
        (public / "reference.wav", "public_wav_sha256"),
        (public / "public.mid", "public_midi_sha256"),
        (private / "heldout.wav", "hidden_wav_sha256"),
        (private / "heldout.mid", "hidden_midi_sha256"),
    )):
        raise RuntimeError("A's prepared inputs changed before evaluation")
    first = {}
    sides = {}
    for side in SIDES:
        sealed = folder / side / "sealed"
        item = read_json(sealed / "first.json")
        candidate = sealed / "candidate.vstpreset"
        if item["candidate_sha256"] != file_digest(candidate):
            raise RuntimeError("Sealed preset changed")
        if (item["public_wav_sha256"], item["public_midi_sha256"]) != (
            truth["public_wav_sha256"], truth["public_midi_sha256"]
        ):
            raise RuntimeError("Paired solvers used different inputs")
        first[side] = item
        sides[side] = candidate.read_bytes()
    if first["incumbent"]["objective_renders"] != first["challenger"]["objective_renders"]:
        raise RuntimeError("Actual paired comparison counts differed")
    neutral = raw_plugin()
    current_init(neutral)
    reference = wrap_vstpreset((private / "reference.native").read_bytes(), neutral.preset_data)
    del neutral
    output.mkdir(mode=0o700, exist_ok=True)
    scores = {}
    for split, midi_path, audio_path in (
        ("public", public / "public.mid", public / "reference.wav"),
        ("heldout", private / "heldout.mid", private / "heldout.wav"),
    ):
        midi = load_midi(midi_path)
        audio, rate = read_wav(audio_path)
        if rate != RATE:
            raise RuntimeError("Invalid sample rate")
        scores[split] = {}
        rendered = {}
        for label, data in {"factory_retake": reference, **sides}.items():
            renders, opened = render_repeats(data, midi)
            if label in sides and not same_state(opened, Preset.parse(unwrap_vstpreset(data))):
                raise RuntimeError("Fresh reopen changed sealed controls")
            scores[split][label] = summarize(score_runs(audio, renders, midi))
            rendered[label] = renders[0]
        if split == "heldout":
            blind_key = listening_comparison(
                output, audio, {side: rendered[side] for side in SIDES}
            )
            atomic_json(private / "listening-key.json", blind_key)
            publish_equivalence(output, private, audio, rendered)
            float_wav(output / "heldout-reference-raw.wav", audio)
            for label, clip in rendered.items():
                float_wav(output / f"heldout-{label}-raw.wav", clip)
            atomic_bytes(output / "heldout.mid", midi_path.read_bytes())
    for label, data in sides.items():
        atomic_bytes(output / f"{label}.vstpreset", data)
        export_mnfx(output / f"{label}.mnfx", data)
    atomic_json(output / "result.json", {
        "category": truth["category"], "split": truth["split"],
        "objective_distance": scores,
        "paired_objective_render_budget_per_model": first["incumbent"]["objective_renders"],
        "first_sha256": {label: seal["candidate_sha256"] for label, seal in first.items()},
        "fresh_repetitions_per_condition": REPEATS, "readback_passed": True,
        "public_midi_sha256": truth["public_midi_sha256"],
        "heldout_midi_sha256": truth["hidden_midi_sha256"],
        "listening": "Reference, then randomized pair; audition pending",
    })


def main():
    mode, folder, *args = sys.argv[1:]
    if mode == "prepare":
        if not prepare(Path(folder), args[0], args[1]):
            raise SystemExit(SELECTION_EMPTY)
    elif mode == "evaluate":
        evaluate(Path(folder))
    elif mode == "add-listening":
        output = Path(folder) / "results"
        evaluation = read_json(output / "result.json")
        if not evaluation["readback_passed"]:
            raise RuntimeError("Listening copy requires sealed evaluated renders")
        reference, rate = read_wav(output / "heldout-reference-raw.wav")
        rendered = {label: read_wav(output / f"heldout-{label}-raw.wav")[0]
                    for label in ("factory_retake", "challenger")}
        if rate != RATE:
            raise RuntimeError("Published render did not use the benchmark rate")
        publish_equivalence(output, Path(folder) / "private", reference, rendered)
    else:
        raise ValueError("Unknown A stage")


if __name__ == "__main__":
    main()
