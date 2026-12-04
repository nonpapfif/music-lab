"""Exercise the actual Studio CLI with identical audio under every pitched stem alias."""

import contextlib
import io
import json
import re
from functools import cache
from pathlib import Path
from xml.etree import ElementTree

from .core import digest, load, write

GUITAR_ROLES = frozenset({"lead-guitar", "rhythm-guitar"})
OPEN_STRINGS = (64, 59, 55, 50, 45, 40)
PROGRAMS = {"guitar": 27, "keys": 0, "synth": 80}
ARRANGEMENT_METRICS = ("decisions", "guide_midi", "score", "tab")


def normalized(value, alias, family):
    """Remove only the source label, including references to its phrase IDs."""
    if isinstance(value, str):
        if alias == family:
            return value
        return re.sub(rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])", family, value)
    if isinstance(value, list):
        return [normalized(v, alias, family) for v in value]
    if isinstance(value, dict):
        return {k: normalized(v, alias, family) for k, v in value.items()}
    return value


def normalized_source(source, alias, family):
    semantic = {k: v for k, v in source.items() if k != "mix_path"}
    semantic["tracks"] = [
        {k: v for k, v in row.items() if k not in ("path", "midi_path")} for row in source["tracks"]
    ]
    # The historical lead/rhythm labels retain their arrangement base role.
    # Role-dependent pitch/hold/technique output is still compared in full.
    semantic["phrases"] = [
        {k: v for k, v in row.items() if k not in ("role", "base_role")}
        for row in source["phrases"]
    ]
    return normalized(semantic, alias, family)


def midi_semantics(path, alias, family):
    import mido

    midi = mido.MidiFile(path)
    return [
        midi.type,
        midi.ticks_per_beat,
        [[normalized(message.dict(), alias, family) for message in track] for track in midi.tracks],
    ]


def xml_semantics(path, alias, family):
    def element(node):
        return [
            node.tag,
            normalized(node.attrib, alias, family),
            normalized((node.text or "").strip(), alias, family),
            [
                element(child)
                for child in node
                # The cue is a source display label, not a musical direction.
                if not (
                    child.tag == "direction"
                    and child.findtext("direction-type/words") == f"Arranged from: {alias}"
                )
            ],
        ]

    return element(ElementTree.parse(path).getroot())


def guitar_technique(rows, tab):
    sounding = 0
    for row in rows:
        if row["status"] != "assigned":
            continue
        cells, shapes = row["cells"], row.get("technique", [])
        if len(cells) != len(shapes):
            return False
        for pitches, shape in zip(cells, shapes):
            pairs = shape.get("string_fret", [])
            if len(pitches) != len(pairs) or len({s for s, _ in pairs}) != len(pairs):
                return False
            for pitch, (string, fret) in zip(pitches, pairs):
                if not (1 <= string <= 6 and 0 <= fret <= 21):
                    return False
                if OPEN_STRINGS[string - 1] + fret != pitch:
                    return False
                sounding += 1
    printed = 0
    for note in ElementTree.parse(tab).iter("note"):
        pitch = note.find("pitch")
        if pitch is None:
            continue
        string = int(note.findtext("notations/technical/string", "0"))
        fret = int(note.findtext("notations/technical/fret", "-1"))
        if not (1 <= string <= 6 and 0 <= fret <= 21):
            return False
        pc = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[pitch.findtext("step")]
        midi = (int(pitch.findtext("octave")) + 1) * 12 + pc + int(pitch.findtext("alter", "0"))
        if OPEN_STRINGS[string - 1] + fret != midi:
            return False
        printed += 1
    return sounding > 0 and printed > 0


def arrangement_projection(arrangement, alias, family):
    review = load(arrangement / "review.json")
    project = {
        "decisions": normalized(review["decisions"], alias, family),
        "guide_midi": midi_semantics(arrangement / "guide.mid", alias, family),
        "score": xml_semantics(arrangement / "score.musicxml", alias, family),
    }
    if family == "guitar":
        project["tab"] = xml_semantics(arrangement / "parts/P1.tab.musicxml", alias, family)
    return project


def alias_projection(source_path, arrangement, alias, family):
    source = load(source_path)
    target = next((t for t in source["tracks"] if t["name"] == alias), None)
    phrases = [p for p in source["phrases"] if p["instrument"] == alias]
    review = load(arrangement / "review.json")
    selected = [r for r in review["decisions"] if r["source_instrument"] == alias]
    role = "pulse" if family == "guitar" and alias not in GUITAR_ROLES else "harmony"
    midi = (
        midi_semantics(source_path.parent / target["midi_path"], alias, family) if target else None
    )
    validity = {
        "model_ready": source["note_model_status"] == "ready",
        "notes_nonempty": bool(target and target["model_notes"]),
        "string_evidence": family != "guitar"
        or any(p.get("guitar_string_evidence") for p in phrases),
        "label_preserved": bool(target and phrases)
        and all(p["id"].startswith(alias + "-") for p in phrases),
        "target_assigned": any(r["status"] == "assigned" and any(r["cells"]) for r in selected),
        "base_role_preserved": bool(phrases) and all(p["base_role"] == role for p in phrases),
        "program_family": midi is not None
        and [m["program"] for track in midi[2] for m in track if m["type"] == "program_change"]
        == [PROGRAMS[family]],
        "technique": family != "guitar"
        or guitar_technique(selected, arrangement / "parts/P1.tab.musicxml"),
    }
    raw = normalized_source(source, alias, family)
    project = {
        "tracks": raw.pop("tracks"),
        "phrases": raw.pop("phrases"),
        "source": raw,
        "source_midi": midi,
        **arrangement_projection(arrangement, alias, family),
        "validity": validity,
    }
    return project


def role_reference(source_path, profile, output):
    """Replay canonical evidence with only the documented harmony role changed."""
    from arrangement.engine import render_arrangement

    source = load(source_path)
    for phrase in source["phrases"]:
        if phrase["instrument"] == "guitar":
            phrase["role"] = phrase["base_role"] = "harmony"
    source["mix_path"] = str(source_path.parent / source["mix_path"])
    for track in source["tracks"]:
        track["path"] = str(source_path.parent / track["path"])
    render_arrangement(source, profile, output)
    return arrangement_projection(output, "guitar", "guitar")


def bleed_projection(transcriber, timeline, audio, alias, family):
    """Probe real estimate-only suppression; supplied stems intentionally bypass it."""
    result = transcriber.transcribe(alias, "fixture_estimate", audio, timeline, 4, 4)
    result["hist"] = result["hist"].tolist()
    result["phrases"] = [{k: v for k, v in row.items() if k != "role"} for row in result["phrases"]]
    count = sum(
        row["count"]
        for row in result["uncertain"]
        if row["reason"] == "stem too quiet relative to aligned mix for attribution"
    )
    return normalized(result, alias, family), count > 0 and bool(result["model_notes"])


def aliases(ctx):
    from acoustic.note_model import BasicPitch
    from acoustic.transcription import GridTranscriber
    from acoustic.transcription_instruments import SOURCE_FAMILIES
    from acoustic.transcription_media import RATE, decode

    from studio import main

    fixture = ctx.root / "accuracy-suite/alias-fixture"
    manifest = ctx.read(fixture / "manifest.json")
    inputs = [(manifest["original"], manifest["source_sha256"])]
    inputs.extend(
        (fixture / path, checksum) for path, checksum in manifest["fixture_files"].items()
    )
    inputs += [
        (ctx.assets / "models/basic-pitch/nmp.onnx", None),
        (ctx.assets / "models/transcription/tabcnn-gpfx/tabcnn-gpfx.onnx", None),
    ]
    families = ("guitar", "keys", "synth")
    # There is no score-based selection. Include every map entry; a new or
    # removed alias changes the frozen inventory and requires explicit review.
    labels = {
        family: [
            family,
            *sorted(
                name.replace(" ", "-")
                for name, target in SOURCE_FAMILIES.items()
                if target == family and name != family
            ),
        ]
        for family in families
    }
    ctx.fast_limit = max(map(len, labels.values()))

    @cache
    def estimated_input():
        audio = decode(fixture / "stem.wav")
        audio[RATE // 2 : RATE] *= 0.005
        return GridTranscriber(BasicPitch(), mix=decode(fixture / "mix.wav")), audio

    @cache
    def run(family, alias):
        folder = ctx.output / "cli" / alias
        folder.parent.mkdir(exist_ok=True)
        stdout = io.StringIO()
        argv = [
            "run",
            str(fixture / "mix.wav"),
            str(folder),
            "--backend",
            "auto",
            "--bpm",
            "120",
            "--first-downbeat",
            "0",
            "--steps-per-beat",
            "4",
            "--profile",
            str(fixture / f"{family}.json"),
            "--stem",
            f"{alias}={fixture}/stem.wav",
            "--stem",
            f"other={fixture}/other.wav",
        ]
        # Preserve the original CPU decoder equivalence and bleed benchmark.
        # The synth-panel heavy area checks automatic Tsumugi aliases separately.
        if family == "synth":
            argv.append("--no-tsumugi-synth")
        with contextlib.redirect_stdout(stdout):
            status = main(argv)
        print(alias, status, stdout.getvalue().strip(), flush=True)
        if status != 0:
            return None
        result = json.loads(stdout.getvalue().strip().splitlines()[-1])
        source, arrangement = Path(result["source"]), Path(result["arrangement"])
        evidence = alias_projection(source, arrangement, alias, family)
        transcriber, audio = estimated_input()
        evidence["bleed"], evidence["validity"]["bleed_triggered"] = bleed_projection(
            transcriber, load(source)["timeline"], audio, alias, family
        )
        write(ctx.output / f"{alias}-projection.json", evidence)
        write(
            ctx.output / f"{alias}-receipt.json",
            {
                "argv": argv,
                "source": str(source),
                "source_sha256": digest(source),
                "arrangement": str(arrangement),
                "score_sha256": digest(arrangement / "score.musicxml"),
            },
        )
        return evidence

    @cache
    def harmony_role_reference():
        receipt = load(ctx.output / "guitar-receipt.json")
        return role_reference(
            Path(receipt["source"]),
            load(fixture / "guitar.json"),
            ctx.output / "guitar-harmony-role-reference",
        )

    for family, names in labels.items():
        metrics = (
            "tracks",
            "phrases",
            "source",
            "source_midi",
            "decisions",
            "guide_midi",
            "score",
            "validity",
            "bleed",
        )
        if family == "guitar":
            metrics += ("tab",)
        for alias in names:

            def replay(f=family, a=alias, keys=metrics):
                baseline = run(f, f)
                if baseline is None or not all(baseline["validity"].values()):
                    raise ValueError(f"Canonical alias fixture is not usable: {f}")
                actual = run(f, a)
                if actual is None:
                    return dict.fromkeys(keys, 0.0)
                if ctx.inject and a == "guitars":
                    actual = {**actual, "tracks": []}
                # Lead/rhythm guitar retain harmony rather than pulse.
                # Only resulting allocation, notes, holds, reduction, fingering
                # and score/MIDI/TAB marks may differ from a pulse arrangement.
                # Compare all of those against a canonical harmony-role replay.
                reference = (
                    {**baseline, **harmony_role_reference()} if a in GUITAR_ROLES else baseline
                )
                return {k: float(actual[k] == reference[k]) for k in keys}

            ctx.add(family, alias, {k: 1.0 for k in metrics}, replay, inputs)
