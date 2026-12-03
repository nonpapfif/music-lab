"""Freeze other-synth references with known MIDI and prepare separated mixtures."""

import argparse
import json
import random
import shutil
import struct
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard import load_plugin  # type: ignore[attr-defined]

from minifreak_lab._file_hash import sha
from minifreak_lab.match_features import Audio, read_wav
from minifreak_lab.match_midi import read_midi
from minifreak_lab.match_render import write_raw_wav
from research.synth_search_data import RATE, dump
from research.synth_tone_eval import _vlq

SEED = 2026120306
SURGE_RECIPES: dict[str, dict[str, str | float]] = {
    "filtered-classic": {
        "a_osc_1_type": "Classic",
        "a_osc_1_shape": 0.24,
        "a_filter_1_type": "LP 12 dB",
        "a_filter_1_cutoff": 0.57,
        "a_filter_1_resonance": 0.23,
        "a_amp_eg_decay": 0.42,
        "a_amp_eg_sustain": 0.7,
        "a_amp_eg_release": 0.31,
    },
    "detuned-classic": {
        "a_osc_1_type": "Classic",
        "a_osc_1_shape": 0.72,
        "a_osc_1_unison_voices": "5 voices",
        "a_osc_1_unison_detune": 0.2,
        "a_filter_1_type": "LP 24 dB",
        "a_filter_1_cutoff": 0.69,
        "a_amp_eg_release": 0.42,
    },
    "sine-pluck": {
        "a_osc_1_type": "Sine",
        "a_osc_1_shape": 0.6,
        "a_amp_eg_attack": 0.05,
        "a_amp_eg_decay": 0.38,
        "a_amp_eg_sustain": 0.06,
        "a_amp_eg_release": 0.35,
    },
    "fm2-key": {
        "a_osc_1_type": "FM2",
        "a_osc_1_shape": 0.65,
        "a_osc_1_width_1": 0.32,
        "a_osc_1_width_2": 0.72,
        "a_amp_eg_decay": 0.58,
        "a_amp_eg_sustain": 0.3,
        "a_amp_eg_release": 0.42,
    },
    "fm3-pad": {
        "a_osc_1_type": "FM3",
        "a_osc_1_shape": 0.45,
        "a_osc_1_width_1": 0.65,
        "a_osc_1_width_2": 0.34,
        "a_amp_eg_attack": 0.58,
        "a_amp_eg_release": 0.56,
        "fx_a1_fx_type": "Chorus",
    },
    "modern-lead": {
        "a_osc_1_type": "Modern",
        "a_osc_1_shape": 0.63,
        "a_osc_1_width_1": 0.32,
        "a_filter_1_type": "BP 12 dB",
        "a_filter_1_cutoff": 0.63,
        "a_filter_1_resonance": 0.39,
        "a_amp_eg_release": 0.28,
    },
    "dual-osc-key": {
        "a_osc_1_type": "Classic",
        "a_osc_1_shape": 0.35,
        "a_osc_2_type": "Sine",
        "a_osc_2_mute": 0.0,
        "a_osc_2_octave": 0.333333,
        "a_osc_2_volume": 0.39,
        "a_filter_1_type": "LP 12 dB",
        "a_filter_1_cutoff": 0.67,
        "a_amp_eg_attack": 0.2,
        "a_amp_eg_release": 0.35,
    },
    "wide-reverb-pad": {
        "a_osc_1_type": "Modern",
        "a_osc_1_shape": 0.37,
        "a_osc_1_unison_voices": "4 voices",
        "a_osc_1_unison_detune": 0.14,
        "a_filter_1_type": "LP 24 dB",
        "a_filter_1_cutoff": 0.52,
        "a_amp_eg_attack": 0.63,
        "a_amp_eg_release": 0.61,
        "fx_a1_fx_type": "Reverb 1",
    },
}


def midi_notes(path: Path) -> list[dict[str, Any]]:
    """Recover note velocities and timing directly from the existing local SMF reader."""
    events = read_midi(path).events
    active: dict[tuple[int, int], deque[tuple[float, int]]] = defaultdict(deque)
    found = []
    for message, time in events:
        kind, channel = message[0] >> 4, message[0] & 15
        if kind == 9 and message[2]:
            active[channel, message[1]].append((time, message[2]))
        elif kind in (8, 9) and active[channel, message[1]]:
            start, velocity = active[channel, message[1]].popleft()
            if time > start:
                found.append(
                    {"start": start, "end": time, "pitch": message[1], "velocity": velocity}
                )
    return sorted(found, key=lambda row: (row["start"], row["pitch"], row["end"]))


def write_notes(path: Path, notes: list[dict[str, Any]]) -> None:
    """Write explicit pitch/velocity/gate events on a 0.5 ms timeline."""
    events: list[tuple[int, int, bytes]] = []
    for note in notes:
        start, end = round(note["start"] * 2000), round(note["end"] * 2000)
        pitch, velocity = int(note["pitch"]), int(note["velocity"])
        if not 0 <= start < end or not 0 <= pitch <= 127 or not 0 < velocity <= 127:
            raise ValueError("Invalid excerpt note")
        events.extend(((start, 1, bytes((144, pitch, velocity))), (end, 0, bytes((128, pitch, 0)))))
    if not events:
        raise ValueError("Cannot write an empty MIDI performance")
    track = bytearray()
    last = 0
    for tick, _, message in sorted(events):
        track.extend(_vlq(tick - last) + message)
        last = tick
    track.extend(b"\x00\xff\x2f\x00")
    with path.open("xb") as handle:
        handle.write(
            b"MThd"
            + struct.pack(">IHHH", 6, 0, 1, 1000)
            + b"MTrk"
            + struct.pack(">I", len(track))
            + track
        )


def choose_excerpt(row: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """Pick a fixed near-five-second clip with complete gates and a following release gap."""
    source = Path(row["source"])
    label = Path(row["label"])
    if sha(source) != row["source_sha256"] or sha(label) != row["label_sha256"]:
        raise ValueError("Slakh registered source or MIDI changed")
    original = midi_notes(label)
    notes = sorted(row["reference"], key=lambda n: (n["start"], n["pitch"], n["end"]))
    possible = []
    for end in sorted({n["end"] for n in notes if 2.5 <= n["end"] <= 8.0}):
        inside = [n for n in notes if n["start"] < end]
        if len(inside) < 2 or any(n["end"] > end + 1e-6 for n in inside):
            continue
        following = min((n["start"] for n in notes if n["start"] >= end), default=30.0)
        if following - end < 0.12:
            continue
        horizon = min(end + 0.85, following - 0.02, 8.85)
        possible.append((abs(horizon - 5.5), horizon, inside))
    if not possible:
        raise ValueError("No complete-gate excerpt with a release gap")
    _, horizon, chosen = min(possible, key=lambda pair: pair[0])
    result = []
    for note in chosen:
        on = note["start"] + row["offset"]
        match = min(
            (n for n in original if n["pitch"] == note["pitch"]),
            key=lambda n: abs(n["start"] - on),
            default=None,
        )
        if match is None or abs(match["start"] - on) > 0.004:
            raise ValueError("Excerpt note cannot be matched to original MIDI velocity")
        result.append({**note, "velocity": match["velocity"]})
    return result, round(horizon * RATE)


def select(root: Path, prior: Path, common_midi: Path) -> None:
    rows = {}
    manifests = [
        prior / "transcription-gt/slakh-synth-manifest.json",
        prior / "transcription-gt/slakh-keys-manifest.json",
    ]
    excluded_tracks = {"Track02003", "Track02061", "Track01905", "Track01980"}
    for path in manifests:
        for row in json.loads(path.read_text()):
            if row["split"] == "test" and 80 <= row["program"] <= 95:
                rows[row["id"]] = row
    rng = random.Random(SEED)
    selected: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    tracks = set(excluded_tracks)
    for family, low, high in (("lead", 80, 87), ("pad", 88, 95)):
        pool = sorted(
            (r for r in rows.values() if low <= r["program"] <= high), key=lambda r: r["id"]
        )
        rng.shuffle(pool)
        accepted = 0
        for row in pool:
            if row["group"] in tracks:
                excluded.append({"id": row["id"], "reason": "repeat/backing track"})
                continue
            try:
                notes, frames = choose_excerpt(row)
            except ValueError as exc:
                excluded.append({"id": row["id"], "reason": str(exc)})
                continue
            selected.append(
                {
                    "id": f"slakh-{accepted:02}-{family}",
                    "kind": "slakh",
                    "family": family,
                    "source_id": row["id"],
                    "track": row["group"],
                    "source": row["source"],
                    "source_sha256": row["source_sha256"],
                    "original_source": row["original_source"],
                    "original_sha256": row["original_sha256"],
                    "source_url": row["audio_url"],
                    "label": row["label"],
                    "label_sha256": row["label_sha256"],
                    "label_url": row["label_url"],
                    "clip_offset": row["offset"],
                    "program": row["program"],
                    "frames": frames,
                    "notes": notes,
                }
            )
            tracks.add(row["group"])
            accepted += 1
            if accepted == 4:
                break
        if accepted != 4:
            raise ValueError(f"Insufficient complete independent Slakh {family} sources")
    notes = midi_notes(common_midi)
    phrase = read_midi(common_midi)
    for name, edits in SURGE_RECIPES.items():
        selected.append(
            {
                "id": f"surge-{name}",
                "kind": "surge",
                "family": "generated",
                "source": str(common_midi),
                "source_sha256": sha(common_midi),
                "recipes": edits,
                "notes": notes,
                "frames": int((phrase.duration_seconds + 0.85) * RATE),
            }
        )
    dump(
        root / "selection.json",
        {
            "seed": SEED,
            "sources": selected,
            "rejected": excluded,
            "manifest_sha256": {str(path): sha(path) for path in manifests},
            "licenses": {
                "slakh": "Slakh2100 Redux, CC BY 4.0; https://zenodo.org/records/4599666",
                "surge": "Surge XT 1.3.4, GPL-3.0-or-later; "
                "https://github.com/surge-synthesizer/releases-xt/releases/tag/1.3.4",
                "surge_render": "https://surge-synthesizer.github.io/faq/",
            },
        },
    )


def save_target(directory: Path, item: dict[str, Any], audio: Audio, extra: dict[str, Any]) -> None:
    if audio.ndim == 1:
        audio = audio[None, :]
    if audio.shape[0] == 1:
        audio = np.repeat(audio, 2, axis=0)
    frames = item["frames"]
    if audio.shape[1] == frames - 1:
        audio = np.pad(audio, ((0, 0), (0, 1)))
    if audio.shape != (2, frames) or not np.isfinite(audio).all():
        raise ValueError("Invalid target audio shape or samples")
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-7:
        raise ValueError("Silent target audio")
    gain = min(1.0, 0.8 / peak)
    target = directory / "target.wav"
    write_raw_wav(target, np.asarray(audio * gain, dtype=np.float32), RATE)
    dump(
        directory / "item.json",
        {
            **item,
            **extra,
            "target_peak_before_gain": peak,
            "target_gain": gain,
            "target_sha256": sha(target),
            "known_midi_sha256": sha(directory / "known.mid"),
        },
    )


def render_slakh(root: Path) -> None:
    selection = json.loads((root / "selection.json").read_text())
    for item in selection["sources"]:
        if item["kind"] != "slakh":
            continue
        directory = root / "cases" / item["id"]
        directory.mkdir(parents=True, exist_ok=False)
        source = Path(item["source"])
        if sha(source) != item["source_sha256"] or sha(Path(item["label"])) != item["label_sha256"]:
            raise ValueError("Slakh source or label changed")
        write_notes(directory / "known.mid", item["notes"])
        audio, rate = read_wav(source, RATE)
        if rate != RATE:
            raise ValueError("Slakh resample mismatch")
        save_target(directory, item, audio[:, : item["frames"]], {})
        print(item["id"], item["source_id"], item["frames"] / RATE, flush=True)


def render_surge(root: Path, plugin_path: Path, license_path: Path) -> None:
    selection = json.loads((root / "selection.json").read_text())
    executable = plugin_path / "Contents/MacOS/Surge XT"
    identity = {
        "plugin": str(plugin_path),
        "executable_sha256": sha(executable),
        "license": str(license_path),
        "license_sha256": sha(license_path),
    }
    for item in selection["sources"]:
        if item["kind"] != "surge":
            continue
        directory = root / "cases" / item["id"]
        if (directory / "item.json").exists():
            completed = json.loads((directory / "item.json").read_text())
            if any(completed[k] != v for k, v in item.items()) or (
                sha(directory / "target.wav") != completed["target_sha256"]
                or sha(directory / "known.mid") != completed["known_midi_sha256"]
                or sha(directory / "target.vstpreset") != completed["target_preset_sha256"]
            ):
                raise ValueError("Completed Surge target changed")
            continue
        directory.mkdir(parents=True, exist_ok=False)
        midi = Path(item["source"])
        if sha(midi) != item["source_sha256"]:
            raise ValueError("Surge reference MIDI changed")
        shutil.copyfile(midi, directory / "known.mid")
        phrase = read_midi(midi)
        plugin: Any = load_plugin(str(plugin_path))
        if not plugin.is_instrument or plugin.name != "Surge XT":
            raise ValueError("Expected Surge XT instrument")
        requested = item["recipes"]
        readback = {}
        for key, value in requested.items():
            if isinstance(value, str):
                setattr(plugin, key, value)
            else:
                plugin.parameters[key].raw_value = value
        controls = {key: plugin.parameters[key] for key in requested}
        for key, value in requested.items():
            parameter = controls[key]
            # Discrete controls use exact display labels; numeric controls retain normalized state.
            if isinstance(value, str) and parameter.string_value != value:
                raise ValueError(f"Unmatched Surge setting {key}")
            readback[key] = {"raw": parameter.raw_value, "label": parameter.string_value}
        # The reference is the actual live Surge render, not a claim of transferable settings.
        # The plugin normalizes some controller readbacks differently on VST3 preset reopen.
        preset = directory / "target.vstpreset"
        with preset.open("xb") as handle:
            handle.write(bytes(plugin.preset_data))
        audio = np.asarray(
            plugin(
                list(phrase.events),
                duration=item["frames"] / RATE,
                sample_rate=RATE,
                num_channels=2,
                buffer_size=512,
                reset=True,
            ),
            dtype=np.float32,
        )
        # Engine changes invalidate some of the old parameter handles. Inspect the
        # actual post-render control names; renamed controls do not invalidate the
        # audio reference (this is not a serialized-patch ground-truth experiment).
        post_render: dict[str, Any] = {}
        current = plugin.parameters
        for key, parameter in current.items():
            if key not in requested and not key.startswith(("a_osc_1_", "a_osc_2_")):
                continue
            try:
                post_render[key] = {"raw": parameter.raw_value, "label": parameter.string_value}
            except AttributeError as exc:
                post_render[key] = {"readback_error": str(exc)}
        missing = sorted(set(requested) - current.keys())
        del controls
        del plugin
        save_target(
            directory,
            item,
            audio,
            {
                **identity,
                "requested": requested,
                "readback": readback,
                "post_render_readback": post_render,
                "post_render_requested_keys_missing": missing,
                "target_preset_sha256": sha(preset),
                "render_source": "fresh_live_controller_state; preset reopen not claimed",
            },
        )
        print(item["id"], readback, flush=True)


def prepare(root: Path, prior: Path) -> None:
    selection = json.loads((root / "selection.json").read_text())
    model = json.loads((prior / "synth-tone/round2/tune/batch-00/job.json").read_text())
    dataset = prior / "separation-sdr/datasets/slakh-test-excerpts"
    rng = np.random.default_rng(SEED)
    rows = []
    jobs = []
    mixture_root = root / "mixtures"
    mixture_root.mkdir(exist_ok=False)
    for index, (kind, track) in enumerate((("slakh", "Track01905"), ("surge", "Track01980"))):
        files = [dataset / track / f"{stem}.wav" for stem in ("bass", "drums", "guitar")]
        bed = np.sum(np.stack([read_wav(path, RATE)[0] for path in files]), axis=0)
        batch = mixture_root / f"batch-{index:02}"
        batch.mkdir()
        chunks: list[Audio] = []
        offset = 0
        for item in selection["sources"]:
            if item["kind"] != kind:
                continue
            directory = root / "cases" / item["id"]
            receipt = json.loads((directory / "item.json").read_text())
            path = directory / "target.wav"
            if sha(path) != receipt["target_sha256"]:
                raise ValueError("Cross-synth target changed")
            target, rate = read_wav(path)
            count = target.shape[1]
            for _ in range(100):
                pos = int(rng.integers(0, bed.shape[1] - count))
                backing = bed[:, pos : pos + count]
                rms = float(np.sqrt(np.mean(backing**2)))
                if rms > 0.001:
                    break
            else:
                raise ValueError("No active backing excerpt")
            snr = float(rng.choice([-6.0, 0.0, 6.0]))
            mix = target + backing * (float(np.sqrt(np.mean(target**2))) / rms / 10 ** (snr / 20))
            gain = min(1.0, 0.9 / float(np.max(np.abs(mix))))
            if rate != RATE:
                raise ValueError("Cross-synth target sample rate changed")
            chunks.extend(
                (np.asarray(mix * gain, dtype=np.float32), np.zeros((2, RATE), dtype=np.float32))
            )
            rows.append(
                {
                    "id": item["id"],
                    "kind": kind,
                    "offset": offset,
                    "count": count,
                    "batch": str(batch),
                    "snr_db": snr,
                    "gain": gain,
                    "backing_offset": pos,
                    "backing_sha256": {str(p): sha(p) for p in files},
                }
            )
            offset += count + RATE
        mix_path = batch / "mix.wav"
        write_raw_wav(mix_path, np.concatenate(chunks, axis=1), RATE)
        job = batch / "job.json"
        dump(
            job,
            {
                **model,
                "input": str(mix_path),
                "input_sha256": sha(mix_path),
                "output": str(batch / "separated"),
                "targets": ["synth"],
                "strict_targets": True,
            },
        )
        jobs.append(str(job))
    dump(
        mixture_root / "manifest.json",
        {
            "selection_sha256": sha(root / "selection.json"),
            "segments": rows,
            "model_sha256": model["model_sha256"],
            "jobs": jobs,
        },
    )


def extract(root: Path) -> None:
    manifest = json.loads((root / "mixtures/manifest.json").read_text())
    if manifest["selection_sha256"] != sha(root / "selection.json"):
        raise ValueError("Cross-synth selection changed")
    stems: dict[str, Audio] = {}
    rows = []
    for segment in manifest["segments"]:
        batch = segment["batch"]
        if batch not in stems:
            folder = Path(batch)
            job = json.loads((folder / "job.json").read_text())
            raw = folder / "separated"
            receipt = json.loads((raw / "raw-manifest.json").read_text())
            if (
                receipt["status"] != "complete"
                or receipt["model_sha256"] != manifest["model_sha256"]
            ):
                raise ValueError("Cross-synth separator not complete")
            if (
                receipt["input_sha256"] != job["input_sha256"]
                or sha(Path(job["input"])) != job["input_sha256"]
            ):
                raise ValueError("Cross-synth separator input changed")
            audio, rate = read_wav(raw / "synth.wav", RATE)
            if rate != RATE:
                raise ValueError("Cross-synth separator resample failed")
            stems[batch] = audio
        directory = root / "cases" / segment["id"]
        count, offset = segment["count"], segment["offset"]
        clip = stems[batch][:, offset : offset + count]
        if clip.shape != (2, count):
            raise ValueError("Wrong cross-synth separator timeline")
        reference = directory / "reference.wav"
        write_raw_wav(reference, np.asarray(clip, dtype=np.float32), RATE)
        rows.append({**segment, "reference": str(reference), "sha256": sha(reference)})
    dump(
        root / "references.json",
        {"mixture_sha256": sha(root / "mixtures/manifest.json"), "items": rows},
    )


def estimated_midis(root: Path, note_receipts: Path) -> None:
    predictions = json.loads(note_receipts.read_text())
    rows = []
    for item in predictions["items"]:
        directory = root / "cases" / item["id"]
        source = directory / "reference.wav"
        if sha(source) != item["source_sha256"]:
            raise ValueError("Transcribed reference changed")
        receipt = json.loads((directory / "item.json").read_text())
        horizon = receipt["frames"] / RATE
        notes = []
        for note in item["notes"]:
            start, end = max(0.0, note["start"]), min(horizon - 0.01, note["end"])
            if end - start >= 0.001:
                notes.append({"start": start, "end": end, "pitch": note["pitch"], "velocity": 92})
        output = {
            "id": item["id"],
            "notes": notes,
            "known": receipt["notes"],
            "source_sha256": item["source_sha256"],
        }
        if notes:
            path = directory / "estimated.mid"
            write_notes(path, notes)
            output["midi_sha256"] = sha(path)
        else:
            output["error"] = "No usable estimated notes"
        rows.append(output)
    dump(root / "estimated.json", {"model": predictions["model"], "items": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--midi", type=Path)
    parser.add_argument("--plugin", type=Path)
    parser.add_argument("--license", type=Path)
    parser.add_argument("--note-receipts", type=Path)
    parser.add_argument(
        "--stage",
        choices=("select", "slakh", "surge", "prepare", "extract", "estimated-midi"),
        required=True,
    )
    args = parser.parse_args()
    if args.stage == "select" and args.prior and args.midi:
        select(args.root, args.prior, args.midi)
    elif args.stage == "slakh":
        render_slakh(args.root)
    elif args.stage == "surge" and args.plugin and args.license:
        render_surge(args.root, args.plugin, args.license)
    elif args.stage == "prepare" and args.prior:
        prepare(args.root, args.prior)
    elif args.stage == "extract":
        extract(args.root)
    elif args.stage == "estimated-midi" and args.note_receipts:
        estimated_midis(args.root, args.note_receipts)
    else:
        parser.error("Missing arguments for stage")
