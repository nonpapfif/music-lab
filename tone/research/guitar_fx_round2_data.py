"""Render independently configured Archetype AU grids and prepare separation batches."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard import load_plugin  # type: ignore[attr-defined]
from pedalboard.io import AudioFile

from guitar_fx import features, read_audio
from research.guitar_fx_au import PLUGINS
from research.guitar_fx_evaluate import normalize

DURATION = 4
AU_RATE = 48000
SEP_RATE = 44100
GUARD = 1
FAMILIES = ("drive", "compression", "modulation", "delay", "reverb")
NAMES = ("Nolly", "Cory Wong", "Tim Henson")

# Flags in FAMILIES order. Each setting is applied independently to each split's performances.
# Train uses 8 rows; tune/test use 4 different, independently drawn control configurations.
FLAGS = (
    (0, 0, 0, 0, 0), (1, 0, 1, 0, 1), (0, 1, 0, 1, 1), (1, 1, 1, 1, 0),
    (1, 0, 0, 1, 0), (0, 1, 1, 0, 0), (0, 0, 1, 1, 1), (1, 1, 0, 0, 1),
)
SWITCHES = {
    "Nolly": ("overdrive_1_active", "compressor_active", None,
              "delay_2_active", "reverb_active"),
    "Cory Wong": ("the_tuber_active", "the_4th_position_comp_active", "the_80s_chorus_active",
                  "delay_y_y_active", "the_wash_active"),
    "Tim Henson": ("overdrive_active", "compressor_active", "chorus_active",
                   "delay_active", "reverb_active"),
}
DRIVE = {"Nolly": "overdrive_1_drive", "Cory Wong": "the_tuber_drive",
         "Tim Henson": "overdrive_drive"}
COMP = {"Nolly": "compressor_compression", "Cory Wong": "the_4th_position_comp_compression",
        "Tim Henson": "compressor_compression"}


def values_for(plugin: Any, name: str, flags: tuple[int, ...],
               rng: np.random.Generator) -> dict[str, Any]:
    values: dict[str, Any] = {key: False for key in PLUGINS[name]["disable"]}
    values.update({key: True for key in ("active_pre_fx_section", "active_amp_section",
                                        "active_cab_section", "active_post_fx_section")
                   if key in plugin.parameters})
    values.update(input_gain=float(rng.uniform(-5, 5)), output_gain=-8.,
                  cab_l_active=True, cab_r_active=bool(rng.random() < .25),
                  cab_l_position=float(rng.uniform(.1, .85)),
                  cab_l_distance=float(rng.uniform(0, .55)), transpose="0 st")
    amps = plugin.parameters["amp_type"].valid_values
    amp = str(rng.choice(amps))
    values["amp_type"] = amp
    # Vary every available amp gain/EQ (only the selected amp is audible).
    for key in plugin.parameters:
        if key.endswith("_amp_gain") or key in (
                "the_clean_machine_volume", "the_amp_snob_volume", "d_i_funk_console_tube_sat"):
            values[key] = float(rng.uniform(15, 85))
        if key.endswith(("_amp_bass", "_amp_treble")) or key in (
                "the_clean_machine_bass", "the_clean_machine_treble",
                "the_amp_snob_bass", "the_amp_snob_treble"):
            values[key] = float(rng.uniform(20, 80))
    for switch, flag in zip(SWITCHES[name], flags, strict=True):
        if switch is not None:
            values[switch] = bool(flag)
    values[DRIVE[name]] = float(rng.uniform(25, 90))
    values[COMP[name]] = float(rng.uniform(30, 85))
    delay_ms = float(rng.uniform(125, 650))
    feedback, mix = float(rng.uniform(20, 48)), float(rng.uniform(22, 55))
    if name == "Nolly":
        values.update(delay_2_sync="Free", delay_2_time=delay_ms,
                      delay_2_feedback=feedback, delay_2_mix=mix,
                      reverb_mix=float(rng.uniform(20, 45)))
        # Explicit string exposed by the plugin parameter; no conversion from percent.
        allowed = plugin.parameters["reverb_decay"].valid_values
        values["reverb_decay"] = min(allowed, key=lambda v: abs(float(v.rstrip("s"))-1.4))
    elif name == "Cory Wong":
        values.update(the_80s_chorus_mix=float(rng.uniform(35, 90)),
                      the_80s_chorus_rate=float(rng.uniform(.5, 2.9)),
                      delay_y_y_sync="Free", delay_y_y_time_l=delay_ms,
                      delay_y_y_time_r=delay_ms, delay_y_y_mix=mix, delay_y_y_feedback=feedback,
                      the_wash_mix=float(rng.uniform(20, 48)),
                      the_wash_decay=float(rng.uniform(20, 55)))
    else:
        values.update(chorus_mix=float(rng.uniform(35, 90)), delay_sync="Free",
                      delay_time=delay_ms, delay_feedback=feedback, delay_mix=mix,
                      reverb_mix=float(rng.uniform(20, 48)),
                      reverb_decay=float(rng.uniform(20, 55)))
    return values


def configure(plugin: Any, values: dict[str, Any]) -> dict[str, Any]:
    for key, value in values.items():
        if key not in plugin.parameters:
            raise ValueError(f"Missing AU parameter: {key}")
        setattr(plugin, key, value)
    readback: dict[str, Any] = {}
    for key, value in values.items():
        actual = getattr(plugin, key)
        if isinstance(value, bool):
            if actual != value:
                raise ValueError(f"Incorrect boolean readback {key}: {actual}")
            readback[key] = bool(actual)
        elif isinstance(value, float):
            actual_float = float(actual)
            # AU controls can quantize to 1% or several ms.
            tolerance = 4.0 if "time" in key else 1.1
            if abs(actual_float-value) > tolerance:
                raise ValueError(f"Incorrect numeric readback {key}: {actual} != {value}")
            readback[key] = actual_float
        else:
            if str(actual) != value:
                raise ValueError(
                    f"Incorrect enumeration readback {key}: {actual} != {value}"
                )
            readback[key] = str(actual)
    return readback


def nominal_controls(name: str, values: dict[str, Any]) -> dict[str, float]:
    """Exact dial coordinates, not universal amp/cab acoustics."""
    truth: dict[str, float] = {}
    for key in ("cab_l_position", "cab_l_distance"):
        if key in values:
            truth[key] = float(values[key])
    if name in ("Nolly", "Tim Henson"):
        prefix = str(values["amp_type"]).lower() + "_amp"
        truth["amp_gain_fraction"] = values[f"{prefix}_gain"]/100
    else:
        amp = str(values["amp_type"]).lower()
        prefix = ("the_clean_machine" if "clean" in amp else
                  "the_amp_snob" if "snob" in amp else "")
    if prefix and f"{prefix}_bass" in values and f"{prefix}_treble" in values:
        truth["amp_eq_dial_difference"] = float(
            values[f"{prefix}_treble"]-values[f"{prefix}_bass"])/100
    return truth


def truth_for(name: str, values: dict[str, Any]) -> dict[str, Any]:
    truth: dict[str, Any] = {"pitch": "none", "wah": "none"}
    for family, key in zip(FAMILIES, SWITCHES[name], strict=True):
        active = key is not None and values[key]
        truth[f"presence_{family}"] = "on" if active else "none"
        if family == "reverb" and active:
            # The AU's active reverb is not labelled as a synthetic room or hall.
            continue
        on_label = {"drive": "overdrive", "modulation": "chorus"}.get(family, "on")
        truth[family] = on_label if active else "none"
    if truth["presence_delay"] == "on":
        delay = {"Nolly": "delay_2", "Cory Wong": "delay_y_y", "Tim Henson": "delay"}[name]
        time = "delay_y_y_time_l" if name == "Cory Wong" else f"{delay}_time"
        truth.update(delay_ms=values[time], delay_feedback=values[f"{delay}_feedback"]/100,
                     delay_mix=values[f"{delay}_mix"]/100)
    if truth["presence_modulation"] == "on" and name == "Cory Wong":
        truth["mod_rate_hz"] = values["the_80s_chorus_rate"]
    if truth["presence_reverb"] == "on" and name == "Nolly":
        truth["reverb_decay_s"] = float(values["reverb_decay"].rstrip("s"))
    truth.update(nominal_controls(name, values))
    # No physical gain class, cabinet class, EQ tilt, or compressor ratio is fabricated.
    return truth


def write(path: Path, audio: np.ndarray, rate: int) -> None:
    with AudioFile(str(path), "w", rate, audio.shape[0]) as out:
        out.write(audio)


def _render_au(root: Path, name: str) -> None:
    out = root/"round2"/"au"
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root/"data/guitarset/manifest.json").read_text())
    expected = {f"{name.replace(' ', '_')}-{split}-{i:02d}.json"
                for split in ("train", "tune", "test")
                for i in range(8 if split == "train" else 4)}
    if all((out/key).exists() for key in expected):
        print(f"{name} grid already complete", flush=True)
        return
    plugin: Any = load_plugin(
        f"/Library/Audio/Plug-Ins/Components/Archetype {name} X.component")
    name_id = NAMES.index(name)
    for split_id, split in enumerate(("train", "tune", "test")):
        sources = [row for row in manifest if row["split"] == split]
        # Each grid render is confined to a split, so tails cannot cross split boundaries.
        inputs = []
        for item in sources:
            with AudioFile(item["path"]).resampled_to(AU_RATE) as source:
                source.seek(AU_RATE)
                dry = source.read(3*AU_RATE)
            dry = normalize(dry, .12)
            audio = np.pad(np.repeat(dry, 2, axis=0), ((0, 0), (0, 2*AU_RATE)))
            inputs.append(audio)
        joined = np.concatenate(inputs, axis=1)
        for case_index, flags in enumerate(FLAGS if split == "train" else FLAGS[:4]):
            key = f"{name.replace(' ', '_')}-{split}-{case_index:02d}"
            receipt = out/f"{key}.json"
            if receipt.exists():
                continue
            rng = np.random.default_rng(1403+name_id*1000+split_id*100+case_index)
            requested = values_for(plugin, name, flags, rng)
            actual = configure(plugin, requested)
            truth = truth_for(name, actual)
            all_parameters = {k: str(getattr(plugin, k)) for k in plugin.parameters}
            processed = plugin(joined, AU_RATE, reset=True)
            rows = []
            for i, item in enumerate(sources):
                start = i*(DURATION+GUARD)*AU_RATE
                audio = normalize(processed[:, start:start+DURATION*AU_RATE], .1)
                dest = out/f"{key}-{item['id']}.wav"
                write(dest, audio, AU_RATE)
                vector, measurements = features(read_audio(dest, 0, DURATION))
                rows.append({"id": dest.stem, "source": item["id"], "split": split,
                             "case": key, "domain": "au", "plugin": name,
                             "path": str(dest), "truth": truth, "features": vector,
                             "measurements": measurements})
            temporary = receipt.with_suffix(".tmp")
            temporary.write_text(json.dumps({
                "requested": requested, "readback": actual, "all_parameters": all_parameters,
                "rows": rows,
            }, indent=2))
            temporary.replace(receipt)
            print(key, len(rows), flush=True)



def render_au(root: Path, name: str) -> None:
    folder = root/"round2"/"logs"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/f"{name}-render.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"{name} already rendering", flush=True)
            return
        _render_au(root, name)

def read_au(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((root/"round2"/"au").glob("*.json")):
        receipt = json.loads(path.read_text())
        for row in receipt["rows"]:
            row["truth"].update(nominal_controls(row["plugin"], receipt["readback"]))
            rows.append(row)
    return rows


def validate_au_grid(rows: list[dict[str, Any]], source_manifest: list[dict[str, Any]]) -> None:
    expected = {r["id"]: r["split"] for r in source_manifest}
    counts: dict[tuple[str, str], int] = {}
    ids = set()
    for row in rows:
        if expected[row["source"]] != row["split"] or row["id"] in ids:
            raise ValueError("Invalid or duplicate AU source/split")
        ids.add(row["id"])
        key = (row["source"], row["plugin"])
        counts[key] = counts.get(key, 0)+1
    for source, split in expected.items():
        for plugin in NAMES:
            if counts.get((source, plugin), 0) != (8 if split == "train" else 4):
                raise ValueError(f"Incomplete AU grid: {source} / {plugin}")


def add_presence(row: dict[str, Any]) -> dict[str, Any]:
    label = dict(row["truth"])
    for family in FAMILIES:
        label[f"presence_{family}"] = "none" if label[family] == "none" else "on"
    return dict(row, truth=label)


def select_for_separation(root: Path) -> list[dict[str, Any]]:
    """Fixed per-source selection independent of predictions and test performance."""
    au = read_au(root)
    validate_au_grid(au, json.loads((root/"data/guitarset/manifest.json").read_text()))
    pb = [add_presence(dict(r, domain="synthetic")) for r in json.loads(
        (root/"render_features.json").read_text())]
    selected = []
    for i, source in enumerate(sorted({r["source"] for r in pb})):
        pr = [r for r in pb if r["source"] == source]
        ar = [r for r in au if r["source"] == source]
        if len(ar) < 12:
            raise ValueError(f"Missing AU grid for {source}")
        count = 3 if pr[0]["split"] == "test" else 2
        for j in range(count):
            # Rotate case indices and plugin family across each performer.
            plugin = NAMES[(i+j) % len(NAMES)]
            pool = [r for r in ar if r["plugin"] == plugin]
            selected.append(pool[(i+2*j) % len(pool)])
            selected.append(pr[(i*3+j*7) % len(pr)])
    return selected


def prepare(root: Path, backing: Path) -> None:
    output = root/"round2"/"sep"
    output.mkdir(parents=True, exist_ok=True)
    selected = select_for_separation(root)
    backing_tracks = sorted(p for p in backing.iterdir() if p.is_dir() and
                            all((p/f"{part}.wav").is_file()
                                for part in ("drums", "bass", "piano")))
    if len(backing_tracks) < 6:
        raise ValueError("Need six or more separate accompaniment tracks")
    track_splits = {"train": backing_tracks[:-4], "tune": backing_tracks[-4:-2],
                    "test": backing_tracks[-2:]}
    hashes = {
        str(p/f"{part}.wav"): hashlib.sha256((p/f"{part}.wav").read_bytes()).hexdigest()
        for p in backing_tracks for part in ("drums", "bass", "piano")
    }
    (output/"backing hashes.json").write_text(json.dumps(hashes, indent=2))
    for split in ("train", "tune", "test"):
        items = [r for r in selected if r["split"] == split]
        for batch_index in range(0, len(items), 24):
            batch = output/f"{split}-{batch_index//24:02d}"
            batch.mkdir(exist_ok=True)
            if (batch/"manifest.json").exists():
                if not (batch/"mix.wav").exists():
                    raise ValueError(f"Missing saved mix: {batch}")
                continue
            rows = []
            pieces = []
            for i, item in enumerate(items[batch_index:batch_index+24]):
                rng = np.random.default_rng(61020+batch_index+i+1000*len(split))
                track = track_splits[split][int(rng.integers(len(track_splits[split])))]
                offset = float(rng.uniform(1, 23))
                mix_snr = float(rng.choice([-5, 0, 5]))
                with AudioFile(item["path"]).resampled_to(SEP_RATE) as f:
                    guitar = f.read(DURATION*SEP_RATE)
                guitar = np.asarray(guitar, np.float32)
                expected = DURATION*SEP_RATE
                if guitar.shape[1] < expected:
                    guitar = np.pad(guitar, ((0, 0), (0, expected-guitar.shape[1])))
                guitar = guitar[:, :expected]
                if guitar.shape[0] == 1:
                    guitar = np.repeat(guitar, 2, axis=0)
                for _ in range(4):
                    backing_audio = np.zeros_like(guitar)
                    for part in ("drums", "bass", "piano"):
                        with AudioFile(str(track/f"{part}.wav")).resampled_to(SEP_RATE) as f:
                            f.seek(int(offset*SEP_RATE))
                            raw = f.read(DURATION*SEP_RATE)
                            backing_audio[:, :raw.shape[1]] += raw.mean(axis=0)
                    bg_rms = float(np.sqrt(np.mean(backing_audio**2)))
                    if bg_rms >= 1e-5:
                        break
                    offset = float(rng.uniform(1, 23))
                else:
                    raise ValueError(f"Silent backing: {track} at {offset}")
                guitar = normalize(guitar, .08)
                guitar_rms = float(np.sqrt(np.mean(guitar**2)))
                backing_audio *= guitar_rms/(bg_rms*10**(mix_snr/20))
                signal = guitar+backing_audio
                scale = min(1., .95/float(np.abs(signal).max()))
                ref = batch/f"reference-{i:02d}.wav"
                write(ref, guitar*scale, SEP_RATE)
                pieces += [signal*scale, np.zeros((2, GUARD*SEP_RATE), np.float32)]
                rows.append({k: item[k] for k in ("id", "source", "split", "truth", "domain",
                                                  "case", "path")} | {
                    "reference": str(ref), "start_s": i*(DURATION+GUARD),
                    "duration_s": DURATION, "backing": str(track), "backing_start_s": offset,
                    "guitar_to_backing_db": mix_snr,
                })
            write(batch/"mix.wav", np.concatenate(pieces, axis=1), SEP_RATE)
            (batch/"manifest.json").write_text(json.dumps(rows, indent=2))
            print(batch.name, len(rows), flush=True)


def collect_separated(root: Path) -> None:
    output = root/"round2"/"sep"
    rows = []
    for batch in sorted(output.glob("*/manifest.json")):
        folder = batch.parent
        receipt = folder/"separated"/"manifest.json"
        if not receipt.exists() or json.loads(receipt.read_text())["status"] != "completed":
            continue
        guitar = folder/"separated"/"guitar.flac"
        for item in json.loads(batch.read_text()):
            ref = read_audio(Path(item["reference"]), 0, DURATION).mean(axis=0)
            data = read_audio(guitar, item["start_s"], DURATION)
            est = data.mean(axis=0)
            n = min(len(ref), len(est))
            ref, est = ref[:n], est[:n]
            target = ref*(np.dot(ref, est)/max(float(np.dot(ref, ref)), 1e-12))
            sdr = 10*np.log10(max(float(np.dot(target, target)), 1e-12)
                              / max(float(np.sum((est-target)**2)), 1e-12))
            row = dict(item, source_domain=item["domain"], domain="separated",
                       path=str(guitar), id=f"sep-{item['id']}", si_sdr_db=float(sdr))
            try:
                vector, measurements = features(data)
            except ValueError as exc:
                row["error"] = str(exc)
            else:
                row.update(features=vector, measurements=measurements)
            rows.append(row)
    (root/"round2"/"separated_features.json").write_text(json.dumps(rows, indent=2))
    print("Separated clips:", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plugin", choices=NAMES)
    mode.add_argument("--backing", type=Path)
    mode.add_argument("--collect-separated", action="store_true")
    args = parser.parse_args()
    if args.plugin:
        render_au(args.root, args.plugin)
    elif args.backing:
        prepare(args.root, args.backing)
    else:
        collect_separated(args.root)
