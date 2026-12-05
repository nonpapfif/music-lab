"""Create independent edited MiniFreak targets and default-separator jobs."""

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from minifreak_lab._file_hash import sha
from minifreak_lab.match_features import Audio, read_wav
from minifreak_lab.match_render import (
    MiniFreakRenderer,
    PatchInspection,
    RenderConfig,
    write_raw_wav,
)
from minifreak_lab.presets import parameter_definitions
from research.synth_stem_holdout import (
    _state_hash,
    audit_cache,
    prior_states_and_hashes,
    select_paths,
)
from research.synth_tone_eval import performance

RATE = 48000
SEED = 2026120304
GROUPS = ("oscillator", "filter", "envelope", "lfo", "unison", "fx")


def dump(path: Path, value: Any) -> None:
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def perturb(info: PatchInspection, index: int) -> tuple[str, dict[str, float]]:
    """Generate reproducibly edited settings, independent of measured target audio."""
    rng = random.Random(SEED + index)
    raw = info.raw_values
    group = GROUPS[index % len(GROUPS)]

    def move(key: str) -> float:
        current = raw[key]
        sign = rng.choice((-1, 1)) if 0.25 <= current <= 0.75 else (1 if current < 0.25 else -1)
        return round(min(1.0, max(0.0, current + sign * rng.uniform(0.12, 0.30))), 6)

    def other(key: str, options: list[float]) -> float:
        return rng.choice([v for v in options if abs(v - raw[key]) > 0.0002])

    if group == "oscillator":
        slot = rng.choice([s for s in info.oscillators if s.path_active])
        edits = {knob.name: move(knob.name) for knob in rng.sample(list(slot.knobs), 2)}
        if index % 12 == 0:
            values = [e.value for e in slot.engines if e.role == "source"]
            edits[slot.type_key] = other(slot.type_key, values)
    elif group == "filter":
        keys = rng.sample(["Vcf_Cutoff", "Vcf_Resonance", "Vcf_EnvAmount"], 2)
        edits = {key: move(key) for key in keys}
        if index % 12 == 1:
            n = len(parameter_definitions()["Vcf_Type"]["items"])
            edits["Vcf_Type"] = other("Vcf_Type", [i / (n - 1) for i in range(n)])
    elif group == "envelope":
        keys = rng.sample(["Env_Attack", "Env_Decay", "Env_Sustain", "Env_Release"], 2)
        edits = {key: move(key) for key in keys}
        edits["Vcf_EnvAmount"] = move("Vcf_EnvAmount")
    elif group == "lfo":
        slot_id = rng.choice((1, 2))
        prefix = f"LFO{slot_id}_"
        matrix_key = f"Mx_Dot_{(slot_id + 1) * 4 + rng.choice((1, 2, 3))}"
        edits = {
            prefix + "SyncEn": 0.0,
            prefix + "Rate": move(prefix + "Rate"),
            prefix + "Wave": other(prefix + "Wave", [i / 8 for i in range(8)]),
            matrix_key: 0.72 if raw[matrix_key] < 0.5 else 0.28,
        }
    elif group == "unison":
        edits = {
            "Gen_NoteMode": 1 / 3,
            "Gen_UnisonMode": 0.0,
            "Gen_UnisonCount": other("Gen_UnisonCount", [i / 4 for i in range(5)]),
            "Gen_UnisonSpread": move("Gen_UnisonSpread"),
        }
    else:
        enabled = [slot for slot in info.fx_slots if slot.enabled]
        slot_fx = rng.choice(enabled or list(info.fx_slots))
        prefix = f"FX{slot_fx.slot}_"
        edits = {
            prefix + "Enable": 1.0,
            prefix + "Param1": move(prefix + "Param1"),
            prefix + "Param3": move(prefix + "Param3"),
        }
    return group, {key: v for key, v in edits.items() if abs(raw[key] - v) > 0.0002}


def select(root: Path, prior: Path) -> None:
    selection = root / "identity"
    select_paths([prior / "synth-tone", prior / "minifreak-match"], selection, total=45)
    audit_cache(
        selection,
        Path("/Volumes/external/music/minifreak/stem-match-cache-20261123"),
        prior / "synth-tone/cached/verified-artifacts.json",
    )
    manifest = json.loads((selection / "selection.json").read_text())
    # Randomize split order separately from group assignment, before any renders.
    sources = manifest["sources"]
    rng = random.Random(SEED)
    tuning = set()
    for group_index in range(len(GROUPS)):
        group = list(range(group_index, len(sources), len(GROUPS)))
        rng.shuffle(group)
        tuning.update(group[: 3 if group_index < 3 else 2])
    dump(
        root / "split.json",
        {
            "selection_sha256": sha(selection / "selection.json"),
            "seed": SEED,
            "sources": [
                {
                    **source,
                    "id": f"{i:02}",
                    "split": "tune" if i in tuning else "test",
                    "group": GROUPS[i % len(GROUPS)],
                }
                for i, source in enumerate(sources)
            ],
        },
    )


def build(root: Path) -> None:
    selection = root / "identity"
    split = json.loads((root / "split.json").read_text())
    if split["selection_sha256"] != sha(selection / "selection.json"):
        raise ValueError("Selection changed")
    exclusion = json.loads((selection / "exclusion.json").read_text())
    states, hashes, _ = prior_states_and_hashes(selection, exclusion)
    midi = root / "performance.mid"
    if not midi.exists():
        performance(midi)
    config = RenderConfig(tail_seconds=0.85)
    with MiniFreakRenderer(midi_path=midi, config=config) as renderer:
        identity = {
            "plugin": renderer.plugin_identity,
            "midi_sha256": sha(midi),
            "split_sha256": sha(root / "split.json"),
            "tail_seconds": config.tail_seconds,
        }
        meta = root / "dataset.json"
        if meta.exists():
            if json.loads(meta.read_text()) != identity:
                raise ValueError("Dataset identity changed")
        else:
            dump(meta, identity)
        used: set[str] = set()
        for item in split["sources"]:
            folder = root / "renders" / item["id"]
            receipt = folder / "item.json"
            if receipt.exists():
                old = json.loads(receipt.read_text())
                used.update(t["state_sha256"] for t in old["takes"].values())
                continue
            folder.mkdir(parents=True, exist_ok=False)
            source = Path(item["path"])
            result: dict[str, Any] = {**item, "takes": {}}
            try:
                if sha(source) != item["source_sha256"] or item["state_sha256"] in states:
                    raise ValueError("Source changed or overlaps prior state")
                info = renderer.inspect(source)
                if info.external_input:
                    raise ValueError("External input required")
                for kind in ("factory", "target"):
                    path = source if kind == "factory" else folder / "factory.vstpreset"
                    edits = (
                        {}
                        if kind == "factory"
                        else perturb(renderer.inspect(path), int(item["id"]))[1]
                    )
                    if kind == "target" and not edits:
                        raise ValueError("No effective requested edit")
                    rendered = renderer.render_candidate(path, edits=edits)
                    if float(np.max(np.abs(rendered.audio))) >= 1 - 1 / 32768:
                        raise ValueError("Render clips")
                    wav, preset = folder / f"{kind}.wav", folder / f"{kind}.vstpreset"
                    write_raw_wav(wav, rendered.audio, RATE)
                    with preset.open("xb") as handle:
                        handle.write(rendered.preset_state)
                    state = _state_hash(preset)
                    if state in states | used or sha(preset) in hashes:
                        raise ValueError("Prior or cross-source parameter-state overlap")
                    used.add(state)
                    result["takes"][kind] = {
                        "edits": edits,
                        "readback": rendered.raw_readback,
                        "state_sha256": state,
                        "wav_sha256": sha(wav),
                        "preset_sha256": sha(preset),
                    }
            except (OSError, RuntimeError, ValueError, IndexError) as exc:
                result["error"] = str(exc)
            dump(receipt, result)
            print(item["id"], item["split"], item["name"], result.get("error", "ok"), flush=True)


def prepare(
    root: Path,
    prior: Path,
    *,
    tracks: tuple[str, str] = ("Track02003", "Track02061"),
    seed: int = SEED,
) -> None:
    model = json.loads((prior / "synth-tone/round2/tune/batch-00/job.json").read_text())
    dataset = prior / "separation-sdr/datasets/slakh-test-excerpts"
    items = [json.loads(p.read_text()) for p in sorted((root / "renders").glob("*/item.json"))]
    split = json.loads((root / "split.json").read_text())
    if len(items) != len(split["sources"]):
        raise ValueError("Render dataset incomplete")
    for name, track in zip(("tune", "test"), tracks, strict=True):
        out = root / name
        out.mkdir(exist_ok=False)
        files = [dataset / track / f"{stem}.wav" for stem in ("guitar", "bass", "drums")]
        bed = sum(read_wav(path, RATE)[0] for path in files)
        rng = np.random.default_rng(seed + int(name == "test"))
        rows, jobs = [], []
        accepted = [r for r in items if r["split"] == name and "error" not in r]
        if len(accepted) < (10 if name == "tune" else 20):
            raise ValueError(f"Too few complete {name} targets: {len(accepted)}")
        rng.shuffle(accepted)
        for start in range(0, len(accepted), 16):
            batch = out / f"batch-{start // 16:02}"
            batch.mkdir()
            chunks: list[Audio] = []
            offset = 0
            for item in accepted[start : start + 16]:
                folder = root / "renders" / item["id"]
                target, rate = read_wav(folder / "target.wav")
                if (
                    rate != RATE
                    or sha(folder / "target.wav") != item["takes"]["target"]["wav_sha256"]
                ):
                    raise ValueError("Target identity changed")
                assert isinstance(bed, np.ndarray)
                count = target.shape[1]
                # Require an active accompaniment excerpt even for sparse Slakh sources.
                for _ in range(100):
                    pos = int(rng.integers(0, bed.shape[1] - count))
                    backing = bed[:, pos : pos + count]
                    rms = float(np.sqrt(np.mean(backing**2)))
                    if rms > 0.001:
                        break
                else:
                    raise ValueError("No active accompaniment excerpt")
                snr = float(rng.choice([-6, 0, 6]))
                mix = target + backing * (
                    float(np.sqrt(np.mean(target**2))) / rms / 10 ** (snr / 20)
                )
                gain = min(1.0, 0.9 / float(np.max(np.abs(mix))))
                chunks.extend(
                    (
                        np.asarray(mix * gain, dtype=np.float32),
                        np.zeros((2, RATE), dtype=np.float32),
                    )
                )
                rows.append(
                    {
                        "id": item["id"],
                        "batch": str(batch),
                        "offset": offset,
                        "count": count,
                        "backing_offset": pos,
                        "snr_db": snr,
                        "gain": gain,
                    }
                )
                offset += count + RATE
            path = batch / "mix.wav"
            write_raw_wav(path, np.concatenate(chunks, axis=1), RATE)
            job = batch / "job.json"
            dump(
                job,
                {
                    **model,
                    "input": str(path),
                    "input_sha256": sha(path),
                    "output": str(batch / "separated"),
                    "targets": ["synth"],
                    "strict_targets": True,
                },
            )
            jobs.append(str(job))
        dump(
            out / "manifest.json",
            {
                "dataset_sha256": sha(root / "dataset.json"),
                "split": name,
                "segments": rows,
                "backing": {str(p): sha(p) for p in files},
                "jobs": jobs,
                "model_sha256": model["model_sha256"],
            },
        )
        print(name, len(accepted), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--stage", choices=("select", "render", "prepare"), required=True)
    args = parser.parse_args()
    if args.stage == "select":
        select(args.root, args.prior)
    elif args.stage == "render":
        build(args.root)
    else:
        prepare(args.root, args.prior)
