"""Create identity-disjoint MiniFreak targets with known LFO rate, wave, route and depth."""

import argparse
import json
import random
import struct
from pathlib import Path
from typing import Any

import numpy as np

from minifreak_lab._file_hash import sha
from minifreak_lab.match_modulation import lfo_route_keys
from minifreak_lab.match_render import (
    MiniFreakRenderer,
    PatchInspection,
    RenderConfig,
    write_raw_wav,
)
from research.synth_search_data import RATE, dump
from research.synth_stem_holdout import (
    _state_hash,
    audit_cache,
    prior_states_and_hashes,
    select_paths,
)
from research.synth_tone_eval import _vlq

SEED = 2026120410
TAIL_SECONDS = 1.0
# Fixed matrix columns, from the plugin's Mod row:column labels.
DESTINATIONS = ("pitch", "wave", "timbre", "cutoff")
WAVES = ("Sin", "Tri", "Saw", "Sqr")
# Bipolar route amount |value - 0.5| ranges; pitch uses a smaller vibrato-like range.
DEPTHS = {
    "pitch": (0.004, 0.025),
    "wave": (0.15, 0.45),
    "timbre": (0.15, 0.45),
    "cutoff": (0.12, 0.40),
}
# Normalized free-running LFO1/2 rate range, calibrated to about 1-8 Hz (see REPORT.md).
RATE_RANGE = (0.38, 0.68)
COUNTS = {"tune": {"lfo": 12, "none": 6}, "test": {"lfo": 24, "none": 12}}
PRIOR = ("synth-tone", "minifreak-match", "synth-search")


def performance(path: Path) -> None:
    """Two long monophonic holds, G3 then G4, so slow pitch and timbre motion is visible."""
    events: list[tuple[int, bytes]] = []
    for start, stop, note in ((48, 2448, 55), (2640, 5040, 67)):
        events.extend(((start, bytes((144, note, 92))), (stop, bytes((128, note, 0)))))
    track = bytearray()
    previous = 0
    for tick, message in sorted(events):
        track.extend(_vlq(tick - previous) + message)
        previous = tick
    track.extend(b"\x00\xff\x2f\x00")
    path.write_bytes(
        b"MThd"
        + struct.pack(">IHHH", 6, 0, 1, 480)
        + b"MTrk"
        + struct.pack(">I", len(track))
        + track
    )


def clear_routes(raw: dict[str, float]) -> dict[str, float]:
    """Zero every fixed and assignable matrix route whose source is LFO1 or LFO2."""
    return {key: 0.5 for slot in (1, 2) for key in lfo_route_keys(slot) if key in raw}


def target_edits(
    info: PatchInspection, index: int, kind: str, *, seed: int = SEED
) -> dict[str, Any]:
    """Reproducible LFO truth; the measured target audio is never consulted."""
    rng = random.Random(seed + index)
    raw = info.raw_values
    edits = clear_routes(raw)
    truth: dict[str, Any] = {"kind": kind}
    if kind == "lfo":
        slot = rng.choice((1, 2))
        destination = DESTINATIONS[index % len(DESTINATIONS)]
        wave = WAVES[(index // len(DESTINATIONS)) % len(WAVES)]
        depth = round(rng.uniform(*DEPTHS[destination]), 6)
        amount = round(0.5 + rng.choice((-1, 1)) * depth, 6)
        prefix = f"LFO{slot}_"
        route = f"Mx_Dot_{(slot + 1) * 4 + DESTINATIONS.index(destination)}"
        rate = round(rng.uniform(*RATE_RANGE), 6)
        edits.update(
            {
                prefix + "SyncEn": 0.0,
                prefix + "Loop": 0.0,
                prefix + "Rate": rate,
                prefix + "Wave": WAVES.index(wave) / 8,
                route: amount,
            }
        )
        truth.update(
            slot=slot,
            destination=destination,
            wave=wave,
            rate=rate,
            route=route,
            amount=amount,
            depth=abs(amount - 0.5) * 2,
        )
    return {
        "truth": truth,
        "edits": {key: v for key, v in edits.items() if abs(raw[key] - v) > 0.0002},
    }


def select(root: Path, prior: Path) -> None:
    selection = root / "identity"
    total = sum(sum(c.values()) for c in COUNTS.values())
    select_paths([prior / name for name in PRIOR], selection, total=total)
    audit_cache(
        selection,
        Path("/Volumes/external/music/minifreak/stem-match-cache-20261123"),
        prior / "synth-tone/cached/verified-artifacts.json",
    )
    sources = json.loads((selection / "selection.json").read_text())["sources"]
    rng = random.Random(SEED)
    order = list(range(len(sources)))
    rng.shuffle(order)
    labels = [
        (split, kind)
        for split, counts in COUNTS.items()
        for kind, n in counts.items()
        for _ in range(n)
    ]
    assigned = dict(zip(order, labels, strict=True))
    dump(
        root / "split.json",
        {
            "selection_sha256": sha(selection / "selection.json"),
            "seed": SEED,
            "sources": [
                {
                    **source,
                    "id": f"{i:02}",
                    "split": assigned[i][0],
                    "group": assigned[i][1],
                }
                for i, source in enumerate(sources)
            ],
        },
    )


def build(root: Path, shard: int = 0, shards: int = 1, *, seed: int = SEED) -> None:
    selection = root / "identity"
    split = json.loads((root / "split.json").read_text())
    if split["selection_sha256"] != sha(selection / "selection.json"):
        raise ValueError("Selection changed")
    exclusion = json.loads((selection / "exclusion.json").read_text())
    states, hashes, _ = prior_states_and_hashes(selection, exclusion)
    midi = root / "performance.mid"
    if not midi.exists():
        performance(midi)
    config = RenderConfig(tail_seconds=TAIL_SECONDS)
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
        for item in split["sources"][shard::shards]:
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
                    plan = (
                        {"truth": {}, "edits": {}}
                        if kind == "factory"
                        else target_edits(
                            renderer.inspect(path),
                            int(item.get("recipe_index", item["id"])),
                            item["group"],
                            seed=seed,
                        )
                    )
                    if kind == "target" and item["group"] == "lfo" and not plan["edits"]:
                        raise ValueError("No effective requested edit")
                    rendered = renderer.render_candidate(path, edits=plan["edits"])
                    if float(np.max(np.abs(rendered.audio))) >= 1 - 1 / 32768:
                        raise ValueError("Render clips")
                    wav, preset = folder / f"{kind}.wav", folder / f"{kind}.vstpreset"
                    write_raw_wav(wav, rendered.audio, RATE)
                    with preset.open("xb") as handle:
                        handle.write(rendered.preset_state)
                    state = _state_hash(preset)
                    # An unmodulated target may legitimately equal its unrouted factory state.
                    if (
                        state in states
                        or sha(preset) in hashes
                        or (state in used and not (kind == "target" and not plan["edits"]))
                    ):
                        raise ValueError("Prior or cross-source parameter-state overlap")
                    used.add(state)
                    result["takes"][kind] = {
                        **plan,
                        "readback": rendered.raw_readback,
                        "state_sha256": state,
                        "wav_sha256": sha(wav),
                        "preset_sha256": sha(preset),
                    }
            except (OSError, RuntimeError, ValueError, IndexError) as exc:
                result["error"] = str(exc)
            dump(receipt, result)
            print(item["id"], item["split"], item["group"], result.get("error", "ok"), flush=True)


def audit(root: Path) -> None:
    """Check cross-shard state uniqueness; an unmodulated target may equal its own factory."""
    owners: dict[str, str] = {}
    failures = []
    for receipt in sorted((root / "renders").glob("*/item.json")):
        item = json.loads(receipt.read_text())
        if "error" in item:
            failures.append({"id": item["id"], "error": item["error"]})
            continue
        for kind, take in item["takes"].items():
            owner = owners.setdefault(take["state_sha256"], item["id"])
            if owner != item["id"]:
                raise ValueError(f"State overlap between {owner} and {item['id']} {kind}")
    dump(root / "render-audit.json", {"unique_states": len(owners), "failures": failures})
    print(len(owners), "unique states;", len(failures), "failed items", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--stage", choices=("select", "render", "audit"), required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "select":
        select(args.root, args.prior)
    elif args.stage == "render":
        build(args.root, args.shard, args.shards)
    else:
        audit(args.root)
