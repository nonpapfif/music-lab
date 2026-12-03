"""Build a source-hashed general-synth split from existing public data and new renders."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from scipy.signal import resample_poly

from research.score_loss_ground_truth import read_midi
from research.synth_pitch import (
    Record,
    digest,
    minifreak_items,
    probe_items,
    round3_items,
    verify_items,
)
from research.transcription_gt.prepare import SLAKH_BASE, download, slakh_track


def synth_bass(root: Path, output: Path) -> list[Record]:
    old = root / "transcription-gt/datasets/slakh"
    rows = []
    for path in sorted(old.glob("data/Slakh2100_redux/*/*/metadata.yaml")):
        metadata = yaml.safe_load(path.read_text())
        for stem, info in sorted(metadata["stems"].items()):
            if not (
                info["program_num"] in (38, 39) and info["midi_saved"] and info["audio_rendered"]
            ):
                continue
            rel = path.parent.relative_to(old)
            split = "tune" if path.parent.parent.name == "validation" else "test"
            ident = f"slakh-{path.parent.name}-{stem}"
            label_url = f"{SLAKH_BASE}/{rel}/MIDI/{stem}.mid"
            source_url = f"{SLAKH_BASE}/{rel}/stems/{stem}.flac"
            label = download(label_url, output / rel / "MIDI" / f"{stem}.mid")
            source = download(source_url, output / rel / "stems" / f"{stem}.flac")
            notes = read_midi(label)
            audio = sf.info(source)
            offset = round(max(0, min(n.start for n in notes) - 1) * audio.samplerate)
            with sf.SoundFile(source) as handle:
                handle.seek(offset)
                x = handle.read(30 * audio.samplerate, dtype="float32")
            start = offset / audio.samplerate
            duration = len(x) / audio.samplerate
            clip = output / f"{ident}.flac"
            sf.write(clip, x, audio.samplerate, subtype="PCM_16")
            reference = [
                {**asdict(n), "start": n.start - start, "end": min(n.end - start, duration)}
                for n in notes
                if start <= n.start < start + duration
            ]
            rows.append(
                {
                    "id": ident,
                    "group": path.parent.name,
                    "split": split,
                    "condition": "slakh-bass",
                    "family": "bass",
                    "source": str(clip),
                    "source_sha256": digest(clip),
                    "label": str(label),
                    "label_sha256": digest(label),
                    "reference": reference,
                    "source_url": source_url,
                    "label_url": label_url,
                    "metadata_sha256": digest(path),
                    "original_sha256": digest(source),
                    "program": info["program_num"],
                    "offset": start,
                    "duration": duration,
                    "patch": info["plugin_name"],
                }
            )
            print(ident, split, flush=True)
    return rows


def slakh(root: Path, bass: list[Record]) -> list[Record]:
    data = root / "transcription-gt"
    rows = {}
    for name in ("slakh-keys-manifest.json", "slakh-synth-manifest.json"):
        for item in json.loads((data / name).read_text()):
            program = item["program"]
            subtype = "lead" if 80 <= program <= 87 else "pad" if 88 <= program <= 95 else "keys"
            rows[item["id"]] = {**item, "condition": "slakh-" + subtype, "family": subtype}
    return list(rows.values()) + bass


def make_manifest(root: Path, directory: Path, split: str) -> list[Record]:
    bass = json.loads((directory / "bass.json").read_text())
    rows = [r for r in slakh(root, bass) if r["split"] == split]
    rows += minifreak_items(root, split) + probe_items(root, split)
    if split == "test":
        rows += [
            {**r, "id": "verified-" + r["id"], "group": "verified-" + r["group"]}
            for r in probe_items(root, split, verified=True)
        ] + round3_items(root)
    for engine in ("surge", "dexed"):
        manifest = directory / f"{engine}-{split}/manifest.json"
        patches = json.loads(manifest.read_text())
        if len(patches) != 18:
            raise ValueError(f"Incomplete render set: {manifest}")
        for row in patches:
            rows.append({**row, "reference": [asdict(n) for n in read_midi(Path(row["label"]))]})
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(str([r["id"] for r in rows if sum(v["id"] == r["id"] for v in rows) > 1]))
    verify_items(rows)
    return rows


def human_manifest(directory: Path) -> None:
    rows = []
    for engine in ("surge", "dexed"):
        patches = json.loads((directory / f"{engine}-human-test/manifest.json").read_text())
        if len(patches) != 8:
            raise ValueError("Incomplete human-MIDI render set")
        for row in patches:
            notes = read_midi(Path(row["label"]))
            supplied = row["human_performance"]
            if digest(Path(supplied["label"])) != supplied["label_sha256"]:
                raise ValueError("Original human performance MIDI identity mismatch")
            expected = sorted(
                (n["pitch"], round(n["start"], 3), round(n["end"], 3))
                for n in supplied["reference"]
            )
            actual = sorted((n.pitch, round(n.start, 3), round(n.end, 3)) for n in notes)
            if actual != expected:
                raise ValueError("Human MIDI event timing or pitch changed")
            rows.append({**row, "reference": [asdict(n) for n in notes]})
    verify_items(rows)
    with (directory / "human-test.json").open("x") as handle:
        json.dump(rows, handle, indent=2)
        handle.write("\n")


def prepare_mixture(root: Path, directory: Path) -> None:
    """Freeze one held-out patch per category and engine before inspecting scores."""
    rows = json.loads((directory / "test.json").read_text())
    selected = [
        r for r in rows if r.get("engine") in ("surge", "dexed") and int(r["id"].split("-")[-1]) < 7
    ]
    if len(selected) != 14:
        raise ValueError("Expected fourteen engine/category pairs")
    output = directory / "general-separation"
    output.mkdir(exist_ok=False)
    backing_paths = sorted((root / "synth-tone/round3/backing").glob("*.flac"))
    if len(backing_paths) != 4:
        raise ValueError("Missing prior backing stems")
    rate = 44100
    bed = None
    for path in backing_paths:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        divisor = gcd(sr, rate)
        x = resample_poly(x, rate // divisor, sr // divisor, axis=0)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        bed = x if bed is None else bed[: min(len(bed), len(x))] + x[: min(len(bed), len(x))]
    assert bed is not None
    segments = []
    offset = 0
    mix = output / "mix.wav"
    with sf.SoundFile(mix, "w", rate, 2, "PCM_24") as handle:
        for i, row in enumerate(selected):
            x, sr = sf.read(row["source"], dtype="float32", always_2d=True)
            if sr != rate:
                raise ValueError("Unexpected render rate")
            start = (i * 173123) % (len(bed) - len(x))
            backing = bed[start : start + len(x)]
            snr = (-6, 0, 6)[i % 3]
            gain = float(np.sqrt(np.mean(x * x)) / max(1e-8, np.sqrt(np.mean(backing * backing))))
            gain *= 10 ** (-snr / 20)
            y = x + gain * backing
            common = min(1.0, 0.95 / float(np.max(np.abs(y))))
            handle.write(y * common)
            handle.write(np.zeros((rate, 2), dtype=np.float32))
            segments.append(
                {
                    **row,
                    "offset": offset / rate,
                    "duration": len(x) / rate,
                    "backing_offset": start / rate,
                    "backing_gain": gain,
                    "common_gain": common,
                    "snr_db": snr,
                }
            )
            offset += len(x) + rate
    mix_sha = digest(mix)
    (output / "segments.json").write_text(
        json.dumps(
            {
                "segments": segments,
                "mix_sha256": mix_sha,
                "backing": {str(p): digest(p) for p in backing_paths},
            },
            indent=2,
        )
        + "\n"
    )
    template = json.loads((root / "synth-tone/fresh-test-mixture/job.json").read_text())
    template.update(input=str(mix), output=str(output / "separated"), input_sha256=mix_sha)
    (output / "job.json").write_text(json.dumps(template, indent=2) + "\n")


def separated_manifest(directory: Path) -> None:
    output = directory / "general-separation"
    receipt = json.loads((output / "segments.json").read_text())
    paths = {"mixture": output / "mix.wav", "separated": output / "separated/synth.wav"}
    rows = []
    for kind, path in paths.items():
        sha = digest(path)
        if kind == "mixture" and sha != receipt["mix_sha256"]:
            raise ValueError("Frozen mix identity mismatch")
        for r in receipt["segments"]:
            rows.append(
                {
                    **r,
                    "id": r["id"] + "-" + kind,
                    "condition": r["engine"] + "-" + kind,
                    "source": str(path),
                    "source_sha256": sha,
                }
            )
    verify_items(rows)
    with (output / "manifest.json").open("x") as handle:
        json.dump(rows, handle, indent=2)
        handle.write("\n")


def fresh_slakh(directory: Path) -> None:
    names = json.loads((directory / "fresh-slakh-tracks.json").read_text())
    out = directory / "fresh-slakh"

    def one(name: str) -> list[Record]:
        rows: list[Record] = []
        for k, label in ((0, "lead"), (1, "pad"), (2, "keys"), (3, "keys")):
            if k >= 2 and any(r["condition"] == "slakh-keys" for r in rows):
                continue
            rows.extend(
                {**r, "condition": "slakh-" + label, "family": label}
                for r in slakh_track(out, name, True, k, True)
            )
        print(name, len(rows), flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [r for batch in pool.map(one, names) for r in batch]
    (directory / "fresh-slakh.json").write_text(json.dumps(rows, indent=2) + "\n")


def fresh_minifreak(root: Path) -> list[Record]:
    data = root / "synth-tone/data-5.1.2"
    midi = data / "performance.mid"
    reference = [asdict(n) for n in read_midi(midi)]
    previous = {"lead", "pad", "strings", "pluck", "brass"}
    rows: list[Record] = []
    for path in sorted(data.glob("*/item.json")):
        item = json.loads(path.read_text())
        if item["split"] != "test" or item["label"] in previous or "error" in item:
            continue
        for take in ("repeat", "complex"):
            record = item["takes"][take]
            if "error" in record:
                continue
            source = path.parent / f"{take}.wav"
            rows.append(
                {
                    "id": f"fresh-mf-{path.parent.name}-{take}",
                    "group": f"mf-{path.parent.name}",
                    "split": "test",
                    "condition": "mf-clean",
                    "family": item["label"],
                    "source": str(source),
                    "source_sha256": record["wav_sha256"],
                    "label": str(midi),
                    "label_sha256": digest(midi),
                    "reference": reference,
                }
            )
    mix = root / "synth-tone/fresh-test-mixture"
    receipt = json.loads((mix / "mix.json").read_text())
    for row in receipt["segments"]:
        if row["label"] in previous:
            continue
        for condition, name in (("mf-mixture", "mix.wav"), ("mf-separated", "separated/synth.wav")):
            source = mix / name
            rows.append(
                {
                    "id": f"fresh-{condition}-{row['id']}-{row['kind']}",
                    "group": f"mf-{row['id']}",
                    "condition": condition,
                    "split": "test",
                    "family": row["label"],
                    "source": str(source),
                    "source_sha256": digest(source),
                    "label": str(midi),
                    "label_sha256": digest(midi),
                    "reference": reference,
                    "offset": row["offset"] / 48000,
                    "duration": row["count"] / 48000,
                }
            )
    return rows


def fresh_manifest(root: Path, directory: Path) -> None:
    rows = json.loads((directory / "fresh-slakh.json").read_text()) + fresh_minifreak(root)
    for engine in ("surge", "dexed"):
        patches = json.loads((directory / f"{engine}-fresh-test/manifest.json").read_text())
        if len(patches) != 18:
            raise ValueError("Incomplete fresh engine renders")
        rows.extend(
            {**r, "reference": [asdict(n) for n in read_midi(Path(r["label"]))]} for r in patches
        )
    previous = json.loads((directory / "tune.json").read_text()) + json.loads(
        (directory / "test.json").read_text()
    )
    if {r["group"] for r in rows} & {r["group"] for r in previous}:
        raise ValueError("Fresh confirmation group overlaps prior selection")
    verify_items(rows)
    with (directory / "fresh-test.json").open("x") as handle:
        json.dump(rows, handle, indent=2)
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "command",
        choices=(
            "bass",
            "manifest",
            "mixture",
            "separated",
            "human",
            "fresh-slakh",
            "fresh-manifest",
        ),
    )
    args = parser.parse_args()
    if args.command == "bass":
        rows = synth_bass(args.root, args.output / "slakh-bass")
        (args.output / "bass.json").write_text(json.dumps(rows, indent=2) + "\n")
        return
    if args.command == "fresh-slakh":
        fresh_slakh(args.output)
        return
    if args.command == "fresh-manifest":
        fresh_manifest(args.root, args.output)
        return
    if args.command == "human":
        human_manifest(args.output)
        return
    if args.command == "mixture":
        prepare_mixture(args.root, args.output)
        return
    if args.command == "separated":
        separated_manifest(args.output)
        return
    manifests = {split: make_manifest(args.root, args.output, split) for split in ("tune", "test")}
    if {r["group"] for r in manifests["tune"]} & {r["group"] for r in manifests["test"]}:
        raise ValueError("Group leakage")
    for split, rows in manifests.items():
        with (args.output / f"{split}.json").open("x") as handle:
            json.dump(rows, handle, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    main()
