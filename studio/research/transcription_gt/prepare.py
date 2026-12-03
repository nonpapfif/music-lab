"""Download deterministic public dataset subsets and write the benchmark manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pretty_midi
import requests
import soundfile as sf
import yaml

GUITARSET = "https://zenodo.org/records/3371780"
GUITAR_MIRROR = (
    "https://huggingface.co/datasets/EZMONYI/music-ai-human-test-audio/resolve/"
    "4b649de5ebc78328b3b1e1df5ea1196c2646e143/external_controls/guitarset_source_v1"
)
SLAKH_REPO = "J1mmymm/MIMuT_Data_v2"
SLAKH_REV = "3a62b3a1c8bb263a6a6ac37559070339ddb81080"
SLAKH_BASE = f"https://huggingface.co/datasets/{SLAKH_REPO}/resolve/{SLAKH_REV}"
SEED = 20261203
TUNING = (40, 45, 50, 55, 59, 64)


def digest(path: Path, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, target: Path) -> Path:
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        with requests.get(url, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            with tmp.open("wb") as stream:
                for block in response.iter_content(chunk_size=1024 * 1024):
                    stream.write(block)
        tmp.replace(target)
    return target


def guitar_items(root: Path) -> list[dict[str, Any]]:
    base = root / "datasets/guitarset"
    archives = {}
    for filename, local, checksum in (
        ("annotation.zip", "annotation-mirror.zip", "b39b78e63d3446f2e54ddb7a54df9b10"),
        ("audio_mono-mic.zip", "audio-mirror.zip", "275966d6610ac34999b58426beb119c3"),
    ):
        path = download(f"{GUITAR_MIRROR}/{filename}", base / local)
        if digest(path, "md5") != checksum:
            raise ValueError(f"GuitarSet archive checksum mismatch: {path}")
        archives[filename] = path
    result = []
    with (
        zipfile.ZipFile(archives["annotation.zip"]) as annotations,
        zipfile.ZipFile(archives["audio_mono-mic.zip"]) as audio,
    ):
        # Five styles, three pieces, two tempo variants, and two play modes.
        # Pick 10 comp/solo pairs per performer deterministically.
        names = sorted(n for n in annotations.namelist() if n.endswith(".jams"))
        rng = random.Random(SEED)
        for player in ("00", "01", "02", "03", "04", "05"):
            pairs = sorted({n.rsplit("_", 1)[0] for n in names if n.startswith(player + "_")})
            for pair in rng.sample(pairs, 10):
                for mode in ("comp", "solo"):
                    item = f"{pair}_{mode}"
                    label = Path(annotations.extract(item + ".jams", base / "annotation"))
                    source = Path(audio.extract(item + "_mic.wav", base / "audio"))
                    ref = []
                    duration = sf.info(source).duration
                    for annotation in json.loads(label.read_text())["annotations"]:
                        if annotation["namespace"] != "note_midi":
                            continue
                        axis = int(annotation["annotation_metadata"]["data_source"])
                        for note in annotation["data"]:
                            start = max(0.0, note["time"])
                            end = min(duration, note["time"] + note["duration"])
                            if end <= start:
                                continue
                            pitch = round(note["value"])
                            ref.append(
                                {
                                    "start": start,
                                    "end": end,
                                    "pitch": pitch,
                                    "string": 6 - axis,
                                    "fret": pitch - TUNING[axis],
                                }
                            )
                    result.append(
                        {
                            "id": f"guitarset-{item}",
                            "dataset": "guitarset",
                            "part": "guitar",
                            "split": "tune" if player in ("00", "01") else "test",
                            "source": str(source),
                            "label": str(label),
                            "source_sha256": digest(source),
                            "label_sha256": digest(label),
                            "reference": ref,
                            "duration": duration,
                            "group": player,
                        }
                    )
    return result


def slakh_track(
    root: Path,
    meta_name: str,
    keys: bool = False,
    key_preference: int = 0,
    synth_only: bool = False,
) -> list[dict[str, Any]]:
    base = root / "datasets/slakh"
    meta_path = download(f"{SLAKH_BASE}/{meta_name}", base / meta_name)
    metadata = yaml.safe_load(meta_path.read_text())
    track_path = str(Path(meta_name).parent)
    split = "tune" if "/validation/" in meta_name else "test"
    result = []
    for part in ("keyboard",) if keys else ("bass", "guitar"):
        # One rendered, labeled stem per instrument per song; lowest stable stem ID.
        available = {
            key: s
            for key, s in metadata["stems"].items()
            if s["audio_rendered"] and s["midi_saved"]
        }
        if keys:
            ranges = ((80, 88), (88, 96), (16, 24), (0, 8))
            order = (
                (ranges[key_preference],)
                if synth_only
                else (ranges[key_preference:] + ranges[:key_preference])
            )
            candidates = []
            for low, high in order:
                candidates = sorted(
                    key for key, s in available.items() if low <= s["program_num"] < high
                )
                if candidates:
                    break
        else:
            candidates = sorted(
                key for key, s in available.items() if s["inst_class"].lower() == part
            )
        if not candidates:
            continue
        key = candidates[0]
        label_name = f"{track_path}/MIDI/{key}.mid"
        audio_name = f"{track_path}/stems/{key}.flac"
        label = download(f"{SLAKH_BASE}/{label_name}", base / label_name)
        source = download(f"{SLAKH_BASE}/{audio_name}", base / audio_name)
        notes = [
            n
            for instrument in pretty_midi.PrettyMIDI(str(label)).instruments
            for n in instrument.notes
        ]
        if not notes:
            raise ValueError(f"No labeled notes in {label}")
        # Use a 30-second clip beginning one second before the first note.
        # Include whole onset-bearing notes within the clip; clip offsets at the boundary.
        start = max(0.0, min(n.start for n in notes) - 1.0)
        info = sf.info(source)
        frame = round(start * info.samplerate)
        start = frame / info.samplerate
        clip = base / "clips" / f"{Path(track_path).name}-{key}.flac"
        clip.parent.mkdir(parents=True, exist_ok=True)
        with sf.SoundFile(source) as audio:
            audio.seek(frame)
            waveform = audio.read(round(30 * info.samplerate), dtype="float32")
        duration = len(waveform) / info.samplerate
        if not clip.exists():
            sf.write(clip, waveform, info.samplerate, subtype="PCM_16")
        ref = [
            {"start": n.start - start, "end": min(n.end - start, duration), "pitch": n.pitch}
            for n in notes
            if start <= n.start < start + duration and n.end > n.start
        ]
        result.append(
            {
                "id": f"slakh-{Path(track_path).name}-{key}",
                "dataset": "slakh-synth" if synth_only else ("slakh-keys" if keys else "slakh"),
                "part": part,
                "split": split,
                "source": str(clip),
                "label": str(label),
                "source_sha256": digest(clip),
                "label_sha256": digest(label),
                "original_source": str(source),
                "original_sha256": digest(source),
                "metadata_sha256": digest(meta_path),
                "metadata_url": f"{SLAKH_BASE}/{meta_name}",
                "audio_url": f"{SLAKH_BASE}/{audio_name}",
                "label_url": f"{SLAKH_BASE}/{label_name}",
                "reference": ref,
                "duration": duration,
                "offset": start,
                "group": Path(track_path).name,
                "program": metadata["stems"][key]["program_num"],
            }
        )
    return result


def slakh_items(root: Path, keys: bool = False) -> list[dict[str, Any]]:
    repo = download(
        f"https://huggingface.co/api/datasets/{SLAKH_REPO}/revision/{SLAKH_REV}",
        root / "datasets/slakh/repo-pinned.json",
    )
    data = json.loads(repo.read_text())
    if data["sha"] != SLAKH_REV:
        raise ValueError("Slakh mirror revision mismatch")
    rng = random.Random(SEED)
    selected = []
    for split, count in (("validation", 20), ("test", 50)):
        names = sorted(
            s["rfilename"]
            for s in data["siblings"]
            if f"/Slakh2100_redux/{split}/" in s["rfilename"]
            and s["rfilename"].endswith("/metadata.yaml")
        )
        selected.extend(rng.sample(names, count))
    result = []
    failures = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(slakh_track, root, name, keys, idx % 4) for idx, name in enumerate(selected)
        ]
        for name, future in zip(selected, futures, strict=True):
            try:
                result.extend(future.result())
            except (OSError, ValueError, requests.RequestException) as exc:
                failures.append({"track": name, "error": str(exc)})
            print(f"Slakh {name}: {len(result)} items, {len(failures)} failures", flush=True)
    (
        root / ("slakh-keys-download-errors.json" if keys else "slakh-download-errors.json")
    ).write_text(json.dumps(failures, indent=2))
    return result


def extra_synth_items(root: Path) -> list[dict[str, Any]]:
    # Add the missing lead/pad families from the same official-split songs,
    # without duplicating the existing keyboard cohort's stems or using scores.
    manifest = json.loads((root / "slakh-keys-manifest.json").read_text())
    existing = {i["id"] for i in manifest}
    names = sorted({i["metadata_url"].removeprefix(SLAKH_BASE + "/") for i in manifest})
    result: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(slakh_track, root, name, True, preference, True)
            for name in names
            for preference in (0, 1)
        ]
        for future in futures:
            result.extend(i for i in future.result() if i["id"] not in existing)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("dataset", choices=["guitarset", "slakh", "slakh-keys", "slakh-synth"])
    args = parser.parse_args()
    if args.dataset == "guitarset":
        items = guitar_items(args.root)
    elif args.dataset == "slakh-synth":
        items = extra_synth_items(args.root)
    else:
        items = slakh_items(args.root, args.dataset == "slakh-keys")
    path = args.root / f"{args.dataset}-manifest.json"
    path.write_text(json.dumps(items, indent=2) + "\n")
    print(f"{len(items)} items written to {path}")


if __name__ == "__main__":
    main()
