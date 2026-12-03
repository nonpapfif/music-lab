"""Prepare symbolic Slakh chord references on verified excerpt clocks."""

import argparse
import itertools
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pretty_midi
import soundfile as sf
import yaml
from scipy import signal

from acoustic.chord_estimation import QUALITIES
from acoustic.features import RATE, Audio
from acoustic.media import decode
from research.chord_accuracy import LABELS, Record, digest, write

SLAKH_MIRROR = (
    "https://huggingface.co/datasets/J1mmymm/MIMuT_Data_v2/resolve/"
    "3a62b3a1c8bb263a6a6ac37559070339ddb81080/data/Slakh2100_redux/test/"
)


def align_excerpt(full: Audio, clip: Audio) -> tuple[float, float]:
    """Verify the source offset through waveform correlation, independent of chord labels."""
    # Downsample both signals evenly before a length-normalized sliding correlation.
    full = signal.resample_poly(full, 1, 5)
    clip = signal.resample_poly(clip, 1, 5)
    if len(full) < len(clip) or not np.any(clip):
        raise ValueError("Excerpt has no usable source alignment evidence")
    cross = signal.correlate(full, clip, mode="valid", method="fft")
    energy = np.r_[0.0, np.cumsum(full**2)]
    norms = np.sqrt(np.maximum(0, energy[len(clip) :] - energy[: -len(clip)]) * float(clip @ clip))
    similarity = cross / np.maximum(1e-12, norms)
    index = int(np.argmax(similarity))
    return index * 5 / RATE, float(similarity[index])


def midi_chords(
    path: Path, start: float, duration: float, *, instrument_indices: set[int] | None = None
) -> list[list[Any]]:
    """Label exact simultaneous pitch-class sets; ambiguous sets remain X."""
    midi = pretty_midi.PrettyMIDI(str(path))
    end = start + duration
    notes = [
        note
        for index, instrument in enumerate(midi.instruments)
        if not instrument.is_drum and (instrument_indices is None or index in instrument_indices)
        for note in instrument.notes
        if note.start < end and note.end > start
    ]
    return exact_pitch_set_chords(notes, start, duration)


def exact_pitch_set_chords(notes: list[Any], start: float, duration: float) -> list[list[Any]]:
    """Use the exact-set chord labeler on notes already placed on an excerpt clock."""
    end = start + duration
    times = sorted(
        {
            start,
            end,
            *(max(start, note.start) for note in notes),
            *(min(end, note.end) for note in notes),
        }
    )
    lookup: dict[frozenset[int], list[int]] = {}
    for q, (_, intervals) in enumerate(QUALITIES):
        for root in range(12):
            pcs = frozenset((root + pc) % 12 for pc in intervals)
            lookup.setdefault(pcs, []).append(q * 12 + root)
    rows: list[list[Any]] = []
    for a, b in itertools.pairwise(times):
        mid = (a + b) / 2
        pitches = [note.pitch for note in notes if note.start <= mid < note.end]
        states = lookup.get(frozenset(p % 12 for p in pitches), [])
        if len(states) > 1:
            states = [s for s in states if s % 12 == min(pitches) % 12]
        label = LABELS[states[0]] if len(states) == 1 else "N" if not pitches else "X"
        if rows and rows[-1][2] == label:
            rows[-1][1] = b - start
        else:
            rows.append([a - start, b - start, label])
    return rows


def fetch_bass(source: Path, originals: Path, storage: Path) -> tuple[Audio, list[Record]]:
    track = source.name
    manifest = json.loads((source / "download.json").read_text())
    paths = []
    audio: list[Audio] = []
    for stem in manifest["stems"]:
        if stem["class"] != "Bass":
            continue
        filename = stem["name"] + ".flac"
        local = originals / track / "stems" / filename
        url = SLAKH_MIRROR + track + "/stems/" + filename
        if not local.is_file():
            local = storage / track / filename
            if not local.is_file():
                local.parent.mkdir(parents=True, exist_ok=True)
                with urllib.request.urlopen(url, timeout=120) as response:
                    local.write_bytes(response.read())
        paths.append({"path": str(local), "url": url, "sha256": digest(local)})
        audio.append(decode(local))
    if not audio:
        raise ValueError(f"No isolated bass source for {track}")
    padded = np.zeros(max(map(len, audio)))
    for x in audio:
        padded[: len(x)] += x
    return padded, paths


def slakh_manifest(base: Path, storage: Path) -> tuple[list[Record], list[Record]]:
    midi_root = base / "arrangement-cover/Slakh2100_MIDIs/slakh2100_flac_redux/test"
    originals = base / "transcription-gt/datasets/slakh/data/Slakh2100_redux/test"
    separation = base / "separation-sdr"
    records, alignment = [], []
    for cohort, run_dir in (("live-slakh", "slakh-live"), ("live-slakh-active", "slakh-active")):
        for clean in sorted((separation / "datasets" / cohort / "clean").glob("Track*")):
            track = clean.name
            conditions = json.loads((clean / "conditions.json").read_text())
            source = Path(conditions["source"])
            raw_bass = decode(source / "bass.wav")
            full, paths = fetch_bass(source, originals, storage)
            offset, corr = align_excerpt(full, raw_bass)
            start = offset + conditions["start_frame"] / conditions["sample_rate"]
            duration = conditions["frames"] / conditions["sample_rate"]
            midi = midi_root / track / "all_src.mid"
            alignment.append(
                {
                    "cohort": cohort,
                    "track": track,
                    "source": str(source),
                    "offset": offset,
                    "correlation": corr,
                    "originals": paths,
                }
            )
            if corr < 0.90:
                # Do not score an excerpt whose source clock could not be established.
                continue
            reference = midi_chords(midi, start, duration)
            for kind in ("clean", "live"):
                folder = separation / "datasets" / cohort / kind / track
                mix = folder / "mixture.wav"
                if not mix.is_file():
                    continue
                # "other" contains synth/organ; avoid double-counting diagnostic
                # keys and synth sums in the oracle stems.
                oracle = {
                    name: folder / f"{name}.wav"
                    for name in ("bass", "piano", "guitar", "other", "drums")
                }
                variants: list[tuple[str, dict[str, Path]]] = [
                    ("mix", {}),
                    ("oracle", oracle),
                ]
                manifest_path = (
                    separation / "runs" / run_dir / kind / track / "guitar-bsroformer/manifest.json"
                )
                if manifest_path.is_file():
                    model = json.loads(manifest_path.read_text())
                    if model["input_sha256"] == digest(mix) and model["status"] == "completed":
                        paths_by_name = {s["name"]: Path(s["flac"]) for s in model["stems"]}
                        variants.append(("separated", paths_by_name))
                for variant, stems in variants:
                    records.append(
                        {
                            "id": f"{cohort}-{track}-{kind}-{variant}",
                            "group": track,
                            "role": f"{cohort}-{kind}-{variant}",
                            "split": "test",
                            "audio": str(mix),
                            "audio_sha256": digest(mix),
                            "stems": {k: str(p) for k, p in stems.items()},
                            "stem_sha256": {k: digest(p) for k, p in stems.items()},
                            "annotation": str(midi),
                            "annotation_sha256": digest(midi),
                            "source_offset": start,
                            "reference": reference,
                        }
                    )
    return records, alignment


def full_cohort_item(args: tuple[Path, Path, str, Path]) -> Record:
    """Reuse the arrangement benchmark's frozen first-12-bar track split."""
    base, output, partition, receipt = args
    track = receipt.stem
    parent = output / "full-slakh" / partition / track
    parent.mkdir(parents=True, exist_ok=True)
    originals = base / "transcription-gt/datasets/slakh/data/Slakh2100_redux" / partition / track
    midi = (
        base
        / "arrangement-cover/Slakh2100_MIDIs/slakh2100_flac_redux"
        / partition
        / track
        / "all_src.mid"
    )
    url = SLAKH_MIRROR.removesuffix("test/") + partition + "/" + track + "/"
    hashes = []

    def get_file(relative: str) -> Path:
        path = originals / relative
        reusable_mix = base / "arrangement-cover/audio" / f"{track}-full.flac"
        if relative == "mix.flac" and reusable_mix.is_file():
            path = reusable_mix
        if not path.is_file():
            path = parent / relative
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                with urllib.request.urlopen(url + relative, timeout=120) as response:
                    path.write_bytes(response.read())
        hashes.append({"path": str(path), "url": url + relative, "sha256": digest(path)})
        return path

    metadata = yaml.safe_load(get_file("metadata.yaml").read_text())
    duration = json.loads(receipt.read_text())["source"]["timeline"][-1]["end"]
    mix = decode(get_file("mix.flac"))[: round(duration * RATE)]
    bass = np.zeros_like(mix)
    drums = np.zeros_like(mix)
    for name, stem in metadata["stems"].items():
        if not stem["audio_rendered"]:
            continue
        if stem["inst_class"] == "Bass" or stem["is_drum"]:
            x = decode(get_file("stems/" + name + ".flac"))
            dest = drums if stem["is_drum"] else bass
            n = min(len(x), len(dest))
            dest[:n] += x[:n]
    # The residual includes all remaining pitched sources without adding the
    # bass/drums twice. It is not an estimated separation.
    stems = {"bass": bass, "other": mix - bass - drums, "drums": drums}
    files = {}
    for name, x in {"mix": mix, **stems}.items():
        path = parent / f"{name}-excerpt.wav"
        sf.write(path, x, RATE, subtype="FLOAT")
        files[name] = str(path)
    mix_path = files.pop("mix")
    return {
        "id": track + "-full-stems",
        "group": track,
        "role": "full-stems",
        "split": "tune" if partition == "validation" else "test",
        "audio": mix_path,
        "audio_sha256": digest(Path(mix_path)),
        "stems": files,
        "stem_sha256": {k: digest(Path(p)) for k, p in files.items()},
        "reference": midi_chords(midi, 0.0, len(mix) / RATE),
        "annotation": str(midi),
        "annotation_sha256": digest(midi),
        "source_files": hashes,
        "source_offset": 0.0,
    }


def full_cohort(base: Path, output: Path, partition: str) -> list[Record]:
    entries = sorted((base / "arrangement-cover" / f"before-{partition}").glob("Track*.json"))
    with ThreadPoolExecutor(max_workers=3) as executor:
        return list(
            executor.map(full_cohort_item, [(base, output, partition, path) for path in entries])
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--full", choices=("validation", "test"))
    args = parser.parse_args()
    if args.full:
        write(
            args.output / f"slakh-full-{args.full}-manifest.json",
            full_cohort(args.round, args.output, args.full),
        )
        return
    records, alignment = slakh_manifest(args.round, args.output / "slakh-alignment-audio")
    write(args.output / "slakh-manifest.json", records)
    write(args.output / "slakh-alignment.json", alignment)


if __name__ == "__main__":
    main()
