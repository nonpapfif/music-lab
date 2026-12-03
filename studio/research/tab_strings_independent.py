"""Independent electric-guitar TAB evaluation using original or mirrored annotations."""

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import mido
import numpy as np

from acoustic.analyzer import AudioAnalyzer
from arrangement.domain import Record
from research.tab_strings import (
    ROOT,
    TUNING,
    Weights,
    assert_physical_nonregression,
    digest,
    strip_positions,
    studio_result,
)


def jams_notes(path: Path) -> list[Record]:
    notes = []
    for annotation in json.loads(path.read_text())["annotations"]:
        if annotation["namespace"] != "note_midi":
            continue
        axis = int(annotation["annotation_metadata"]["data_source"])
        if not 0 <= axis < 6:
            raise ValueError(f"Unexpected JAMS string id: {axis}")
        for note in annotation["data"]:
            pitch = int(note["value"])
            if pitch != note["value"]:
                raise ValueError("Expected integral note_midi")
            notes.append(
                {
                    "pitch": pitch,
                    "string": 6 - axis,
                    "fret": pitch - TUNING[axis],
                    "start": note["time"],
                    "end": note["time"] + note["duration"],
                }
            )
    return notes


def midi_string_notes(path: Path) -> list[Record]:
    """Guitar-TECHS named tracks use channels 0–5, high E through low E."""
    midi = mido.MidiFile(path)
    for track in midi.tracks:
        for msg in track:
            if msg.type in ("note_on", "note_off") and (
                msg.channel >= 6 or track.name != "eBGDAE"[msg.channel]
            ):
                # Upper and lower E have deliberately distinct case in the original files.
                raise ValueError(f"String/track channel mismatch in {path}: {track.name}")
    clock = 0.0
    active: dict[tuple[int, int], list[float]] = defaultdict(list)
    notes = []
    for msg in midi:
        clock += msg.time
        if msg.type not in ("note_on", "note_off"):
            continue
        if not 0 <= msg.channel < 6:
            raise ValueError(f"Unexpected string channel {msg.channel}")
        key = msg.channel, msg.note
        if msg.type == "note_on" and msg.velocity:
            active[key].append(clock)
        elif active[key]:
            start = active[key].pop(0)
            if clock > start:
                notes.append(
                    {
                        "pitch": msg.note,
                        "string": msg.channel + 1,
                        "fret": msg.note - TUNING[5 - msg.channel],
                        "start": start,
                        "end": clock,
                    }
                )
        else:
            raise ValueError(f"Unmatched MIDI note-off: {path} {key}")
    if any(active.values()):
        raise ValueError(f"Unterminated MIDI notes: {path}")
    return notes


def prepare_item(
    name: str, cohort: str, player: str, piece: str, audio: Path, labels: Path, url: str
) -> Record:
    raw = midi_string_notes(labels) if labels.suffix == ".mid" else jams_notes(labels)
    notes = [n for n in raw if 0 <= n["fret"] <= 24 and n["end"] > n["start"]]
    return {
        "id": name,
        "cohort": cohort,
        "player": player,
        "piece": piece,
        "source": str(audio.resolve()),
        "label": str(labels.resolve()),
        "source_sha256": digest(audio),
        "label_sha256": digest(labels),
        "source_url": url,
        "license": "CC BY 4.0",
        "reference": notes,
        "excluded_nonstandard_or_empty": len(raw) - len(notes),
    }


def prepare(root: Path, review: Path, out: Path) -> None:
    items = []
    checks = json.loads((ROOT / "checks/egset12_checksums.json").read_text())
    for name, checksum in checks.items():
        if "md5:" + hashlib.md5((review / "eg-inputs" / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"EGSet12 checksum mismatch: {name}")
    for i in range(1, 13):
        k = f"{i:02d}"
        items.append(
            prepare_item(
                f"egset12-{k}",
                "egset12",
                "EGSet12",
                k,
                review / "eg-inputs" / (k + ".wav"),
                review / "eg-inputs" / (k + ".jams"),
                "https://zenodo.org/records/11406378",
            )
        )
    official = root / "data/guitar-techs/official/P3_music"
    for i in range(1, 13):
        k = f"{i:02d}"
        items.append(
            prepare_item(
                f"techs-P3-{k}",
                "techs-music",
                "P3",
                k,
                official / "audio/directinput" / f"directinput_{k}.wav",
                official / "midi" / f"midi_{k}.mid",
                "https://zenodo.org/records/14963133/files/P3_music.zip",
            )
        )
    mirror = root / "data/guitar-techs/mirror"
    chosen = json.loads((root / "data/mirror-selection.json").read_text())
    url = "https://huggingface.co/datasets/ryangowe/guitar-chord-mix/resolve/4448053ced18e67a9f66bfab47ac2de3cc0b4521/"
    for row in chosen:
        path = mirror / Path(row["path"]).name
        data = path.read_bytes()
        if len(data) != row["size"]:
            raise ValueError(f"Size mismatch: {path}")
        if "lfs" in row:
            if hashlib.sha256(data).hexdigest() != row["lfs"]["oid"]:
                raise ValueError(f"SHA256 mismatch: {path}")
        elif (
            hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
            != row["oid"]
        ):
            raise ValueError(f"Git blob mismatch: {path}")
        if path.suffix == ".wav":
            player, piece = path.stem.split("_", 1)
            items.append(
                prepare_item(
                    f"techs-{path.stem}",
                    "techs-mirror",
                    player,
                    piece,
                    path,
                    path.with_suffix(".jams"),
                    url + row["path"],
                )
            )
    if len(items) != 52:
        raise ValueError(f"Expected 52 frozen recordings, found {len(items)}")
    out.write_text(json.dumps(items, indent=2) + "\n")


def evaluate(item: Record, work: Path, review: Path, steps: int) -> Record:
    source_path = Path(item["source"])
    if (
        digest(source_path) != item["source_sha256"]
        or digest(Path(item["label"])) != item["label_sha256"]
    ):
        raise ValueError(f"Input identity changed: {item['id']}")
    if item["cohort"] == "egset12":
        source = json.loads(
            (review / "eg-run" / f"grid{steps}" / item["piece"] / "source.json").read_text()
        )
    else:
        dest = work / "sources" / item["id"]
        source = AudioAnalyzer().analyze(
            source_path, dest, steps_per_beat=steps, stems={"guitar": source_path}
        )
    if source["mix_sha256"] != item["source_sha256"] or not any(
        "guitar_string_evidence" in p for p in source["phrases"]
    ):
        raise ValueError(f"Wrong or unavailable model evidence: {item['id']}")
    legacy = deepcopy(source)
    for phrase in legacy["phrases"]:
        phrase.pop("guitar_string_evidence", None)
    record = {
        k: item[k]
        for k in (
            "id",
            "cohort",
            "player",
            "piece",
            "source_sha256",
            "label_sha256",
            "excluded_nonstandard_or_empty",
        )
    }
    for name in ("band-live", "six-piece"):
        profile = json.loads((ROOT / "profiles" / f"{name}.json").read_text())
        base, rows = studio_result(source, item["reference"], profile, None)
        final, final_rows = studio_result(source, item["reference"], profile, Weights())
        legacy_score, legacy_rows = studio_result(legacy, item["reference"], profile, Weights())
        assert strip_positions(rows) == strip_positions(final_rows)
        assert_physical_nonregression(base["physical"], final["physical"])
        assert rows == legacy_rows and base == legacy_score
        if item["id"] == "egset12-10":
            assert base["exact"] == final["exact"] == base["pitch_matches"]
            if steps == 4:
                assert base["exact"] == 60
        record[name] = {"master": base, "final": final, "legacy": legacy_score}
    (work / f"{item['id']}.json").write_text(json.dumps(record, indent=2))
    print(
        item["id"],
        record["band-live"]["master"]["conditional_exact"],
        record["band-live"]["final"]["conditional_exact"],
        flush=True,
    )
    return record


def paired(rows: list[Record], profile: str, field: str) -> Record:
    good = [
        r
        for r in rows
        if r[profile]["master"][field] is not None and r[profile]["final"][field] is not None
    ]
    base = np.array([r[profile]["master"][field] for r in good])
    result = np.array([r[profile]["final"][field] for r in good])
    delta = result - base
    rng = np.random.default_rng(20261203)
    groups = defaultdict(list)
    for i, r in enumerate(good):
        groups[(r["cohort"], r["piece"])].append(i)
    clusters = list(groups.values())
    sample = rng.choice(delta, (4000, len(delta))).mean(axis=1)
    grouped = [
        delta[
            np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])
        ].mean()
        for _ in range(4000)
    ]
    return {
        "n": len(good),
        "clusters": len(clusters),
        "base_mean": float(base.mean()),
        "base_sd": float(base.std()),
        "final_mean": float(result.mean()),
        "final_sd": float(result.std()),
        "delta": float(delta.mean()),
        "recording_ci95": np.percentile(sample, [2.5, 97.5]).tolist(),
        "composition_ci95": np.percentile(grouped, [2.5, 97.5]).tolist(),
        "better_equal_worse": [
            int((delta > 0).sum()),
            int((delta == 0).sum()),
            int((delta < 0).sum()),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, choices=(2, 4), default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--cohort", choices=("egset12", "techs-music", "techs-mirror", "all"), default="all"
    )
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root, args.review, args.manifest)
        return
    if not args.output:
        parser.error("--output required for scoring")
    args.output.mkdir(parents=True)
    items = [
        i
        for i in json.loads(args.manifest.read_text())
        if args.cohort == "all" or i["cohort"] == args.cohort
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(evaluate, i, args.output, args.review, args.steps) for i in items]
        rows = [j.result() for j in jobs]
    summary = {}
    for cohort in sorted({r["cohort"] for r in rows} | {"techs-all"}):
        group = [
            r
            for r in rows
            if r["cohort"] == cohort or (cohort == "techs-all" and r["cohort"].startswith("techs-"))
        ]
        if group:
            summary[cohort] = {
                p: {
                    f: paired(group, p, f)
                    for f in ("conditional_exact", "tab_f1", "fret_mae", "span_mae", "position_mae")
                }
                for p in ("band-live", "six-piece")
            }
    (args.output / "per-item.json").write_text(json.dumps(rows, indent=2))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
