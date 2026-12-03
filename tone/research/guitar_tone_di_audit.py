"""Audit completed tone evaluations against their original and actual rendered DI pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from pedalboard.io import AudioFile

from guitar_fx import Audio
from guitar_tone_features import RATE
from guitar_tone_match import prepare_di, read, sha


def require(ok: bool, description: str) -> None:
    if not ok:
        raise ValueError(description)


def verify_pair(original: Path, probe: Path, original_hash: str, probe_hash: str,
                actual: Path, expected: Audio, original_audio: Audio) -> dict[str, Any]:
    require(original.resolve() != probe.resolve() and original_hash != probe_hash,
            f"Same source DI: {original} / {probe}")
    require(sha(original) == original_hash and sha(probe) == probe_hash,
            f"Frozen DI hash mismatch: {original} / {probe}")
    with AudioFile(str(actual)) as stream:
        require(stream.samplerate == RATE and stream.frames == expected.shape[1],
                f"Unexpected persisted DI duration or rate: {actual}")
    persisted = read(actual, 0., expected.shape[1]/RATE)
    require(persisted.shape == expected.shape == original_audio.shape,
            f"Unexpected persisted DI shape: {actual}")
    expected_error = float(np.max(np.abs(persisted-expected)))
    original_error = float(np.max(np.abs(persisted-original_audio)))
    require(expected_error < 2e-7 and original_error > 2e-7,
            f"Persisted DI is not the distinct assigned probe: {actual}")
    return {"original": str(original), "original_sha256": original_hash,
            "probe": str(probe), "probe_sha256": probe_hash, "persisted": str(actual),
            "persisted_sha256": sha(actual), "probe_max_abs_error": expected_error,
            "original_max_abs_difference": original_error}


def audit(root: Path, main: Path, test_only: bool = False) -> list[dict[str, Any]]:
    pairs = []
    for row in json.loads((main/"split.json").read_text()):
        if test_only and row["split"] != "test":
            continue
        folder = main/row["split"]/row["id"]
        result = json.loads((folder/"results.json").read_text())
        require(result["row"] == row and row["player"] != row["probe_player"],
                f"Result or player mismatch: {row['id']}")
        original, probe = Path(row["source"]), Path(row["probe"])
        if row["domain"] == "separated":
            for field in ("receipt", "clean", "separated", "clean_mix_reference"):
                require(sha(Path(row[field])) == row[field+"_sha256"],
                        f"Separated source hash mismatch: {row['id']} / {field}")
            receipt = json.loads(Path(row["receipt"]).read_text())
            matching = [r for r in receipt["rows"] if r["path"] == row["clean"]]
            require(len(matching) == 1 and matching[0]["source"] == original.stem,
                    f"Separated AU source mismatch: {row['id']}")
            batch = Path(row["clean_mix_reference"]).parent/"manifest.json"
            windows = [r for r in json.loads(batch.read_text())
                       if r["reference"] == row["clean_mix_reference"]]
            require(len(windows) == 1 and windows[0]["source"] == original.stem
                    and windows[0]["path"] == row["clean"]
                    and windows[0]["start_s"] == row["separated_start"],
                    f"Separated window source mismatch: {row['id']}")
        pair = verify_pair(
            original, probe, row["source_sha256"], row["probe_sha256"], folder/"probe.wav",
            prepare_di(read(probe, row["probe_start"], 3.), 1.),
            prepare_di(read(original, row["source_start"], 3.), 1.))
        pairs.append({"domain": row["domain"], "split": row["split"], "id": row["id"], **pair})
    qc = root/"qc-transfer"
    for row in json.loads((qc/"split.json").read_text()):
        original, probe = Path(row["original_di"]), Path(row["di"])
        require(sha(Path(row["di_source"])) == row["di_sha256"]
                and sha(Path(row["reference"])) == row["source_sha256"]
                and sha(Path(row["source"])) == row["source_sha256"],
                f"QC source copy mismatch: {row['id']}")
        for mode in ("normalized", "preserved"):
            folder = qc/mode/row["id"]
            result = json.loads((folder/"result.json").read_text())
            require(result["row"] == row and result["mode"] == mode,
                    f"QC result mismatch: {mode} / {row['id']}")
            start, duration = row["start_s"], row["duration_s"]
            level = None if mode == "preserved" else .12
            pair = verify_pair(
                original, probe, row["original_di_sha256"], row["di_sha256"], folder/"di.wav",
                prepare_di(read(probe, start, duration), level=level),
                prepare_di(read(original, start, duration), level=level))
            pairs.append({"domain": f"qc-{mode}", "split": "test", "id": row["id"], **pair})
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--main", type=Path, help="Override root/revision2 for independent reruns")
    parser.add_argument("--test-only", action="store_true")
    a = parser.parse_args()
    pairs = audit(a.root, a.main or a.root/"revision2", a.test_only)
    a.output.write_text(json.dumps(pairs, indent=2))
    print(f"Verified {len(pairs)} persisted distinct-DI pairs")
