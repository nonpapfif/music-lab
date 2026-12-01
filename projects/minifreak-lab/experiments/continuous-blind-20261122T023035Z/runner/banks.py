"""Build, resume and freeze labelled VST training shards without target data."""

import fcntl
import os
import sys

from processes import ROOT, isolated_worker

sys.path.insert(0, str(ROOT / "shared"))
from bank_protocol import CONTEXTS, GATES_MS, PITCHES, VERSION
from core import atomic_bytes, atomic_json, file_digest, read_json

FIT_ROWS = 96
PROBE_ROWS = 24
EXTRA_ROWS = 128


def build(rank, callback=None):
    bank_root = ROOT / "datasets" / VERSION
    bank_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (bank_root / "build.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        revision = bank_root / f"bank-{rank:05d}"
        manifest = revision / "manifest.json"
        if manifest.is_file():
            return read_json(manifest)
        indexed = {}
        for context, midi in CONTEXTS.items():
            context_root = revision / context
            public, work = context_root / "public", context_root / "work"
            public.mkdir(mode=0o700, parents=True, exist_ok=True)
            work.mkdir(mode=0o700, exist_ok=True)
            midi_path = public / "public.mid"
            if not midi_path.is_file():
                atomic_bytes(midi_path, midi())
            target = work / "features.sqlite3"
            complete = work / "status.json"
            if not (complete.is_file() and read_json(complete)["state"] == "complete"):
                count = (
                    (EXTRA_ROWS if context == "fit" else PROBE_ROWS)
                    if rank else (FIT_ROWS if context == "fit" else PROBE_ROWS)
                )
                isolated_worker("collect.py", public, work, "extended", (rank, context, count),
                                progress=callback)
            if read_json(complete)["state"] != "complete":
                raise RuntimeError("Training bank stopped before sealing")
            target.chmod(0o400)
            row = read_json(complete)
            indexed[context] = {
                "database": str(target.relative_to(ROOT)), "sha256": file_digest(target),
                "midi_sha256": row["midi_sha256"], "fit_real_renders": row["usable_real_vst_renders"],
                "examples_by_family": row["examples_by_family"],
            }
        snapshot = {
            "training_bank_version": VERSION, "revision": rank, "contexts": indexed,
            "register_probe_pitches": PITCHES, "register_probe_gates_ms": GATES_MS,
            "target_audio_or_metadata_used": False,
        }
        atomic_json(manifest, snapshot)
        manifest.chmod(0o400)
        return snapshot


if __name__ == "__main__":
    os.umask(0o077)
    callback = lambda state: atomic_json(ROOT / "runner/bank-status.json", state)
    build(int(sys.argv[1]), callback)
