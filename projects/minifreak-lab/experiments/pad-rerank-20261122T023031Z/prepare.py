"""Export a stratified set of numeric proposals and their public inputs for replay."""

import hashlib
import json
import os
import shutil
import sqlite3
import struct
import sys
from pathlib import Path

SOURCE = Path("/Volumes/external/MiniFreak/blind-factory-20261121T163938Z")
DEST = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE / "runner"))
from policy import broker_policy, clauses, read_scope


def prepare(case):
    src = SOURCE / "production" / case
    dst = DEST / case
    inp = dst / "public"
    out = dst / "results"
    inp.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    seal = json.loads((src / "sealed/first.json").read_text())
    for filename, source, key in (
        ("public.mid", "public/public.mid", "public_midi_sha256"),
        ("reference.wav", "public/reference.wav", "public_wav_sha256"),
        ("incumbent.vstpreset", "sealed/candidate.vstpreset", "candidate_sha256"),
    ):
        data = (src / source).read_bytes()
        assert hashlib.sha256(data).hexdigest() == seal[key]
        (inp / filename).write_bytes(data)
    uri = (src / "work/trials.sqlite3").as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as db:
        rows = []
        seconds = 0
        for idx, blob, score, elapsed in db.execute(
            "SELECT id,vector,score,seconds FROM trials ORDER BY id"
        ):
            seconds += elapsed
            if score is not None:
                rows.append((score, idx, struct.unpack(f"={len(blob)//8}d", blob), seconds))
    candidates = sorted(rows)
    chosen = {row[1]: row for row in candidates[:20]}
    for bucket in range(6):
        matching = [r for r in candidates if min(5, int(r[3] // 600)) == bucket]
        chosen.update((row[1], row) for row in matching[:4])
    engines = set()
    for row in candidates:
        if row[2][0] not in engines:
            engines.add(row[2][0])
            chosen[row[1]] = row
    records = [{"trial": i, "vector": vec, "search_distance": s}
               for s, i, vec, _ in chosen.values()]
    (inp / "proposals.json").write_text(json.dumps(records))
    profile = broker_policy(inp) + read_scope([inp], [DEST / "rescore.py"])
    profile += read_scope([out]) + clauses("allow", "file-write*", "subpath", [out])
    (dst / "render.sb").write_text(profile)
    print(case, "selected", len(records), "of", len(rows), "engines", len(engines))


if __name__ == "__main__":
    for case_id in ("case-03", "case-08"):
        prepare(case_id)
