"""Verify that each installed preset reads back and produces audio on actual Telecaster DI."""
import collections
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from au_host import load_plugin, service_events
import worker as w

import os

base = Path(__file__).resolve().parent
family = sys.argv[1]
jobs = [j for j in json.loads((base / "queue.json").read_text()) if j["family"] == family]
name = jobs[0]["plugin"]
component = w.COMPONENTS / (name + ".component")
def fresh():
    au = load_plugin(str(component))
    envelope, _ = w.au_state(au.raw_state)
    return au, envelope

retry_ids = set(sys.argv[2:])
if retry_ids:
    jobs = [j for j in jobs if j["id"] in retry_ids]
shard = int(os.getenv("SHARD", "0"))
shards = int(os.getenv("SHARDS", "1"))
jobs = jobs[shard::shards]
dry, sr = sf.read(w.DI_ROOT / w.DI_NAMES["P1"], dtype="float32")
assert sr == 48_000
start = 10 * sr
clip = dry[start:start + 4 * sr]
audio = np.tile(np.pad(clip, (sr//2, sr//4)), (2, 1))
rows = []
dest = base / "preflight" / (family + (".sample." + jobs[0]["id"] if retry_ids else ".all") + f".{shard}.jsonl")
if "PREFLIGHT_OUTPUT" in os.environ:
    dest = Path(os.environ["PREFLIGHT_OUTPUT"])
with dest.open("w", buffering=1) as log:
    for job in jobs:
        row = {k:job[k] for k in ("id","preset_sha256","artist","name")}
        try:
            plugin, envelope = fresh()
            original_state = plugin.raw_state
            preset = Path(job["preset"])
            root = w.load(preset, w.PRESET_TAGS[name])
            app = w.preset_xml(next(c for c in root.children if c.tag == "appModel"))
            _, state_root = w.au_state(original_state)
            w.merge_state(state_root,app)
            w.set_state(plugin,envelope,state_root)
            if not getattr(plugin, "native_manages_initialization", False):
                plugin.process(np.zeros((2, 4800), np.float32), sr, buffer_size=256, reset=True)
                service_events(0.45)
                w.set_state(plugin, envelope, state_root)
            y = plugin.process(audio, sr, buffer_size=256, reset=True)
            if np.max(np.abs(y)) < 0.00056:
                service_events(1.5)
                w.set_state(plugin, envelope, state_root)
                y = plugin.process(audio, sr, buffer_size=256, reset=True)
                row["second_setup_check"] = True
            if y.shape != audio.shape or not np.isfinite(y).all():
                raise ValueError("Invalid AU render")
            _, back = w.au_state(plugin.raw_state)
            check = w.compare_state(w.fields(app),w.fields(back),name)
            level = w.rms(y[:,sr//2:-sr//4])
            peak = float(np.max(np.abs(y[:,sr//2:-sr//4])))
            noise = w.rms(y[:,:sr//2])
            row.update(matched_fields=check["matched_fields"],
                       known_omissions=check["known_omissions"], differences=check["differences"],
                       peak_dbfs=w.db(peak), rms_dbfs=w.db(level), preroll_dbfs=w.db(noise))
            if check["differences"]:
                row["status"] = "state_mismatch"
            elif w.db(level) < -80 or w.db(peak) < -65 or w.db(level) - w.db(noise) < 3:
                row["status"] = "weak_or_silent"
            else:
                row["status"] = "audible"
        except Exception as exc:
            row.update(status="error",error=f"{type(exc).__name__}: {exc}")
        log.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
        rows.append(row)
print(family,dict(collections.Counter(v["status"] for v in rows)),flush=True)
