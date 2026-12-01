"""Exercise policy transitions and one numeric render without selecting any target."""

import json
import os
import subprocess
import sys

from policy import PYTHON, ROOT, broker_policy, worker_policy

sys.path.insert(0, str(ROOT / "shared"))
from core import atomic_bytes, public_midi

folder = ROOT / "runner/synthetic-smoke"
work = folder / "work"
public = folder / "public"
for directory in (work, public):
    directory.mkdir(parents=True, exist_ok=True)
midi = public / "public.mid"
atomic_bytes(midi, public_midi())
policies = folder
(policies / "test-broker.sb").write_text(broker_policy(public))
(policies / "test-b.sb").write_text(worker_policy(public, work))
request_read, request_write = os.pipe()
reply_read, reply_write = os.pipe()
process = subprocess.Popen([
    "/usr/bin/sandbox-exec", "-f", str(policies / "test-broker.sb"), str(PYTHON), "-I", "-B",
    str(ROOT / "runner/broker.py"), str(midi),
    str(request_read), str(reply_write),
], pass_fds=(request_read, reply_write), cwd="/")
os.close(request_read)
os.close(reply_write)
with os.fdopen(request_write, "wb") as requests, os.fdopen(reply_read, "rb") as replies:
    hello = json.loads(replies.readline())
    print("broker ready", len(hello["baseline"]), hello["vendor_probes_denied"])
    requests.write(json.dumps(["measure", hello["baseline"]]).encode() + b"\n")
    requests.flush()
    print("broker render audible", json.loads(replies.readline()) is not None)
    requests.write(json.dumps(["seal", hello["baseline"]]).encode() + b"\n")
    requests.flush()
    print("broker editable preset payload", len(json.loads(replies.readline())))
    requests.write(b'["quit",null]\n')
    requests.flush()
if process.wait() != 0:
    raise RuntimeError("Broker smoke failed")
subprocess.run([
    "/usr/bin/sandbox-exec", "-f", str(policies / "test-b.sb"), str(PYTHON), "-I", "-B", "-c",
    "from pedalboard.io import AudioFile; import numpy as np; print('worker modules OK', np.__version__)",
], check=True)
