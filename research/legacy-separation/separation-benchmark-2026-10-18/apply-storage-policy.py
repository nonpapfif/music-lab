from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from separation_orchestrator import alive, export_local, now, save

BASE = Path(__file__).parent
PLAN = json.loads((ROOT / "config/separation-benchmark.json").read_text())
STATE_PATH = BASE / "workflow.json"
state = json.loads(STATE_PATH.read_text())
old_pid = state["worker_pid"]
job_id = "Kanden__msst-38"
child_pid = 96302
if old_pid != 93194 or state["jobs"][job_id]["status"] != "running":
    raise RuntimeError("Unexpected running job; the storage handoff was not applied")
job = next(j for j in PLAN["local_jobs"] if j["id"] == job_id)
model = next(m for m in json.loads(Path(PLAN["registry"]).read_text())["models"]
             if m["id"] == job["model_id"])
maintenance = {"status": "waiting_for_current_model", "job": job_id,
               "previous_pid": old_pid, "model_pid": child_pid, "started_at": now()}
save(BASE / "storage-policy-handoff.json", maintenance)
while True:
    process = subprocess.run(["ps", "-p", str(child_pid), "-o", "stat=", "-o", "command="],
                             capture_output=True, text=True, check=False)
    status = process.stdout.strip()
    if not status or status.startswith("Z"):
        break
    if str(Path(job["output"]) / "job.json") not in status:
        raise RuntimeError("The model PID no longer identifies the expected worker")
    time.sleep(10)
parent = subprocess.run(["ps", "-p", str(old_pid), "-o", "stat="],
                        capture_output=True, text=True, check=True).stdout.strip()
if not parent.startswith("T"):
    raise RuntimeError("The previous orchestrator must remain suspended during handoff")
os.kill(old_pid, signal.SIGTERM)
try:
    os.kill(old_pid, signal.SIGCONT)
except ProcessLookupError:
    pass
for _ in range(100):
    if not alive(old_pid):
        break
    time.sleep(0.1)
else:
    raise RuntimeError("The previous orchestrator did not exit")
state = json.loads(STATE_PATH.read_text())
record = state["jobs"][job_id]
try:
    manifest = json.loads((Path(job["output"]) / "raw-manifest.json").read_text())
    if (manifest["status"] != "complete" or manifest["model"] != model["id"]
            or manifest["input_sha256"] != job["input_sha256"]):
        raise RuntimeError("The current model did not produce a matching completion record")
    record["outputs"] = export_local(PLAN, job, model)
    record.update(status="complete", completed_at=now())
except (OSError, RuntimeError, ValueError) as error:
    record.update(status="failed", error=str(error), completed_at=now())
    print(json.dumps({"job": job_id, "error": str(error)}), flush=True)
cleanup = json.loads((ROOT / "runs/audio-storage-cleanup/report.json").read_text())
validations = {path: entry["validation"] for entry in cleanup["entries"]
               if entry["status"] == "deleted" for path in entry["paths"]}
for completed in state["jobs"].values():
    for item in completed.get("outputs", []):
        if item["raw"] in validations:
            item.update(raw_retained=False, flac_validation=validations[item["raw"]])
save(STATE_PATH, state)
launch = subprocess.run([sys.executable, str(ROOT / "scripts/separation_orchestrator.py"),
                         "launch"], capture_output=True, text=True, check=True, cwd=ROOT)
result = json.loads(launch.stdout)
maintenance.update(status="complete", completed_at=now(), launch=result)
save(BASE / "storage-policy-handoff.json", maintenance)
print(json.dumps(maintenance), flush=True)
