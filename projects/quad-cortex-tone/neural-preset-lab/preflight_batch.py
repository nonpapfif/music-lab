"""Exercise each preset in an isolated AU process before the long measurement queue."""
import collections
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

base = Path(__file__).resolve().parent
out = base/'preflight'/'per-preset'
out.mkdir(exist_ok=True)
queue = json.loads((base/'queue.json').read_text())
env = {**os.environ, 'OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1','OMP_NUM_THREADS':'1'}

def probe(job):
    dest = out / (job["id"] + ".json")
    if dest.exists():
        return
    source = dest.with_suffix('.probe')
    try:
        res = subprocess.run([sys.executable,str(base/'preflight_all.py'),job['family'],job['id']],
                             cwd=base,env={**env, 'PREFLIGHT_OUTPUT':str(source)},capture_output=True,timeout=100)
        data = json.loads(source.read_text()) if source.exists() and source.stat().st_size else {}
        if res.returncode or not data:
            data.update(status="host_failed",exit_code=res.returncode,
                        message=res.stderr[-512:].decode(errors='replace'))
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        data = dict(status="host_failed",message=str(exc))
    data.update(id=job['id'],name=job['name'],family=job['family'])
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False));tmp.replace(dest)

groups = [[j for j in queue if j['family']==f] for f in dict.fromkeys(j['family'] for j in queue)]
interleaved = [group[i] for i in range(max(map(len,groups))) for group in groups if i<len(group)]
if "--repair" in sys.argv:
    import datetime
    previous = out.parent / ("recheck-" + datetime.datetime.now().strftime("%H%M%S"))
    previous.mkdir(exist_ok=True)
    repair = []
    for j in interleaved:
        path = out / (j["id"]+".json")
        if path.exists() and json.loads(path.read_text()).get("status") != "audible":
            path.replace(previous / path.name)
            repair.append(j)
    interleaved = repair
with concurrent.futures.ThreadPoolExecutor(max_workers=5 if "--repair" in sys.argv else 10) as pool:
    for _ in pool.map(probe,interleaved):
        pass
rows = [json.loads(p.read_text()) for p in sorted(out.glob('*.json'))]
summary = {f:dict(collections.Counter(j['status'] for j in rows if j['family']==f))
           for f in dict.fromkeys(j['family'] for j in queue)}
(base/'preflight'/'summary.json').write_text(json.dumps(summary,indent=2))
print(summary,flush=True)
