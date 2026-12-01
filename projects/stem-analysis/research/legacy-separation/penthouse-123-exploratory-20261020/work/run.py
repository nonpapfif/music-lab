import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path('/Users/elsholtzia/Music/MusicCopyLab')
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from separation_orchestrator import export_local, process_environment

plan = json.loads((BASE / 'plan.json').read_text())
state = {'status': 'waiting', 'pid': os.getpid(), 'jobs': {},
         'purpose': 'exploratory', 'listening_review': 'not_reviewed'}

def save():
    temp = BASE / 'state.tmp'
    temp.write_text(json.dumps(state, indent=2) + '\n')
    temp.replace(BASE / 'state.json')

save()
while True:
    previous = json.loads(Path(plan['wait_for_queue']).read_text())
    if previous['status'] not in {'running', 'waiting_for_kick_back'}:
        break
    try:
        os.kill(previous['pid'], 0)
    except ProcessLookupError:
        break
    time.sleep(15)
source = plan['source']
if hashlib.sha256(Path(source['path']).read_bytes()).hexdigest() != source['sha256']:
    state['status'] = 'failed'
    state['error'] = 'Prepared input hash changed'
    save()
    raise SystemExit(1)
state['status'] = 'running'
save()
for job in plan['jobs']:
    record = {'status': 'running', 'targets': job['targets']}
    state['jobs'][job['id']] = record
    save()
    output = Path(job['output'])
    output.mkdir(parents=True, exist_ok=True)
    job_file = output / 'job.json'
    job_file.write_text(json.dumps(job, indent=2) + '\n')
    try:
        with (output / 'worker.log').open('ab', buffering=0) as log:
            subprocess.run([
                str(ROOT / 'environments/msst/bin/python'), '-u',
                str(ROOT / 'scripts/separation_model_worker.py'), '--job', str(job_file),
            ], cwd=ROOT, env=process_environment(), stdout=log, stderr=log, check=True)
        record['outputs'] = export_local(plan, job, job['model'])
        record['status'] = 'completed'
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        record['status'] = 'failed'
        record['error'] = str(error)
        record['next_action'] = 'Inspect failure and select API fallback for failed targets only.'
    save()
output_root = Path('/Users/elsholtzia/Documents/Codex/2026-10-20/music-copy-orchestrator/outputs')
delivery = output_root / 'PENTHOUSE_123_exploratory'
delivery.mkdir(parents=True, exist_ok=True)
files = list((BASE / 'by-part/PENTHOUSE_123').glob('*/*.mp3'))
vocals = ROOT / ('runs/kanden-penthouse-fresh-20261020/by-part/'
                 'PENTHOUSE_123/vocals/bs-roformer-sw-fixed-installed.mp3')
with zipfile.ZipFile(delivery / 'PENTHOUSE_123_MP3.zip', 'w') as archive:
    for path in files:
        archive.write(path, 'exploratory_' + path.parent.name + '.mp3')
    if vocals.is_file():
        archive.write(vocals, 'vocals.mp3')
with zipfile.ZipFile(delivery / 'PENTHOUSE_123_MP3.zip') as archive:
    if archive.testzip() is not None:
        raise RuntimeError('ZIP validation failed')
state['status'] = 'partial'
state['pid'] = None
state['delivered_candidates'] = [path.parent.name for path in files]
state['issues'] = ['Instrument presence and musical quality remain unverified.']
save()
(delivery / 'review.json').write_bytes((BASE / 'state.json').read_bytes())
(delivery / 'instrument-map.json').write_bytes((BASE / 'instrument-map.json').read_bytes())
