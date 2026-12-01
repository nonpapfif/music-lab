import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path('/Users/elsholtzia/Music/MusicCopyLab')
BASE = ROOT / 'runs/kanden-penthouse-fresh-20261020'
PREVIOUS = ROOT / 'runs/kick-back-fresh-20261020-024349/workflow.json'
OUTPUT = Path('/Users/elsholtzia/Documents/Codex/2026-10-20/music-copy-orchestrator/outputs')
STATE = BASE / 'queue.json'

def save(status):
    STATE.write_text(json.dumps({'status': status, 'pid': os.getpid()}) + '\n')

save('waiting_for_kick_back')
while PREVIOUS.exists():
    previous = json.loads(PREVIOUS.read_text())
    pid = previous.get('worker_pid')
    if previous.get('status') != 'running' or not pid:
        break
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        break
    time.sleep(15)
save('running')
result = subprocess.run([
    sys.executable, '-u', str(ROOT / 'scripts/separation_orchestrator.py'),
    'run', '--plan', str(BASE / 'plan.json'),
], cwd=ROOT, check=False)
if result.returncode:
    save('failed')
    raise SystemExit(result.returncode)
state = json.loads((BASE / 'workflow.json').read_text())
for song in ['KANDEN', 'PENTHOUSE_123']:
    target = OUTPUT / (song + '_fresh')
    target.mkdir(parents=True, exist_ok=True)
    files = list((BASE / 'by-part' / song).glob('*/*.mp3'))
    if files:
        with zipfile.ZipFile(target / (song + '_MP3.zip'), 'w') as archive:
            for file in files:
                archive.write(file, file.parent.name + '.mp3')
        with zipfile.ZipFile(target / (song + '_MP3.zip')) as archive:
            if archive.testzip() is not None:
                raise RuntimeError('ZIP validation failed')
    for name in ['source.json', 'analysis.json', 'instrument-map.json']:
        (target / name).write_bytes((BASE / song / name).read_bytes())
    (target / 'review.json').write_text(json.dumps({
        'status': 'partial', 'listening_review': 'not_reviewed',
        'delivered_parts': [file.parent.name for file in files],
        'workflow_path': str(BASE / 'workflow.json'),
        'technical_status': state.get('technical_status'),
    }, indent=2) + '\n')
save('partial_listening_not_reviewed')
