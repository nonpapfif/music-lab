import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT=Path('/Users/elsholtzia/Music/MusicCopyLab')
BASE=Path(__file__).resolve().parents[1]
api=BASE/'api'
while True:
    state=json.loads((api/'state.json').read_text())
    if state['status'] in {'complete','stopped'}:
        break
    pid=state.get('worker_pid')
    if pid:
        try:
            os.kill(pid,0)
        except ProcessLookupError:
            raise RuntimeError('API worker exited; inspect saved state') from None
    time.sleep(30)
subprocess.run([sys.executable,str(ROOT/'scripts/mvsep_batch.py'),'mp3',
                '--work-dir',str(api)],check=True)
for job in state['jobs']:
    if job['status']!='downloaded':
        continue
    out=Path('/Users/elsholtzia/Documents/Codex/2026-10-20/music-copy-orchestrator/outputs')/'Guitar_lead_rhythm'/job['song']/'mvsep_api'
    out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out/'lead_rhythm_MP3.zip','w') as archive:
        for stem in job['selected_outputs']:
            file=api/job['song']/(stem+'.mp3')
            shutil.copy2(file,out/file.name)
            archive.write(file,file.name)
    with zipfile.ZipFile(out/'lead_rhythm_MP3.zip') as archive:
        if archive.testzip() is not None:
            raise RuntimeError('ZIP validation failed')
    (out/'review.json').write_text(json.dumps(dict(status='partial',
        model='MVSep Lead/Rhythm Guitar',settings=job['settings'],
        job_hash=job['hash'],quality_review='not_reviewed',
        interpretation='Estimated lead and rhythm roles, not original guitar tracks.'),indent=2)+'\n')
