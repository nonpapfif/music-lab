import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path('/Users/elsholtzia/Music/MusicCopyLab')
BASE = Path(__file__).resolve().parents[1]
OUT = Path('/Users/elsholtzia/Documents/Codex/2026-10-20/music-copy-orchestrator/outputs/Strings_comparison')
sys.path.insert(0, str(ROOT/'scripts'))
from separation_orchestrator import export_local, process_environment

plan=json.loads((BASE/'plan.json').read_text())
models={m['id']:m for m in json.loads(Path(plan['registry']).read_text())['models']}
state=dict(status='waiting_for_universe',worker_pid=os.getpid(),jobs={},listening_review='not_reviewed')

def save():
    temp=BASE/'workflow.tmp'
    temp.write_text(json.dumps(state,indent=2)+'\n')
    temp.replace(BASE/'workflow.json')

save()
previous=ROOT/'runs/universe-reanalysis-20261020/workflow.json'
while previous.exists():
    record=json.loads(previous.read_text())
    pid=record.get('worker_pid')
    if record['status']!='running' or not pid:
        break
    try:
        os.kill(pid,0)
    except ProcessLookupError:
        break
    time.sleep(15)
state['status']='running'
save()
for job in plan['local_jobs']:
    record=dict(status='running',targets=job['targets'])
    state['jobs'][job['id']]=record
    save()
    folder=Path(job['output'])
    folder.mkdir(parents=True,exist_ok=True)
    job_file=folder/'job.json'
    model=models[job['model_id']]
    job_file.write_text(json.dumps({**job,'model':model},indent=2)+'\n')
    try:
        with (folder/'worker.log').open('ab',buffering=0) as log:
            subprocess.run([
                str(ROOT/'environments/msst/bin/python'),'-u',
                str(ROOT/'scripts/separation_model_worker.py'),'--job',str(job_file),
            ],cwd=ROOT,env=process_environment(),stdout=log,stderr=log,check=True)
        record['outputs']=export_local(plan,{**job,'selected_outputs':['bowed_strings']},model)
        for item in record['outputs']:
            shutil.copy2(item['mp3'],OUT/(job['song']+'_mega53_bowed_strings_new.mp3'))
        record['status']='completed'
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
        record.update(status='failed',error=str(error),next_action='Use verified existing dedicated output for KICK_BACK; prepare only missing KANDEN API job if needed.')
    save()
with zipfile.ZipFile(OUT/'strings_comparison_MP3.zip','w') as archive:
    for file in sorted(OUT.glob('*.mp3')):
        archive.write(file,file.name)
with zipfile.ZipFile(OUT/'strings_comparison_MP3.zip') as archive:
    if archive.testzip() is not None:
        raise RuntimeError('ZIP validation failed')
state.update(status='partial',worker_pid=None,quality_review='not_reviewed')
save()
shutil.copy2(BASE/'workflow.json',OUT/'repair-status.json')
