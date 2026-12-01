import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT=Path('/Users/elsholtzia/Music/MusicCopyLab')
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from separation_orchestrator import export_local, process_environment

plan=json.loads((BASE/'local-plan.json').read_text())
state=dict(status='waiting',worker_pid=os.getpid(),jobs={},listening_review='not_reviewed')

def save():
    temp=BASE/'local-state.tmp'
    temp.write_text(json.dumps(state,indent=2)+'\n')
    temp.replace(BASE/'local-state.json')


def extract(song,source,output):
    output.mkdir(parents=True,exist_ok=True)
    job=dict(id=song,song=song,model=plan['model'],input=str(source),
             input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
             targets=['Lead'],output=str(output))
    job_file=output/'job.json'
    job_file.write_text(json.dumps(job,indent=2)+'\n')
    with (output/'worker.log').open('ab',buffering=0) as log:
        subprocess.run([
            str(ROOT/'environments/msst/bin/python'),'-u',
            str(ROOT/'scripts/separation_model_worker.py'),'--job',str(job_file),
        ],cwd=ROOT,env=process_environment(),stdout=log,stderr=log,check=True)
    mix,sr=sf.read(source,always_2d=True,dtype='float32')
    lead,rate=sf.read(output/'Lead.wav',always_2d=True,dtype='float32')
    if sr!=rate or mix.shape!=lead.shape or not np.isfinite(lead).all():
        raise RuntimeError('Lead output dimensions or samples are invalid')
    rhythm=mix-lead
    sf.write(output/'Rhythm.wav',rhythm,sr,subtype='FLOAT')
    job['selected_outputs']=['Lead','Rhythm']
    records=export_local({'work_dir':plan['work_dir']},job,plan['model'])
    return records


save()
while True:
    previous=json.loads(Path(plan['wait_for']).read_text())
    pid=previous.get('worker_pid')
    if previous['status'] not in {'running','waiting_for_universe'} or not pid:
        break
    try:
        os.kill(pid,0)
    except ProcessLookupError:
        break
    time.sleep(15)
state['status']='running'
save()
for song,track in plan['tracks'].items():
    record=dict(status='running',input=track['input_guitar'])
    state['jobs'][song]=record
    save()
    try:
        source=Path(track['input_guitar'])
        if hashlib.sha256(source.read_bytes()).hexdigest()!=track['input_sha256']:
            raise RuntimeError('Parent guitar stem has changed')
        audio,sr=sf.read(source,always_2d=True,dtype='float32')
        probe=BASE/'local'/song/'probe'
        probe.mkdir(parents=True,exist_ok=True)
        sample=probe/'guitar_sample.flac'
        sf.write(sample,audio[30*sr:42*sr],sr,subtype='PCM_24')
        record['probe']=extract(song,sample,probe/'output')
        record['outputs']=extract(song,source,BASE/'local'/song/'full')
        record.update(status='completed',rhythm_method='input guitar minus predicted lead',
                      musical_quality='not_reviewed')
        out=Path('/Users/elsholtzia/Documents/Codex/2026-10-20/music-copy-orchestrator/outputs')/'Guitar_lead_rhythm'/song/'local'
        out.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(out/'lead_rhythm_MP3.zip','w') as archive:
            for item in record['outputs']:
                path=Path(item['mp3'])
                shutil.copy2(path,out/path.name)
                archive.write(path,path.name)
        with zipfile.ZipFile(out/'lead_rhythm_MP3.zip') as archive:
            if archive.testzip() is not None:
                raise RuntimeError('ZIP validation failed')
        (out/'review.json').write_text(json.dumps(record,indent=2)+'\n')
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
        record.update(status='failed',error=str(error))
    save()
state.update(status='partial',worker_pid=None)
save()
