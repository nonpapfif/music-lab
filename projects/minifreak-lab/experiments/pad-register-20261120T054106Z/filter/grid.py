"""Compare register at fixed notes and adjust one delivered MiniFreak pad."""
import json
from pathlib import Path
from itertools import combinations
from statistics import median
import numpy as np
from pedalboard.io import AudioFile
from minifreak_lab.match_features import measure,distance,read_wav,CLIP_PEAK
from minifreak_lab.match_render import MiniFreakRenderer, RenderConfig, write_raw_wav
from minifreak_lab.presets import read_preset,digest
from minifreak_lab.match_midi import read_midi

HERE=Path(__file__).resolve().parent
R=HERE.parents[1]/"oscillator-20261120T045253Z"
F=HERE.parents[1]/"first-validation-20261120T041844Z"/"pad"
SOURCE=R/"delivery/new96/pad/B.vstpreset"
DIRS={"fit":F/"input","prior":F/"release-evaluation","listened":R/"heldout/pad"}
EDGES=32*2**(np.arange(37)/4)
N=8192
FREQ=np.fft.rfftfreq(N,1/48000)
WINDOW=np.hanning(N)
def save(p,j):p.write_text(json.dumps(j,ensure_ascii=False,indent=2)+"\n")
def bands(y,spans):
    rows=[]
    peaks=[]
    mid=[]
    high=[]
    for start,stop in sorted(set(spans)):
        a=y[:,round((start+.13)*48000):round(stop*48000)]
        fr=np.lib.stride_tricks.sliding_window_view(a,N,axis=-1)[:,::2048]
        p=(abs(np.fft.rfft(fr*WINDOW,axis=-1))**2).mean(axis=(0,1))
        p/=p.sum()
        vec=np.histogram(FREQ,EDGES,weights=p)[0]
        rows.append(vec/vec.sum())
        high.append(float(p[(FREQ>=1024)&(FREQ<2048)].sum()))
        mid.append(float(FREQ[np.searchsorted(p.cumsum(),.75)]))
        local=np.flatnonzero((p[1:-1]>p[:-2])&(p[1:-1]>p[2:]))+1
        peaks.append(sorted([float(FREQ[i]) for i in sorted(local,key=lambda i:-p[i])[:3]]))
    return np.stack(rows),{'high_fraction':high,'energy_75_hz':mid,'three_peak_hz':peaks}
def desc(data,spans):
    assert np.isfinite(data).all() and 1e-7<np.max(abs(data))<CLIP_PEAK
    v,b=bands(data,spans)
    return v,b,measure(data,48000,spans)
def rate(y,spans,target):
    v,b,features=desc(y,spans)
    shift=float(np.mean(np.abs(v.cumsum(axis=1)-target[0].cumsum(axis=1)).sum(axis=1))*.25)
    tone=distance(target[2],features)['score']
    return {'register_distance_octaves':shift,'tone_distance':tone,'objective':shift+.40*tone,**b}
def request(tag,edits):
    try:
        result=host.render_candidate(SOURCE,edits=edits)
        row=rate(result.audio,spans,tgt)
        rows.append({'tag':tag,'edits':edits,**row})
    except (RuntimeError,ValueError) as e:
        rows.append({'tag':tag,'edits':edits,'error':str(e)})
def copyset(path,clips):
    rms=[np.sqrt(np.mean(np.square(y,dtype=np.float64))) for y in clips]
    ys=[y*min(rms)/r for y,r in zip(clips,rms,strict=True)]
    factor=min(1,.98/max(np.max(abs(y)) for y in ys))
    bits=[ys[0]*factor]
    for y in ys[1:]:
        bits.extend([np.zeros((2,36000),np.float32),y*factor])
    audio=np.concatenate(bits,axis=1).astype(np.float32)
    with AudioFile(str(path),'w',48000,2,bit_depth=24) as f:f.write(audio)
    read,sr=read_wav(path)
    assert sr==48000 and np.max(abs(read-audio))<3e-7

targets={}
for name,d in DIRS.items():
    raw,sr=read_wav(d/'reference.wav'); spans=read_midi(d/'phrase.mid').note_spans
    targets[name]=(raw,spans,desc(raw,spans))
spans=targets['fit'][1];tgt=targets['fit'][2]
rows=[]
with MiniFreakRenderer(midi_path=DIRS['fit']/'phrase.mid',config=RenderConfig(tail_seconds=2.5)) as host:
    patch=host.inspect(SOURCE)
    request('unchanged',{})
    import sys
    mode=sys.argv[1]
    if mode!='collect':
        for cutoff in {0:[.47,.51],1:[.48,.52],2:[.49,.53],3:[.50,.54]}[int(mode)]:
            for res in (.15,.30,.43,.52):
                request('bandpass',{'Vcf_Cutoff':cutoff,'Vcf_Resonance':res})
        save(HERE/f'grid-{mode}.json',rows)
        sys.exit(0)
    pool=[r for p in HERE.glob('grid-*.json') for r in json.loads(p.read_text()) if 'objective' in r]
    oldrows=[r for r in pool if r['tag']=='unchanged']
    reference_limit=median(r['tone_distance'] for r in oldrows)
    for r in oldrows: print('baseline',r['register_distance_octaves'],r['tone_distance'])
    elig=sorted([r for r in pool if r['edits'] and r['tone_distance']<=reference_limit],key=lambda r:r['register_distance_octaves'])
    shortlist=[]
    for c in [oldrows[0],*elig[:4]]:
        reps=[rate(host.render_candidate(SOURCE,edits=c['edits']).audio,spans,tgt) for _ in range(3)]
        shortlist.append({'edits':c['edits'],'reg':median(x['register_distance_octaves'] for x in reps),'tone':median(x['tone_distance'] for x in reps),'repeats':reps})
    winner=min([r for r in shortlist if r['tone']<=shortlist[0]['tone']],key=lambda r:r['reg'])
    save(HERE/'fit.json',{'candidates':shortlist,'winner':winner})
    print('selected',winner['edits'],flush=True)
    host.export_preset(SOURCE,winner['edits'],HERE/'Pad.vstpreset')
report={}
for name,d in DIRS.items():
    ref,spans,target=targets[name]
    with MiniFreakRenderer(midi_path=d/'phrase.mid',config=RenderConfig(tail_seconds=2.5)) as host:
        revisions={}
        clips={}
        for label,file in [('old',SOURCE),('corrected',HERE/'Pad.vstpreset')]:
            rr=[]
            for i in range(3):
                render=host.render(file)
                assert all(abs(render.raw_readback[k]-v)<.0002 for k,v in (winner['edits'] if label=='corrected' else {}).items())
                rr.append(rate(render.audio,spans,target))
                if i==0:
                    clips[label]=render.audio
                    if name=='listened':write_raw_wav(HERE/(label+'.wav'),render.audio,48000)
            revisions[label]=rr
        report[name]={'reference':target[1],'repeats':revisions}
        if name=='listened':
            copyset(HERE/'reference-then-corrected.wav',[ref,clips['corrected']])
            # Play exactly the first version from the previous listening file as the middle segment.
            prev,sr=read_wav(R/'delivery/validation/new96/pad/new.wav')
            copyset(HERE/'reference-old-corrected.wav',[ref,prev,clips['corrected']])
save(HERE/'validation.json',report)
