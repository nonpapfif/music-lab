"""Distinguish random repeat spread from an edited-instance versus saved-file discrepancy."""
import sys
from pathlib import Path
from itertools import combinations
from statistics import median
import numpy as np
from bench import FIRST, ROOT, load, save
from minifreak_lab.match_render import MiniFreakRenderer,RenderConfig
from minifreak_lab.match_features import read_wav,measure,distance
role=sys.argv[1]
d=ROOT/"new96"/role
edits=load(d/"B-settings.json")["requested_edits"]
man=load(d/"manifest.json")
out=ROOT/"stability"/role
out.mkdir(parents=True,exist_ok=True)
with MiniFreakRenderer(midi_path=FIRST/role/"input/phrase.mid",config=RenderConfig(tail_seconds=2.5)) as host:
    spans=host.midi_info.note_spans
    def get(x):return measure(x,48000,spans)
    before=get(read_wav(d/"reloads/B-before.wav")[0])
    features={"edit":[],"file":[]}
    events=[]
    for i in range(10):
        for kind in (("edit","file") if i%2==0 else ("file","edit")):
            r=host.render(d/("A.vstpreset" if kind=="edit" else "B.vstpreset"),edits=edits if kind=="edit" else {})
            f=get(r.audio)
            features[kind].append(f)
            events.append({"kind":kind,"i":i,"rms_db":20*np.log10(f.rms),"distance_original":distance(before,f)["score"]})
    families={}
    for a,b in (("edit","edit"),("file","file"),("edit","file")):
        pairs=combinations(features[a],2) if a==b else ((v,w) for v in features[a] for w in features[b])
        ds=[distance(v,w)["score"] for v,w in pairs]
        families[a+"_"+b]={"median":median(ds),"min":min(ds),"max":max(ds)}
    save(out/"pairs.json",{"events":events,"distances":families})
    print(role,families,flush=True)
