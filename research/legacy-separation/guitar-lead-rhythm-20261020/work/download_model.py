import hashlib
import json
from pathlib import Path

import requests

folder=Path('/Users/elsholtzia/Music/MusicCopyLab/models/separation/lead-rhythm-listra92')
folder.mkdir(parents=True,exist_ok=True)
base='https://huggingface.co/noblebarkrr/mvsepless_resources/resolve/main/mel_band_roformer/'
expected='b3c47bca33609ca1ba0bb2d2076410bfd1eb941b051b72afc1f3e24d12b17eef'
assets=[]
for name in ['mbr_lead_rhythm_guitar_listra92_config.yaml','mbr_lead_rhythm_guitar_listra92.ckpt']:
 target=folder/name
 with requests.get(base+name,stream=True,timeout=(20,180)) as response:
  response.raise_for_status()
  temp=target.with_suffix(target.suffix+'.partial')
  with temp.open('wb') as output:
   for chunk in response.iter_content(1024*1024):output.write(chunk)
 digest=hashlib.sha256(temp.read_bytes()).hexdigest()
 if name.endswith('.ckpt') and digest!=expected:raise RuntimeError('Checkpoint checksum mismatch')
 temp.replace(target)
 assets.append(dict(path=str(target),sha256=digest,url=base+name))
 print('Downloaded and hashed',name,flush=True)
(folder/'assets.json').write_text(json.dumps(dict(assets=assets,checksum_reference='https://github.com/pedromtcosta/sound-razor/blob/master/sound_razor/guitar_split.py'),indent=2)+'\n')
