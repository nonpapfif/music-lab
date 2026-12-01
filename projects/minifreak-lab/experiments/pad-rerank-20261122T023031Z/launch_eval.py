"""Allow only the detached evaluator to read test inputs; keep prior artifacts read-only."""

import json
import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
case = sys.argv[1]
dest = root / case
out = dest / "evaluation"
out.mkdir(exist_ok=True)
policy = ('(version 1)\n(allow default)\n(deny network*)\n(deny file-write* '
          '(subpath "/Library/Arturia") (subpath "/System/Volumes/Data/Library/Arturia") '
          f'(subpath {json.dumps(str(root.parent))}))\n'
          f'(allow file-write* (subpath {json.dumps(str(out))}))\n')
profile = dest / "eval.sb"
profile.write_text(policy)
env = {k: os.environ[k] for k in ("HOME","USER","LOGNAME","PATH","TMPDIR") if k in os.environ}
env.update(LC_ALL="C", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
subprocess.run(["/usr/bin/sandbox-exec","-f",str(profile),
                "/Users/elsholtzia/Music/tone/minifreak/.venv/bin/python","-I","-B","-u",
                str(root/"evaluate.py"),case],cwd="/",env=env,check=True)
