"""Launch the VST host with the previously validated local service environment."""

import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "PATH", "TMPDIR") if k in os.environ}
env.update(LC_ALL="C", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
dst = root / sys.argv[1]
subprocess.run(["/usr/bin/sandbox-exec", "-f", str(dst / "render.sb"),
                "/Users/elsholtzia/Music/tone/minifreak/.venv/bin/python", "-I", "-B", "-u",
                str(root / "rescore.py"), str(dst)], check=True, cwd="/", env=env)
