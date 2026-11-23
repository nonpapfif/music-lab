"""Write the local job's phase commands and filesystem policies before launch."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "runner"
DOMAIN = ROOT.parent
OLD = DOMAIN / "dry-osc1-blind-20261120/src"
PY = "/Users/elsholtzia/Music/tone/minifreak/.venv/bin/python"
TRANS = "/Users/elsholtzia/Music/Rearrange/.venv/bin/python"
SANDBOX = "/usr/bin/sandbox-exec"
J = lambda x: json.dumps(str(x))
search = f"""(version 1)
(allow default)
(deny network*)
(deny file-read* (subpath {J(DOMAIN)}))
(allow file-read-metadata (literal {J(DOMAIN)}) (literal {J(ROOT)})
 (literal {J(ROOT/'performance')}) (literal {J(ROOT/'performance/fit-audio')}))
(allow file-read* (subpath {J(ROOT/'src')}) (subpath {J(ROOT/'match')})
 (subpath {J(OLD)}) (literal {J(ROOT/'performance/fit.json')})
 (literal {J(ROOT/'performance/fit-audio/target.wav')}))
(deny file-write* (subpath {J(DOMAIN)}))
(allow file-write* (subpath {J(ROOT/'match')})
 (literal {J(W/'search.log')}) (literal {J(W/'isolation.log')}))
"""
evaluate = f"""(version 1)
(allow default)
(deny network*)
(deny file-write* (subpath {J(ROOT/'source')}) (subpath {J(ROOT/'performance')})
 (literal {J(ROOT/'match/selection.json')}) (literal {J(ROOT/'match/selected.vstpreset')})
 (literal {J(ROOT/'match/selection.sha256')}))
"""
for name, content in (("search", search), ("evaluate", evaluate)):
    (W / f"{name}.sb").write_text(content)

probe = """from pathlib import Path
import sys, socket
for name in sys.argv[1:]:
    try:
        with Path(name).open('rb') as f: f.read(1)
    except PermissionError: print('denied:', name)
    else: raise SystemExit('private input could be read')
try:
    socket.socket().bind(('127.0.0.1',0))
except PermissionError: print('denied: network')
else: raise SystemExit('network access allowed')
"""
base = [PY, "-B", str(ROOT / "src/match_run.py"), "--run-dir", str(ROOT),
        "--deadline-utc", "2026-11-21T05:06:00Z", "--workers", "6", "--phase"]
protected = ["source/synth209-229.wav", "source/mv209-229.flac", "performance/heldout.json",
             "performance/performance.json", "separation/synth.wav", "diagnostic/vocals.wav"]
plan = [
    dict(stage="transcription",
         argv=[SANDBOX, "-p", "(version 1)(allow default)(deny network*)", TRANS,"-B",
               str(ROOT/"src/transcribe.py"), "--run-dir", str(ROOT)],
         expected=["performance/fit.json","performance/heldout.json",
                   "performance/performance.json","performance/target.mid",
                   "performance/fit-audio/target.wav"]),
    dict(stage="isolation", argv=[SANDBOX, "-f", str(W/"search.sb"), PY, "-B",
                                  "-c", probe, *[str(ROOT/p) for p in protected]]),
    dict(stage="search", argv=[SANDBOX,"-f",str(W/"search.sb"),*base,"search"],
         expected=["match/selection.json","match/selection.sha256","match/selected.vstpreset"]),
    dict(stage="evaluate",argv=[SANDBOX,"-f",str(W/"evaluate.sb"),*base,"evaluate"],
         expected=["delivery/"+name for name in ("selected.vstpreset","target.mid","target-raw.wav",
                   "candidate-raw.wav","listen.wav","report.json","REPORT.md","SHA256SUMS")])
]
(W/"commands.json").write_text(json.dumps(plan,indent=2)+"\n")
