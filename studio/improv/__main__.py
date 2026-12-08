import argparse
import hashlib
import json
from pathlib import Path

from improv.serve import make_server
from improv.song import backing, build

p = argparse.ArgumentParser(prog="improv")
subs = p.add_subparsers(dest="command", required=True)
cmd = subs.add_parser("build")
web = subs.add_parser("serve")
web.add_argument("mapdir", type=Path)
web.add_argument("--audio", type=Path, required=True)
web.add_argument("--port", type=int, default=8461)
web.add_argument("--host", default="127.0.0.1")
for name in ("chart", "anchors", "out"):
    cmd.add_argument(name, type=Path)
cmd.add_argument("--stems", type=Path)
cmd.add_argument("--home", type=int, default=4)
a = p.parse_args()
if a.command == "serve":
    make_server(a.mapdir, a.audio, a.port, a.host).serve_forever()
    raise SystemExit
raw, anchors = a.chart.read_bytes(), json.loads(a.anchors.read_text())
source = {"path": str(a.chart), "sha256": hashlib.sha256(raw).hexdigest()}
result = build(json.loads(raw), anchors, a.home) | {"source": source, "anchors": anchors}
a.out.mkdir(parents=True, exist_ok=True)
(a.out / "map.json").write_text(json.dumps(result | {"status": "unconfirmed"}, indent=2))
if a.stems:
    stems = json.loads(a.stems.read_text())["stems"]
    backing({k: a.stems.parent / v["path"] for k, v in stems.items()}, a.out / "backing.flac")
