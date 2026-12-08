import argparse
import hashlib
import json
from pathlib import Path

from improv.song import backing, build

p = argparse.ArgumentParser(prog="improv")
cmd = p.add_subparsers(required=True).add_parser("build")
for name in ("chart", "anchors", "out"):
    cmd.add_argument(name, type=Path)
cmd.add_argument("--stems", type=Path)
cmd.add_argument("--home", type=int, default=4)
a = p.parse_args()
raw, anchors = a.chart.read_bytes(), json.loads(a.anchors.read_text())
source = {"path": str(a.chart), "sha256": hashlib.sha256(raw).hexdigest()}
result = build(json.loads(raw), anchors, a.home) | {"source": source, "anchors": anchors}
a.out.mkdir(parents=True, exist_ok=True)
(a.out / "map.json").write_text(json.dumps(result | {"status": "unconfirmed"}, indent=2))
if a.stems:
    stems = json.loads(a.stems.read_text())["stems"]
    backing({k: a.stems.parent / v["path"] for k, v in stems.items()}, a.out / "backing.flac")
