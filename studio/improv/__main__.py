import argparse
import json
from pathlib import Path

from acoustic.note_model import MODEL
from improv.add import STEPS, add
from improv.played import melody, transcribe
from improv.serve import make_server
from improv.song import backing, write_map
from improv.tab import write_tab
from improv.tabmap import write_chart

p = argparse.ArgumentParser(prog="improv")
subs = p.add_subparsers(dest="command", required=True)
cmd = subs.add_parser("build")
new = subs.add_parser("add")
new.add_argument("url")
new.add_argument("--slug", required=True)
new.add_argument("--title", required=True)
new.add_argument("--artist", required=True)
new.add_argument("--root", type=Path, default=Path("/Volumes/external/music/improv"))
new.add_argument("--version", default="official audio")
new.add_argument("--until", choices=STEPS, default=STEPS[-1])
new.add_argument("--modes", type=lambda x: x.split(","))
new.add_argument("--live", action="store_true")
web = subs.add_parser("serve")
web.add_argument("root", type=Path)
web.add_argument("--port", type=int, default=8461)
web.add_argument("--host", default="127.0.0.1")
hear = subs.add_parser("notes")
hear.add_argument("manifest", type=Path)
hear.add_argument("mapdir", type=Path)
hear.add_argument("--model", type=Path, default=MODEL)
sheet = subs.add_parser("tab")
sheet.add_argument("pdf", type=Path)
sheet.add_argument("home", type=Path)
tune = subs.add_parser("melody")
tune.add_argument("manifest", type=Path)
tune.add_argument("mapdir", type=Path)
tune.add_argument("--model", type=Path, default=MODEL)
for name in ("chart", "anchors", "out"):
    cmd.add_argument(name, type=Path)
cmd.add_argument("--stems", type=Path)
cmd.add_argument("--home", type=int, default=4)
a = p.parse_args()
if a.command == "serve":
    make_server(a.root, a.port, a.host).serve_forever()
    raise SystemExit
if a.command == "notes":
    transcribe(a.manifest, a.mapdir / "notes.json", a.model)
    raise SystemExit
if a.command == "tab":
    result = write_tab(a.pdf, a.home)
    failed = [n for n, c in result["check"].items() if c["sum_ok"] < 0.95 or c["pitch_ok"] < 0.97]
    target, bad, warn = (
        write_chart(result, a.home) if not (failed or result["problems"]) else (None, [], [])
    )
    shown = {"check": result["check"], "problems": result["problems"]}
    print(json.dumps(shown | {"chart": str(target), "chord_failures": bad, "chord_warnings": warn}))
    raise SystemExit(bool(failed or result["problems"] or bad))
if a.command == "melody":
    melody(a.manifest, a.mapdir / "melody.json", a.model)
    raise SystemExit
if a.command == "add":
    add(a.url, a.root / a.slug, a.title, a.artist, a.version, a.until, a.modes, a.live)
    raise SystemExit
write_map(a.chart, json.loads(a.anchors.read_text()), a.out, a.home)
if a.stems:
    stems = json.loads(a.stems.read_text())["stems"]
    backing({k: a.stems.parent / v["path"] for k, v in stems.items()}, a.out / "backing.flac")
