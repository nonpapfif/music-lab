import json
import re
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from improv.song import build

TYPES = {
    ".html": "text/html",
    ".json": "application/json",
    ".flac": "audio/flac",
    ".js": "text/javascript",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".otf": "font/otf",
    ".svg": "image/svg+xml",
    ".atex": "text/plain; charset=utf-8",
}


def scan(root: Path) -> dict[str, tuple[Path, dict[str, str]]]:
    found = {}
    for depth in range(4):
        for song in root.glob("*/" * depth + "song.json"):
            if (song.parent / "map.json").exists():
                found["~".join(song.parent.relative_to(root).parts) or "."] = (
                    song.parent,
                    json.loads(song.read_text()),
                )
    return found


def make_server(root: Path, port: int = 8461, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    vendor = (Path(__file__).parent / "web" / "vendor").resolve()
    web = vendor.parent / "index.html"

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, body: bytes = b"{}", kind: str = ".json", **more: str) -> None:
            self.send_response(code)
            head = {"Content-Type": TYPES[kind], "Content-Length": len(body)} | more
            for key, value in head.items():
                self.send_header(key, str(value))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path == "/songs":
                keys = ("title", "artist", "version")
                rows = [{"id": i} | {k: m[k] for k in keys} for i, (_, m) in scan(root).items()]
                rows.sort(key=lambda r: (r["artist"], r["title"], r["version"]))
                return self.reply(200, json.dumps(rows).encode())
            route = re.fullmatch(
                r"/s/([^/]+)/(map\.json|boxes\.json|song\.json|score\.atex|audio/full|audio/backing(?:-nobass)?)",
                path,
            )
            if path == "/":
                file = web
            elif path.startswith("/vendor/"):
                file = (vendor / unquote(path[8:])).resolve()
                if not file.is_relative_to(vendor) or file.suffix not in TYPES:
                    return self.reply(404)
            elif route and (entry := scan(root).get(route[1])):
                folder, meta = entry
                if route[2] == "song.json":
                    return self.reply(
                        200,
                        json.dumps(
                            meta
                            | {"audio": None, "nobass": (folder / "backing-nobass.flac").is_file()}
                        ).encode(),
                    )
                files = {
                    "audio/full": Path(meta["audio"]),
                    "audio/backing": folder / "backing.flac",
                    "audio/backing-nobass": folder / "backing-nobass.flac",
                }
                file = files.get(route[2], folder / route[2])
            else:
                return self.reply(404)
            if not file.is_file():
                return self.reply(200 if file.name == "boxes.json" else 404)
            size = file.stat().st_size
            span = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            lo, hi = (int(span[1] or 0), int(span[2] or size - 1)) if span else (0, size - 1)
            hi = min(hi, size - 1)
            with file.open("rb") as fh:
                fh.seek(lo)
                body = fh.read(hi - lo + 1)
            more = {"Accept-Ranges": "bytes", "Content-Range": f"bytes {lo}-{hi}/{size}"}
            self.reply(206 if span else 200, body, file.suffix, **(more if span else {}))

        def do_POST(self) -> None:
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            route = re.fullmatch(r"/s/([^/]+)/(boxes|anchors)", self.path)
            if not (route and (entry := scan(root).get(route[1]))):
                return self.reply(404)
            mapdir = entry[0]
            if route[2] == "boxes":
                (mapdir / "boxes.json").write_text(json.dumps(data))
            elif isinstance(data, list) and len(data) >= 2:
                stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
                (mapdir / f"anchors-{stamp}.json").write_text(json.dumps(data))
                old = json.loads((mapdir / "map.json").read_text())
                chart = json.loads(Path(old["source"]["path"]).read_text())
                new = old | build(chart, data) | {"anchors": data}
                (mapdir / "map.json").write_text(json.dumps(new, indent=2))
            else:
                return self.reply(400)
            self.reply(200)

    return ThreadingHTTPServer((host, port), Handler)
