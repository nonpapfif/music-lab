import gzip
import hashlib
import io
import json
import math
import os
import re
import subprocess
import threading
import wave
from datetime import UTC, datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import imageio_ffmpeg

from improv.song import backing, build, saved, seekable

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
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
}
CODECS = {"flac": ["-sample_fmt", "s16"], "m4a": ["-b:a", "256k", "-movflags", "+faststart"]}
MAX_CLIP = 120
STRETCH = threading.Lock()
STEMS = dict(zip("vgbdpo", ["vocals", "guitar", "bass", "drums", "piano", "other"]))


def stretched(src: Path, folder: Path, mix: str, speed: float, kind: str = "flac") -> Path:
    out = folder / ".speed" / f"{mix}-{speed:g}.{kind}"
    with STRETCH:
        if out.is_file() and out.stat().st_mtime_ns >= src.stat().st_mtime_ns:
            return out
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_name(f".{os.getpid()}-{threading.get_ident()}-{out.name}")
        tempo = f"atempo={speed}" if speed >= 0.5 else f"atempo=0.5,atempo={speed / 0.5}"
        tempo = tempo if speed != 1 else "anull"
        args = [
            "-v",
            "error",
            "-y",
            "-i",
            str(src),
            "-af",
            tempo,
            *CODECS[kind],
            str(tmp),
        ]
        try:
            subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), *args], capture_output=True, check=True
            )
            if kind == "flac":
                seekable(tmp)
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
    return out


@lru_cache(maxsize=8)
def clip(path: Path, stamp: int, start: float, end: float, speed: float) -> bytes:
    args = ["-v", "error", "-ss", str(start), "-t", str(end - start + 1), "-i", str(path)]
    args += ["-af", f"atempo={speed}"] if speed != 1 else []
    args += ["-t", str((end - start) / speed), "-ar", "44100", "-ac", "2", "-f", "s16le", "-"]
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), *args]
    pcm = subprocess.run(cmd, capture_output=True, check=True).stdout
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return out.getvalue()


def mixes(folder: Path, meta: dict[str, str]) -> dict[str, Path]:
    full = folder / "full.flac"
    return {
        "full": full if full.is_file() else Path(meta["audio"]),
        "backing": folder / "backing.flac",
        "backing-nobass": folder / "backing-nobass.flac",
    }


def stem_mix(folder: Path, code: str) -> Path:
    stems = folder.parent / "stems"
    manifest = stems / "manifest.json"
    out = folder / ".mix" / f"{''.join(c for c in STEMS if c in code)}.flac"
    with STRETCH:
        if not (out.is_file() and out.stat().st_mtime_ns >= manifest.stat().st_mtime_ns):
            found = json.loads(manifest.read_text())["stems"]
            out.parent.mkdir(exist_ok=True)
            tmp = out.with_name(f".{os.getpid()}-{threading.get_ident()}-{out.name}")
            try:
                backing({STEMS[c]: stems / found[STEMS[c]]["path"] for c in set(code)}, tmp, "")
                os.replace(tmp, out)
            finally:
                tmp.unlink(missing_ok=True)
    return out


def mix_file(folder: Path, meta: dict[str, str], name: str) -> Path:
    if code := re.fullmatch(r"mix-([vgbdpo]+)", name):
        return stem_mix(folder, code[1])
    return mixes(folder, meta)[name]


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


def modes(folder: Path, meta: dict) -> list[str]:
    if "modes" in meta:
        return list(meta["modes"])
    chords = json.loads((folder / "map.json").read_text()).get("chords", [])
    score = folder / "score.atex"
    tracks = re.findall(r'\\track "([^"]*)"', score.read_text()) if score.is_file() else []
    played = any(c["symbol"] != "N.C." for c in chords)
    return [
        *(["gi", "gc"] if played else []),
        *(["gt"] if any(t != "Bass" for t in tracks) else []),
        *(["bi"] if played else []),
        *(["bt"] if "Bass" in tracks else []),
        *(["pc"] if played else []),
    ]


def make_server(root: Path, port: int = 8461, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    vendor = (Path(__file__).parent / "web" / "vendor").resolve()
    web = vendor.parent / "index.html"

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, body: bytes = b"{}", kind: str = ".json", **more: str) -> None:
            text = code == 200 and kind in (".json", ".html", ".js") and len(body) > 4096
            if text and "gzip" in self.headers.get("Accept-Encoding", ""):
                body, more = gzip.compress(body, 6), more | {"Content-Encoding": "gzip"}
            self.send_response(code)
            head = {"Content-Type": TYPES[kind], "Content-Length": len(body)} | more
            for key, value in head.items():
                self.send_header(key, str(value))
            self.end_headers()
            self.wfile.write(body)

        def send_clip(
            self, folder: Path, meta: dict[str, str], query: dict[str, list[str]]
        ) -> None:
            try:
                start, end = float(query["start"][0]), float(query["end"][0])
                speed = float(query.get("speed", ["1"])[0])
                file = mix_file(folder, meta, query["mix"][0])
            except (KeyError, ValueError):
                return self.reply(400)
            if not (
                math.isfinite(end)
                and 0 <= start
                and 0.1 <= end - start <= MAX_CLIP
                and 0.5 <= speed <= 1
            ):
                return self.reply(400)
            if not file.is_file():
                return self.reply(404)
            body = clip(file, file.stat().st_mtime_ns, start, end, speed)
            self.reply(200, body, ".wav")

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            path = url.path
            query = parse_qs(url.query)
            if path == "/songs":
                keys = ("title", "artist", "version")
                rows = [{"id": i} | {k: m[k] for k in keys} for i, (_, m) in scan(root).items()]
                rows.sort(key=lambda r: (r["artist"], r["title"], r["version"]))
                return self.reply(200, json.dumps(rows).encode())
            route = re.fullmatch(
                r"/s/([^/]+)/(map\.json|boxes\.json|song\.json|score\.atex|audio/full|audio/backing(?:-nobass)?|audio/mix-[vgbdpo]+)",
                path,
            )
            wav = re.fullmatch(r"/s/([^/]+)/clip", path)
            if wav and (entry := scan(root).get(unquote(wav[1]))):
                return self.send_clip(*entry, query)
            if path == "/":
                file = web
            elif path.startswith("/vendor/"):
                file = (vendor / unquote(path[8:])).resolve()
                if not file.is_relative_to(vendor) or file.suffix not in TYPES:
                    return self.reply(404)
            elif route and (entry := scan(root).get(unquote(route[1]))):
                folder, meta = entry
                if route[2] == "song.json":
                    return self.reply(
                        200,
                        json.dumps(
                            meta
                            | {
                                "audio": None,
                                "nobass": (folder / "backing-nobass.flac").is_file(),
                                "tab": (folder / "score.atex").is_file(),
                                "modes": modes(folder, meta),
                            }
                        ).encode(),
                    )
                audio = route[2].startswith("audio/")
                file = mix_file(folder, meta, route[2][6:]) if audio else folder / route[2]
            else:
                return self.reply(404)
            if not file.is_file():
                return self.reply(200 if file.name == "boxes.json" else 404)
            if route and route[2].startswith("audio/") and ("speed" in query or "fmt" in query):
                try:
                    speed, kind = float(query.get("speed", ["1"])[0]), query.get("fmt", ["flac"])[0]
                except ValueError:
                    return self.reply(400)
                if not 0.25 <= speed <= 1 or kind not in CODECS:
                    return self.reply(400)
                if speed != 1 or kind != "flac":
                    file = stretched(file, folder, route[2][6:], speed, kind)
            size = file.stat().st_size
            span = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            lo, hi = (int(span[1] or 0), int(span[2] or size - 1)) if span else (0, size - 1)
            if span and span[2] and not span[1]:
                lo, hi = max(size - int(span[2]), 0), size - 1
            if span and lo >= size:
                return self.reply(416, b"", file.suffix, **{"Content-Range": f"bytes */{size}"})
            hi = min(hi, size - 1)
            with file.open("rb") as fh:
                fh.seek(lo)
                body = fh.read(hi - lo + 1)
            more = {"Accept-Ranges": "bytes", "Content-Range": f"bytes {lo}-{hi}/{size}"}
            self.reply(206 if span else 200, body, file.suffix, **(more if span else {}))

        def do_POST(self) -> None:
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            route = re.fullmatch(r"/s/([^/]+)/(boxes|anchors)", self.path)
            if not (route and (entry := scan(root).get(unquote(route[1])))):
                return self.reply(404)
            mapdir = entry[0]
            if route[2] == "boxes":
                tmp = mapdir / f".boxes-{threading.get_ident()}.json"
                tmp.write_text(json.dumps(data))
                os.replace(tmp, mapdir / "boxes.json")
            elif isinstance(data, list) and len(data) >= 2:
                if len({a[0] for a in data}) != len(data):
                    return self.reply(400)
                old = json.loads((mapdir / "map.json").read_text())
                raw = Path(old["source"]["path"]).read_bytes()
                notes, melody = saved(mapdir / "notes.json"), saved(mapdir / "melody.json")
                built = build(json.loads(raw), data, old.get("home", 4), notes, melody)
                source = old["source"] | {"sha256": hashlib.sha256(raw).hexdigest()}
                new = old | built | {"anchors": data, "source": source}
                stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
                (mapdir / f"anchors-{stamp}.json").write_text(json.dumps(data))
                (mapdir / "map.json").write_text(json.dumps(new, indent=2))
            else:
                return self.reply(400)
            self.reply(200)

    return ThreadingHTTPServer((host, port), Handler)
