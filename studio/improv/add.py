import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import imageio_ffmpeg
import requests
import soundfile as sf

from improv.live import live as follow
from improv.song import backing, bar_time, seekable, write_map
from improv.sync import sync
from improv.voicings import LIBRARY

STEPS = ["download", "stems", "backing", "anchors", "meta", "build"]
YT_DLP = "/opt/homebrew/bin/yt-dlp"
MODEL = "bs-roformer-sw-fixed-installed"
TARGETS = ["vocals", "guitar", "bass", "drums", "piano", "other"]
ASSETS = Path.home() / "Projects/music/music-lab/studio"


def run(*argv: object) -> None:
    subprocess.run([str(x) for x in argv], check=True)


def reference(artist: str, title: str) -> dict | None:
    params = {"term": f"{artist} {title}", "country": "jp", "media": "music", "limit": "5"}
    found = requests.get("https://itunes.apple.com/search", params=params, timeout=30).json()
    hits = found["results"]
    hit = next(
        (h for h in hits if title.lower() in h["trackName"].lower()), hits[0] if hits else None
    )
    return hit and {
        "source": f"iTunes Search API, {hit.get('collectionName')}",
        "length": round(hit["trackTimeMillis"] / 1000, 2),
    }


def stage(name: str, out: Path, ins: list[Path], make: Callable[[], None]) -> None:
    ins = [i for i in ins if i.exists()]
    if out.exists() and all(out.stat().st_mtime >= i.stat().st_mtime for i in ins):
        return print(f"{name}: up to date {out.name}", flush=True)
    print(f"{name}: running", flush=True)
    make()
    print(f"{name}: wrote {out}", flush=True)


def add(
    url: str,
    home: Path,
    title: str,
    artist: str,
    version: str,
    until: str,
    modes: list[str] | None = None,
    live: bool = False,
) -> None:
    os.environ.setdefault("MCOPY_ASSETS_ROOT", str(ASSETS))
    source, audio, entry = home / "source.json", home / "audio.flac", home / "map-v1"
    bundle, stems, chart = home / "timeline", home / "stems", home / "chart.json"
    anchors, labels, song = home / "anchors.json", home / "labels.json", entry / "song.json"
    if source.exists() and json.loads(source.read_text())["url"] != url:
        raise SystemExit(f"{home} already holds another source")
    saved = home / "sync-report.json"
    stored = json.loads(saved.read_text()).get("method") if saved.exists() else None
    if live and stored != "live" and anchors.exists():
        os.utime(anchors, (0, 0))
    live = live or stored == "live"

    def download() -> None:
        argv: list[object] = [
            YT_DLP,
            "-f",
            "bestaudio",
            "--no-playlist",
            "--dump-single-json",
            "--no-simulate",
        ]
        argv += ["-o", home / "source/%(id)s.%(ext)s", url]
        info = json.loads(
            subprocess.check_output([str(x) for x in argv], text=True).splitlines()[-1]
        )
        part = audio.with_suffix(".part.flac")
        raw = info["requested_downloads"][0]["filepath"]
        run(
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-v",
            "error",
            "-i",
            raw,
            "-ar",
            44100,
            "-ac",
            2,
            part,
        )
        part.replace(audio)
        text = (info.get("description") or "").split("\n")[0]
        meta = {
            "url": url,
            "id": info["id"],
            "title": info["title"],
            "uploader": info.get("uploader"),
        }
        source.write_text(json.dumps(meta | {"duration": info["duration"], "description": text}))

    def timeline() -> None:
        shutil.rmtree(bundle, ignore_errors=True)
        args = ["--title", f"{artist} - {title}", "--input", audio, "--version", version]
        run(sys.executable, "-m", "recording_timeline", bundle, *args, "--source-url", url)

    def separate() -> None:
        fresh = stems.with_name("stems.new")
        shutil.rmtree(fresh, ignore_errors=True)
        args = [bundle / "manifest.json", fresh, "--model", MODEL, "--targets", *TARGETS]
        try:
            run(sys.executable, "-m", "stem_analysis", "separate", *args)
        except BaseException:
            shutil.rmtree(fresh, ignore_errors=True)
            raise
        if not stems.exists():
            fresh.replace(stems)
            return
        files = sorted(
            (f for f in fresh.rglob("*") if f.is_file()), key=lambda f: f.name == "manifest.json"
        )
        for f in files:
            target = stems / f.relative_to(fresh)
            target.parent.mkdir(parents=True, exist_ok=True)
            f.replace(target)
        shutil.rmtree(fresh)

    def paths() -> dict[str, Path]:
        found = json.loads((stems / "manifest.json").read_text())["stems"]
        return {k: stems / v["path"] for k, v in found.items()}

    def mix() -> None:
        entry.mkdir(exist_ok=True)
        backing(paths(), entry / "backing.flac")
        backing(paths(), entry / "backing-nobass.flac", skip="bass")
        shutil.copyfile(bundle / "audio.flac", entry / "full.flac")
        seekable(entry / "full.flac")

    def align() -> None:
        bass, sr = sf.read(paths()["bass"], dtype="float32")
        mix = sf.read(bundle / "audio.flac", dtype="float32")[0]
        data = json.loads(chart.read_text())
        if live:
            result, report = follow(mix, bass, sr, data)
        else:
            drums = sf.read(paths()["drums"], dtype="float32")[0]
            ref = reference(artist, title)
            result, report = sync(drums, mix, sr, data, ref["length"] if ref else None, bass)
        anchors.write_text(json.dumps(result))
        (home / "sync-report.json").write_text(json.dumps(report, indent=2))

    def describe() -> None:
        bars, points = json.loads(chart.read_text())["bars"], json.loads(anchors.read_text())
        sections = dict.fromkeys(b["section"] for b in bars)
        names = json.loads(labels.read_text()) if labels.exists() else {s: s for s in sections}
        ref = reference(artist, title)
        last, end = bar_time(points, len(bars)), bar_time(points, len(bars) + 1)
        entry.mkdir(exist_ok=True)
        song.write_text(
            json.dumps(
                {
                    "title": title,
                    "artist": artist,
                    "version": version,
                    "audio": str(bundle / "audio.flac"),
                    "end": round(min(sf.info(bundle / "audio.flac").duration, 2 * end - last), 2),
                    "reference": ref,
                    "labels": {s: names.get("labels", names).get(s, s) for s in sections},
                    "labels_status": "candidate",
                    "nobass": True,
                }
                | ({"modes": modes} if modes is not None else {}),
                indent=2,
            )
        )

    def make() -> None:
        saved, points = entry / "map.json", json.loads(anchors.read_text())
        old = json.loads(saved.read_text()) if saved.exists() else {}
        if old and saved.stat().st_mtime >= anchors.stat().st_mtime:
            points = old.get("anchors", points)
        write_map(chart, points, entry, old.get("home", 4))

    jobs = [
        ("download", source, [], download),
        ("stems", bundle / "manifest.json", [audio], timeline),
        ("stems", stems / "manifest.json", [bundle / "manifest.json"], separate),
        ("backing", entry / "backing-nobass.flac", [stems / "manifest.json"], mix),
        ("anchors", anchors, [stems / "manifest.json", chart], align),
        ("meta", song, [anchors, chart, labels], describe),
        (
            "build",
            entry / "map.json",
            [
                anchors,
                chart,
                entry / "notes.json",
                entry / "melody.json",
                home / "tab.json",
                LIBRARY,
            ],
            make,
        ),
    ]
    given = {"title": title, "artist": artist, "version": version}
    for name, out, ins, job in jobs:
        if STEPS.index(name) <= STEPS.index(until):
            if name == "meta" and song.exists():
                old = json.loads(song.read_text())
                if any(old.get(k) != v for k, v in given.items()) or (
                    modes is not None and old.get("modes") != modes
                ):
                    os.utime(song, (0, 0))
            stage(name, out, ins, job)
