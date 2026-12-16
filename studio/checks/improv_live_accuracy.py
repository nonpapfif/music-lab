import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from improv.live import live
from improv.song import bar_time
from improv.sync import sync


def score(found: list, truth: list, bars: int) -> str:
    err = np.array([bar_time(found, n) - bar_time(truth, n) for n in range(1, bars + 2)])
    good = int((abs(err) <= 0.07).sum())
    median = np.median(abs(err)) * 1000
    bad = ", ".join(f"{n + 1}:{e * 1000:+.0f}" for n, e in enumerate(err) if abs(e) > 0.07)
    return f"{good}/{len(err)} within 70 ms, median {median:.1f} ms, failing bars (ms): {bad}"


def check(home: Path) -> None:
    data = json.loads((home / "chart.json").read_text())
    truth = home / "anchors.reference.json"
    if not truth.exists():
        return print(f"{home.name}: sync path, unchanged")
    stems = json.loads((home / "stems/manifest.json").read_text())["stems"]
    drums, sr = sf.read(home / "stems" / stems["drums"]["path"], dtype="float32")
    bass = sf.read(home / "stems" / stems["bass"]["path"], dtype="float32")[0]
    mix = sf.read(home / "timeline/audio.flac", dtype="float32")[0]
    wanted = json.loads(truth.read_text())
    bars = len(data["bars"])
    print(f"{home.name}: before {score(sync(drums, mix, sr, data, None, bass)[0], wanted, bars)}")
    anchors, report = live(mix, bass, sr, data)
    print(f"{home.name}: after  {score(anchors, wanted, bars)}")
    print(f"{home.name}: repaired {report['repaired']}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?", default=Path("/Volumes/external/music/improv"))
    needed = ("chart.json", "stems/manifest.json", "timeline/audio.flac")
    for home in sorted(p.parse_args().root.iterdir()):
        if all((home / f).exists() for f in needed):
            check(home)


if __name__ == "__main__":
    main()
