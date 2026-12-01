"""Generate the reference recording from the original, hand-entered example."""

import math
import wave
from array import array
from pathlib import Path

from rearrange_studio.store import ROOT, Data, read, save


def demo_source(directory: Path) -> Data:
    source = read(ROOT / "examples/passage.json")
    tempo = source["tempo"]
    bars = max(p["bar"] for p in source["phrases"])
    source.update(beats_per_bar=4, steps_per_beat=1)
    source["timeline"] = [
        {"bar": i + 1, "start": i * 240 / tempo, "end": (i + 1) * 240 / tempo} for i in range(bars)
    ]
    source["sections"] = [{"name": "Theme", "start_bar": 1, "end_bar": bars}]
    rate = 16000
    audio = array("f", [0]) * (math.ceil(bars * 240 / tempo * rate) + 1)
    for phrase in source["phrases"]:
        cells = phrase["cells"]
        phrase.update(
            confidence=1.0 if cells is not None else 0.0,
            evidence="Hand-entered demo score",
            importance=1.0,
        )
        for step, pitches in enumerate(cells or []):
            start = round(((phrase["bar"] - 1) * 4 + step) * 60 / tempo * rate)
            length = round(0.86 * 60 / tempo * rate)
            for pitch in pitches:
                omega = 2 * math.pi * 440 * 2 ** ((pitch - 69) / 12) / rate
                for i in range(length):
                    envelope = min(1, i / 160, (length - i) / 320)
                    audio[start + i] += 0.12 * envelope * math.sin(i * omega)
    with wave.open(str(directory / "reference.wav"), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(array("h", (round(v * 32767) for v in audio)).tobytes())
    save(directory / "source.json", source)
    return source
