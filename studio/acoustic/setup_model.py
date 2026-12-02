"""Install the pinned Apache-2.0 Spotify Basic Pitch ONNX checkpoint locally."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .media import _digest
from .note_model import MODEL, SHA256

REVISION = "fa5997af0a8210982619003269994a1be25eddf3"
URL = f"https://raw.githubusercontent.com/spotify/basic-pitch/{REVISION}/basic_pitch/saved_models/icassp_2022/nmp.onnx"


def install(destination: Path = MODEL) -> Path:
    if destination.is_file() and _digest(destination) == SHA256:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with urlopen(URL, timeout=60) as response, temp.open("wb") as out:
            out.write(response.read(230445))
        if _digest(temp) != SHA256:
            raise RuntimeError("Downloaded Basic Pitch checkpoint checksum mismatch")
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(install())
