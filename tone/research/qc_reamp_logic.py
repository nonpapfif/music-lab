"""Record one explicitly armed Logic sweep take without changing the QC grid."""

from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import numpy as np
from pedalboard.io import AudioFile

from quad_cortex.reamp_dataset import SAMPLE_RATE, sha256

APP = "com.apple.logic10"
WINDOW_SIZES = ((1024, 890), (1024, 893))
CAPTURE_TRACK = 'group (selected) Track 31 “QC Wet 3-4”, no output'
STOP_POINT = (324, 50)
RECORD_POINT = (403, 51)


def call(arguments: list[str], output: Path) -> dict[str, Any]:
    command = ["orca", "computer", *arguments, "--app", APP, "--json", "--no-screenshot"]
    process = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
    output.write_text(process.stdout + "\n" + process.stderr)
    result: dict[str, Any] = json.loads(process.stdout)
    if process.returncode or not result.get("ok"):
        raise RuntimeError(f"Logic UI operation failed: {result.get('error')}")
    return dict(result["result"])


def snapshot(output: Path) -> dict[str, Any]:
    state = dict(call(["get-app-state"], output)["snapshot"])
    # The Orca tree reports a title, which is not a unique document identity.
    script = (
        'tell application "System Events"\n'
        f'tell (first application process whose bundle identifier is "{APP}")\n'
        'set w to front window\n'
        'return (name of w) & linefeed & (value of attribute "AXDocument" of w as text)\n'
        'end tell\nend tell'
    )
    process = subprocess.run(["osascript", "-e", script], capture_output=True, text=True,
                             timeout=15, check=True)
    output.with_name(output.stem + "-document.txt").write_text(process.stdout)
    title, _, document = process.stdout.rstrip("\n").partition("\n")
    if title != state["window"]["title"]:
        raise RuntimeError("Logic window changed during document readback")
    state["documentPath"] = document
    return state


def check_layout(state: dict[str, Any], project: Path) -> str:
    document = state.get("documentPath")
    if not isinstance(document, str):
        raise RuntimeError("Logic document path is unavailable")
    if document.startswith("file:"):
        url = urlsplit(document)
        if url.netloc not in ("", "localhost") or url.query or url.fragment:
            raise RuntimeError("Unexpected Logic document URL")
        document = unquote(url.path)
    actual = Path(document)
    if not actual.is_absolute() or actual.resolve() != project.resolve():
        raise RuntimeError("Unexpected Logic document path")
    tree = str(state["treeText"]).replace("Record Enable, recording,", "Record Enable,")
    window = state["window"]
    armed_tracks: set[int] = set()
    track: int | None = None
    for line in tree.splitlines():
        match = re.search(r"group(?: \(selected\))? Track (\d+) “", line)
        if match:
            track = int(match[1])
        if "checkbox Record Enable, Value: 1" in line:
            if track is None:
                raise RuntimeError("Armed track identity is unavailable")
            armed_tracks.add(track)
    if (window["title"] != f"{project.stem} - Tracks"
        or (window["width"], window["height"]) not in WINDOW_SIZES
        or state["truncation"]["truncated"]
        or "dialog " in tree or "sheet " in tree
        or CAPTURE_TRACK not in tree
        or armed_tracks != {31}
        or "switch record, Value: on" not in tree
        or "button No Output" not in tree
        or "button Input 3-4" not in tree):
        raise RuntimeError("Unexpected Logic project, dialog, layout, or recording track")
    return str(tree)


def click(point: tuple[int, int], receipt: Path) -> None:
    call(["click", "--x", str(point[0]), "--y", str(point[1])], receipt)


def recording(tree: str, enabled: bool) -> bool:
    value = int(enabled)
    return f"toggle button Record, Value: {value}" in tree and (
        f"toggle button Play, Value: {value}" in tree
    )


def at_start(tree: str) -> bool:
    return "bar, Value: 1," in tree and "beat, Value: 1," in tree


def peek_pcm24(path: Path) -> tuple[int, float]:
    raw = path.read_bytes()
    if raw[:4] not in (b"RIFF", b"RF64") or raw[8:12] != b"WAVE":
        raise RuntimeError("Unexpected recording file type")
    offset = 12
    fmt_verified = False
    while offset + 8 <= min(len(raw), 4096):
        ident, size = struct.unpack_from("<4sI", raw, offset)
        if ident == b"data":
            if not fmt_verified:
                raise RuntimeError("Recording format was not verified before data")
            break
        if ident == b"fmt ":
            if size < 16 or offset + 24 > len(raw):
                raise RuntimeError("Incomplete recording format")
            encoding, channels, rate, _, align, bits = struct.unpack_from(
                "<HHIIHH", raw, offset + 8
            )
            if (encoding, channels, rate, align, bits) != (1, 2, SAMPLE_RATE, 6, 24):
                raise RuntimeError("Unexpected recording PCM format")
            fmt_verified = True
        offset += 8 + size + size % 2
    else:
        return 0, 0.0
    payload = raw[offset + 8:]
    count = len(payload) // 6
    if count == 0:
        return 0, 0.0
    b = np.frombuffer(payload[:count * 6], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    bits = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    samples = np.where(bits & 0x800000, bits - 0x1000000, bits)
    return count, float(np.max(np.abs(samples))) / 2**23


def record(project: Path, receipt_dir: Path, input_sha: str, frames: int) -> Path:
    receipt_dir.mkdir(exist_ok=False, parents=True)
    media = project / "Media" / "Audio Files"
    source = media / "P1 - STL-1 Bridge.wav"
    if sha256(source) != input_sha:
        raise RuntimeError("Logic source file identity changed")
    subprocess.run(["open", "-a", "Logic Pro"], check=True)
    before = check_layout(snapshot(receipt_dir / "logic-before.json"), project)
    if not recording(before, False):
        raise RuntimeError("Logic playback or recording is already active")
    if not at_start(before):
        click(STOP_POINT, receipt_dir / "logic-rewind-action.json")
        before = check_layout(snapshot(receipt_dir / "logic-rewound.json"), project)
    if not at_start(before) or not recording(before, False):
        raise RuntimeError("Logic is not stopped at bar 1 beat 1")
    existing = set(media.glob("*.wav"))
    take: Path | None = None
    try:
        click(RECORD_POINT, receipt_dir / "logic-record-action.json")
        current = check_layout(snapshot(receipt_dir / "logic-recording.json"), project)
        if not recording(current, True):
            raise RuntimeError("Logic did not start recording")
        deadline = time.monotonic() + frames / SAMPLE_RATE + 15
        while time.monotonic() < deadline:
            candidates = set(media.glob("*.wav")) - existing
            if len(candidates) > 1:
                raise RuntimeError("Multiple new recordings appeared")
            if candidates:
                take = candidates.pop()
                if not re.fullmatch(r"QC Wet 3-4 #\d+\.wav", take.name):
                    raise RuntimeError("Unexpected recording track filename")
                count, peak = peek_pcm24(take)
                if peak >= .999:
                    raise RuntimeError("Clipping during capture")
                if count >= frames + SAMPLE_RATE // 4:
                    break
            time.sleep(.25)
        else:
            raise RuntimeError("Logic recording did not reach the required duration")
    finally:
        # A failed click may have been delivered before its response was lost.
        current = check_layout(snapshot(receipt_dir / "logic-pre-stop.json"), project)
        if "toggle button Record, Value: 1" in current:
            click(STOP_POINT, receipt_dir / "logic-stop-action.json")
            stopped = check_layout(snapshot(receipt_dir / "logic-stopped.json"), project)
            if not recording(stopped, False):
                raise RuntimeError("Logic transport did not stop")
        elif not recording(current, False):
            raise RuntimeError("Unable to verify Logic transport state")
    if take is None:
        raise RuntimeError("No captured audio file")
    with AudioFile(str(take)) as stream:
        if stream.samplerate != SAMPLE_RATE or stream.num_channels != 2 or stream.frames < frames:
            raise RuntimeError("Unexpected recorded WAV format or incomplete duration")
        values = np.asarray(stream.read(stream.frames), dtype=np.float32)
    peak = float(np.max(np.abs(values)))
    if not np.isfinite(values).all() or peak >= .999 or peak < 1e-6:
        raise RuntimeError("Invalid, clipped, or silent output")
    (receipt_dir / "logic-take.json").write_text(json.dumps({
        "path": str(take),
        "sha256": sha256(take),
        "frames": values.shape[1],
        "sample_rate": SAMPLE_RATE,
        "channels": 2,
        "peak": peak,
        "side_rms": float(np.sqrt(np.mean(((values[0] - values[1]) * .5)**2))),
        "source_sha256": input_sha,
    }, indent=2) + "\n")
    return take


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("receipt_dir", type=Path)
    parser.add_argument("input_sha")
    parser.add_argument("frames", type=int)
    args = parser.parse_args()
    print(record(args.project, args.receipt_dir, args.input_sha, args.frames))


if __name__ == "__main__":
    main()
