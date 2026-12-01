"""Translate bounded numeric edits into real VST output through two anonymous pipes."""

import base64
import fcntl
import json
import math
import os
import sys
from pathlib import Path

SOURCES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCES / "shared"))

from core import (Preset, current_init, digest, load_midi, raw_plugin, render, wrap_vstpreset)
from raw_state import decode_state, encode_state
from embedding import extract
from schema import KEYS, domains

F_GETPATH = 50


def check_vendor_descriptors():
    protected = []
    for fd in range(3, 512):
        try:
            path = os.fsdecode(fcntl.fcntl(fd, F_GETPATH, bytes(1024)).split(b"\0")[0])
        except OSError:
            continue
        if any(part in path for part in (
            "/Presets/", "/HardwarePresets/", "/Backup/", "/MiniFreak V/tmp/",
        )):
            if Path(path).name not in {"db.db3", "db.db3-wal", "db.db3-shm"}:
                raise RuntimeError("VST retained an unexpected preset descriptor")
            protected.append(fd)
    return len(protected)


def patch(plugin, base, selections, vector):
    if not isinstance(vector, list) or len(vector) != len(KEYS):
        raise ValueError("Wrong number of controls")
    edits = {}
    for key, value in zip(KEYS, vector, strict=True):
        if type(value) not in (float, int) or not 0 <= value <= 1:
            raise ValueError("Invalid normalized control")
        if key in selections and not any(
            math.isclose(value, item[1], abs_tol=2e-6) for item in selections[key]
        ):
            raise ValueError("Invalid discrete control")
        edits[key] = value
    expected = base.change(edits, name="Reconstruction")
    plugin.raw_state = encode_state(expected.data)
    return expected, edits


def deny_probe(paths):
    for path in paths:
        try:
            Path(path).read_bytes()
        except PermissionError:
            continue
        raise RuntimeError("A protected vendor data probe was accessible")


def main():
    public_midi, request_fd, reply_fd = sys.argv[1:]
    plugin = raw_plugin()
    base = current_init(plugin)
    template = bytes(plugin.preset_data)
    if decode_state(plugin.raw_state) != base.data:
        raise RuntimeError("VST3 raw state did not match the vetted Init")
    selections = domains()
    catalog_descriptors = check_vendor_descriptors()
    deny_probe((
        "/Library/Arturia/MiniFreak V/tmp/lastpresetc.pref",
        "/Library/Arturia/Presets/MiniFreak V/Factory/Factory/Default",
        "/System/Volumes/Data/Library/Arturia/Presets/MiniFreak V/Factory/Factory/Default",
    ))
    midi = load_midi(Path(public_midi))
    smoke = extract(render(plugin, midi))
    if smoke is None:
        raise RuntimeError("Vetted Init was silent in the isolated render process")
    raw_values = {key: base.values[key] for key in KEYS}
    for key, choices in selections.items():
        raw_values[key] = min(choices, key=lambda item: abs(item[1] - raw_values[key]))[1]
    with (
        os.fdopen(int(request_fd), "rb") as incoming,
        os.fdopen(int(reply_fd), "wb", buffering=256 * 1024) as outgoing,
    ):
        def reply(value):
            outgoing.write(json.dumps(value, allow_nan=False, separators=(",", ":")).encode() + b"\n")
            outgoing.flush()

        reply({"ready": True, "domain": selections, "baseline": list(raw_values.values()),
               "init_feature_sha256": digest(smoke.tobytes()), "vendor_probes_denied": 3,
               "catalog_descriptors_in_trusted_broker": catalog_descriptors})
        while line := incoming.readline(65537):
            if len(line) > 65536:
                raise ValueError("A render request exceeded the protocol bound")
            action, vector = json.loads(line)
            if action == "quit":
                break
            expected, edits = patch(plugin, base, selections, vector)
            if action == "measure":
                features = extract(render(plugin, midi))
                if features is None:
                    reply(None)
                else:
                    reply(base64.b64encode(features.tobytes()).decode())
            elif action == "seal":
                current = Preset.parse(decode_state(plugin.raw_state))
                if current.name != "Reconstruction" or any(
                    not math.isclose(current.values.get(key, -10), value, abs_tol=2e-4)
                    for key, value in edits.items()
                ):
                    raise RuntimeError("VST state readback did not match the final candidate")
                reply(base64.b64encode(wrap_vstpreset(expected.data, template)).decode())
            else:
                raise ValueError("Unknown render action")


if __name__ == "__main__":
    main()
