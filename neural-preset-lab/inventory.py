"""Preserve readable installed settings for every queued preset, even unavailable AUs."""
import hashlib
import json
import sys
from pathlib import Path
from io import BytesIO

base = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural_preset import Node


def node_data(node):
    def decode(value):
        if value.startswith(b"\x05") and value.endswith(b"\x00"):
            return value[1:-1].decode()
        return {"raw_hex": value.hex()}

    return {"node": node.tag, "fields": {k: decode(v) for k, v in node.attrs.items()},
            "children": [node_data(c) for c in node.children]}


out = base / "preset-settings"
out.mkdir(exist_ok=True)
for job in json.loads((base / "queue.json").read_text()):
    raw = Path(job["preset"]).read_bytes()
    stream = BytesIO(raw)
    node = Node.read(stream)
    if node.encode() != raw or stream.read():
        raise ValueError(job["preset"])
    if hashlib.sha256(raw).hexdigest() != job["preset_sha256"]:
        raise ValueError(job["id"])
    (out / (job["id"] + ".json")).write_text(json.dumps(node_data(node), ensure_ascii=False))
