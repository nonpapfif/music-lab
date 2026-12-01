"""Canonical identity of the recording timeline in a version 1 manifest."""

import hashlib
import json
from typing import Any


def timeline_hash(timeline: dict[str, Any]) -> str:
    payload = json.dumps(
        timeline, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
