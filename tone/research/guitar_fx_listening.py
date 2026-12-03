"""Score a blind agy response against the same fixed guitar render references."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from guitar_fx import predict, rules

FIELDS = ("gain", "drive", "compression", "modulation", "delay", "reverb", "wah", "pitch")
SAMPLE = (0, 1, 2, 5)


def score(root: Path) -> None:
    log = root/"logs/agy-listening.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines() if line.startswith("{")]
    steps = [e["step_update"] for e in events if e.get("event") == "step_update"]
    tools = [s for s in steps if s.get("step_type") == "tool" and s.get("state") == "DONE"]
    paths = {str(root/"robustness"/f"reference-{i}.wav") for i in SAMPLE}
    if any(s["tool_name"] != "read_file" for s in tools):
        raise ValueError("Unexpected listening tool")
    read_paths = {s["tool_info"]["parameters"]["Path"] for s in tools}
    if read_paths != paths:
        raise ValueError(f"Unexpected audio paths: {read_paths}")
    result = next(e["result"] for e in events if e.get("event") == "result")
    if result["status"] != "SUCCESS":
        raise ValueError("Listening call did not complete")
    match = re.search(r"```json\s*(.*?)```", result["response"], re.S)
    if not match:
        raise ValueError("Could not find JSON response")
    responses = [json.loads(line) for line in match.group(1).splitlines() if line.strip()]
    by_id = {r["id"]: r for r in responses}
    if set(by_id) != set(SAMPLE):
        raise ValueError("Unexpected listening sample")
    rows = json.loads((root/"robustness/manifest.json").read_text())
    model = json.loads((root/"guitar_fx_model.json").read_text())
    items: list[dict[str, Any]] = []
    for i in SAMPLE:
        r = rows[i]
        trained, _ = predict(r["features"], model, r["measurements"])
        items.append({"id": i, "source": r["id"], "truth": r["truth"], "agy": by_id[i],
                      "trained": trained, "rules": rules(r["measurements"])})
    scores = {}
    for method in ("agy", "rules", "trained"):
        by_field = {key: sum(row[method][key] == row["truth"][key] for row in items)/len(items)
                    for key in FIELDS}
        scores[method] = {"accuracy": sum(by_field.values())/len(FIELDS), "fields": by_field,
                          "per_clip": {row["id"]: sum(row[method][key] == row["truth"][key]
                                       for key in FIELDS)/len(FIELDS) for row in items}}
    (root/"agy_scores.json").write_text(json.dumps({
        "tool_names": sorted({s["tool_name"] for s in tools}), "read_paths": sorted(read_paths),
        "scores": scores, "items": items,
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    score(args.root)
