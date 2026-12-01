"""Format the current batch state for an offline local reader."""
import collections
from pathlib import Path
from urllib.parse import quote

import json

PHASES = json.loads(Path(__file__).with_name('phase-labels.json').read_text())
TEMPLATE = Path(__file__).with_name("status-template.txt")


def render(queue, receipts, info):
    groups = collections.Counter(j["family"] for j in queue)
    counts = collections.Counter((r["plugin"], r["status"]) for r in receipts.values())
    rows = []
    for family, total in groups.items():
        plugin = f"Archetype {family} X"
        good = counts[plugin, "complete"]
        partial = counts[plugin, "partial"]
        bad = counts[plugin, "failed"] + counts[plugin, "unavailable"]
        rows.append(f"| {family} | {total} | {good} | {partial} | {bad} | {total-good-partial-bad} |")
    items = []
    for r in sorted(receipts.values(), key=lambda r: r["id"])[-12:][::-1]:
        where = Path(r["output"]) / "Results.md" if "output" in r else None
        result = r["status"]
        if where and where.exists():
            result = f"[{result}]({quote(str(where))})"
        items.append(f"- {r['id']} · {r['name']} ({r['plugin']}) · {result}")
    job = info.get("current")
    current = f"{job['id']} · {job['artist']} · {job['name']}" if job else ""
    return TEMPLATE.read_text().format(
        updated=info["updated"], phase=PHASES.get(info["phase"],info["phase"]),
        total=len(queue), recorded=len(receipts), current=current, rows="\n".join(rows),
        latest="\n".join(items) or "—",
    )
