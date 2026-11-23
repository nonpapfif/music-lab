"""Create a compact local listening and measurement sheet from the persisted numbers."""
import json
from pathlib import Path
from urllib.parse import quote

TEMPLATE = Path(__file__).with_name("result-template.txt")


def db(value):
    return f"{value:+.2f}" if isinstance(value, (int, float)) else "—"


def render_result(path, job):
    evidence_file = path / "evidence.json"
    if not evidence_file.is_file():
        return
    baseline = json.loads(evidence_file.read_text())
    block_rows = []
    for block, entry in baseline.get("ablations", {}).items():
        delta = entry.get("raw_delta") or {}
        pair = entry.get("audio") or {}
        links = " / ".join(f"[{key}]({quote(url)})" for key, url in pair.items() if url)
        block_rows.append("| " + " | ".join((block, db(delta.get("other_minus_base_active_rms_db")),
                          db(delta.get("other_minus_base_crest_db")),
                          db(delta.get("other_minus_base_high_low_ratio_db")), links or "—")) + " |")
    k_file = path / "knobs/evidence.json"
    controls = json.loads(k_file.read_text()).get("controls", {}) if k_file.exists() else {}
    knob_rows = []
    for item in controls.values():
        for direction in item.get("directions", {}).values():
            design = direction.get("design", {})
            if "readback" not in design:
                continue
            hold = direction.get("holdouts", {})
            levels = [db((rec.get("feature_changes_db") or {}).get("active_rms_dbfs"))
                      for rec in (design,hold.get("P1",{}),hold.get("P5",{}))]
            values = f"{item['stock_value']} → {design['readback']}"
            knob_rows.append("| " + " | ".join((item["control"].split("@")[-1], values, *levels)) + " |")
    text = TEMPLATE.read_text().format(**job, blocks="\n".join(block_rows), knobs="\n".join(knob_rows))
    (path / "Results.md").write_text(text)
