"""Public arrangement facade shared by the CLI and interactive application."""

import json
from pathlib import Path

from arrangement.allocation import arrange, parts
from arrangement.domain import Record
from arrangement.score.export import export, midi, score_xml

__all__ = ["arrange", "midi", "parts", "render_arrangement", "score_xml"]


def render_arrangement(source: Record, profile: Record, output: Path) -> Record:
    decisions = arrange(source, profile)
    tracks = list(parts(source, profile, decisions))
    report: Record = {"source": source, "profile": profile, "decisions": decisions}
    switching = any(player.get("alternates") for player in profile["players"])
    report["allocation"] = {
        "method": "whole-song binary optimization"
        if switching
        else "independent-bar dynamic programming",
        "status": "optimal for modeled constraints",
        "priorities": [
            "required phrase count",
            "source lead vocal retained on a vocal setup",
            "sum of covered weights (1 + importance)",
            "source instrument fit and simplification cost",
            "role continuity and primary instrument preference"
            if switching
            else "previous role owner preference",
        ],
        "switch_handling": "A different instrument requires the configured number of idle bars.",
    }
    if profile.get("cover_non_band"):
        report["allocation"]["status"] = "core optimized; additional sources reduced greedily"
        report["allocation"]["non_band_coverage"] = {
            "method": "reserve core band parts, then admit whole non-band note spans",
            "priority": "required phrases, moving lines, importance, note coverage, sound fit",
            "constraints": "one setup per player and bar; shared guitar/keyboard physical shape; "
            "single synth sound type; original core fingering and attacks retained",
        }
    if profile.get("share_keyboard_layers"):
        report["allocation"]["status"] = (
            "primary allocation optimized with advisory layer candidates; "
            "final cover, refit and layer admission are heuristic"
        )
    if any("arranged_voice" in row for row in decisions):
        assigned = [r for r in decisions if r["status"] == "assigned"]
        report["allocation"]["assigned_source_phrases"] = len({r["phrase"] for r in assigned})
        report["allocation"]["assigned_performer_phrases"] = len(assigned)
    output.mkdir(parents=True, exist_ok=True)
    report["practice_tracks"] = export(
        source, tracks, decisions, output, share_layers=profile.get("share_keyboard_layers", False)
    )
    (output / "review.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report
