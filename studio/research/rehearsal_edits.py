"""Explicit evidence-based edits for a new rehearsal variant, not source predictions."""

from copy import deepcopy

from arrangement.domain import Record


def dedicated_guitar_profile(profile: Record, player_id: str, roles: list[str]) -> Record:
    """Reserve the named player for selected guitar roles rather than alternate keys."""
    edited = deepcopy(profile)
    player = next((p for p in edited["players"] if p["id"] == player_id), None)
    if player is None or player["instrument"] != "guitar":
        raise ValueError("The named player must have a primary guitar setup")
    if not roles or not set(roles) <= set(player["roles"]):
        raise ValueError("Select supported guitar roles")
    player.pop("alternates", None)
    player["roles"] = list(roles)
    edited["name"] = f"{profile['name']} — dedicated guitar ({', '.join(roles)})"
    return edited


def corrected_sections(sections: list[Record], edits: list[Record]) -> list[Record]:
    """Change labels at explicit prepared-clock anchors while retaining model evidence.

    The original label, prepared boundaries and evidence reference prevent the
    correction from silently targeting another recording or a shifted grid.
    """
    result = deepcopy(sections)
    for edit in edits:
        matches = [section for section in result if section["start_bar"] == edit["start_bar"]]
        if len(matches) != 1:
            raise ValueError("Section correction does not identify exactly one start bar")
        section = matches[0]
        if (
            section["name"] != edit["original_name"]
            or section["end_bar"] != edit["end_bar"]
            or abs(section["start"] - edit["start"]) > 1e-6
            or abs(section["end"] - edit["end"]) > 1e-6
        ):
            raise ValueError("Section label or prepared-clock boundaries changed")
        section["name"] = edit["name"]
        section["label_correction"] = {
            "original_name": edit["original_name"],
            "evidence": edit["evidence"],
            "status": "documented entry candidate; section extent not listening-verified",
        }
    return result
