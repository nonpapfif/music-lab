"""Arrange bar-length phrases and export a concert-pitch score and MIDI guide."""

import argparse
import json
import struct
from pathlib import Path
from xml.etree import ElementTree as ET

PROGRAM = {"keys": 0, "guitar": 27}
PITCH = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def label(value):
    return isinstance(value, str) and bool(value.strip()) and all(
        char.isprintable() for char in value
    )


def records(document, field):
    items = document.get(field)
    if not isinstance(items, list) or not items:
        raise ValueError(f"{field} must be a nonempty list")
    seen = set()
    for item in items:
        if not isinstance(item, dict) or not label(item.get("id")):
            raise ValueError(f"Each entry in {field} needs a printable, nonempty id")
        if item["id"] in seen:
            raise ValueError(f"Duplicate {field} id: {item['id']}")
        seen.add(item["id"])
    return items


def validate(source, profile):
    if not isinstance(source, dict) or not isinstance(profile, dict):
        raise ValueError("Source and profile must each be a JSON object")
    if not label(source.get("title")) or not integer(source.get("tempo"), 4, 300):
        raise ValueError("Expected a printable title and an integer tempo from 4 to 300")
    if not label(profile.get("name")):
        raise ValueError("Expected a printable profile name")
    players = records(profile, "players")
    if len(players) > 9:
        raise ValueError("Expected at most nine players")
    for player in players:
        player_id = player["id"]
        limits = player.get("range")
        if not (isinstance(limits, list) and len(limits) == 2
                and all(integer(n, 12, 127) for n in limits) and limits[0] <= limits[1]):
            raise ValueError(f"{player_id}: expected an ascending pitch range within 12-127")
        roles = player.get("roles")
        if not isinstance(roles, list) or not roles or not all(label(role) for role in roles):
            raise ValueError(f"{player_id}: roles must be a nonempty list of names")
        if player.get("instrument") not in ("guitar", "keys"):
            raise ValueError(f"{player_id}: instrument must be guitar or keys")
        if not integer(player.get("polyphony"), 1, 116) or not integer(player.get("level"), 1, 5):
            raise ValueError(f"{player_id}: expected polyphony 1-116 and skill level 1-5")
    for phrase in records(source, "phrases"):
        phrase_id = phrase["id"]
        if type(phrase.get("bar")) is not int or phrase["bar"] < 1:
            raise ValueError(f"{phrase_id}: bar must be a positive integer")
        if not label(phrase.get("role")) or not integer(phrase.get("level"), 1, 5):
            raise ValueError(f"{phrase_id}: expected a role name and a skill level from 1 to 5")
        if type(phrase.get("required")) is not bool:
            raise ValueError(f"{phrase_id}: required must be true or false")
        if "cells" not in phrase:
            raise ValueError(f"{phrase_id}: cells must be provided, use null for missing evidence")
        cells = phrase["cells"]
        if cells is None:
            continue
        if not isinstance(cells, list) or len(cells) != 4:
            raise ValueError(f"{phrase_id}: expected four quarter-note cells")
        for cell in cells:
            if (not isinstance(cell, list) or not all(integer(n, 12, 127) for n in cell)
                    or len(set(cell)) != len(cell)):
                raise ValueError(f"{phrase_id}: each cell needs distinct integer pitches 12-127")


def eligible(phrase, player):
    low, high = player["range"]
    return (phrase["role"] in player["roles"] and phrase["level"] <= player["level"]
            and all(len(cell) <= player["polyphony"] and all(low <= n <= high for n in cell)
                    for cell in phrase["cells"]))


def arrange(source, profile):
    validate(source, profile)
    players = profile["players"]
    decisions = []
    for bar in sorted({p["bar"] for p in source["phrases"]}):
        phrases = [p for p in source["phrases"] if p["bar"] == bar]
        # One phrase occupies its player's whole bar. Keep the best assignment per used set.
        states = {frozenset(): ((0, 0), ())}
        for phrase in phrases:
            options = [i for i, player in enumerate(players)
                       if phrase["cells"] and any(phrase["cells"]) and eligible(phrase, player)]
            next_states = {}
            for used, (score, choices) in states.items():
                for i in [*options, None]:
                    if i in used:
                        continue
                    taken = used if i is None else used | {i}
                    value = (score[0] + int(i is not None and phrase["required"]),
                             score[1] + int(i is not None))
                    if taken not in next_states or value > next_states[taken][0]:
                        next_states[taken] = (value, (*choices, i))
            states = next_states
        _, choices = max(states.values(), key=lambda item: item[0])
        for phrase, i in zip(phrases, choices):
            cells = phrase["cells"]
            if cells is None:
                status = "missing_evidence"
            elif not any(cells):
                status = "source_rest"
            elif i is not None:
                status = "assigned"
            else:
                status = ("player_busy" if any(eligible(phrase, p) for p in players)
                          else "no_capable_player")
            decisions.append({"phrase": phrase["id"], "bar": bar, "role": phrase["role"],
                              "status": status,
                              "player": players[i]["id"] if i is not None else None,
                              "required": phrase["required"], "cells": cells})
    return decisions


def parts(source, profile, decisions):
    count = max(p["bar"] for p in source["phrases"])
    for player in profile["players"]:
        bars = [[[], [], [], []] for _ in range(count)]
        for row in decisions:
            if row["player"] == player["id"]:
                bars[row["bar"] - 1] = row["cells"]
        yield player, bars


def element(parent, tag, value):
    ET.SubElement(parent, tag).text = str(value)


def score_xml(title, tempo, tracks, decisions):
    markers = {}
    for row in decisions:
        if row["status"] == "missing_evidence":
            prefix = "Unverified required phrase" if row["required"] else "Unverified"
        elif row["required"] and row["status"] in ("no_capable_player", "player_busy"):
            prefix = "Required phrase omitted"
        else:
            continue
        markers.setdefault(row["bar"], []).append(f"{prefix}: {row['role']} ({row['phrase']})")
    root = ET.Element("score-partwise", version="4.0")
    element(ET.SubElement(root, "work"), "work-title", title)
    roster = ET.SubElement(root, "part-list")
    for index, (player, bars) in enumerate(tracks, 1):
        part_id = f"P{index}"
        entry = ET.SubElement(roster, "score-part", id=part_id)
        element(entry, "part-name", player["id"])
        part = ET.SubElement(root, "part", id=part_id)
        for number, bar in enumerate(bars, 1):
            measure = ET.SubElement(part, "measure", number=str(number))
            if number == 1:
                attrs = ET.SubElement(measure, "attributes")
                element(attrs, "divisions", 1)
                time = ET.SubElement(attrs, "time")
                element(time, "beats", 4)
                element(time, "beat-type", 4)
                clef = ET.SubElement(attrs, "clef")
                element(clef, "sign", "G")
                element(clef, "line", 2)
                ET.SubElement(measure, "sound", tempo=str(tempo))
            if index == 1:
                for marker in markers.get(number, []):
                    direction = ET.SubElement(measure, "direction", placement="above")
                    element(ET.SubElement(direction, "direction-type"), "words", marker)
            for cell in bar:
                for j, n in enumerate(cell or [None]):
                    note = ET.SubElement(measure, "note")
                    if j:
                        ET.SubElement(note, "chord")
                    if n is None:
                        ET.SubElement(note, "rest")
                    else:
                        pitch = ET.SubElement(note, "pitch")
                        name = PITCH[n % 12]
                        element(pitch, "step", name[0])
                        if len(name) == 2:
                            element(pitch, "alter", 1)
                        element(pitch, "octave", n // 12 - 1)
                    element(note, "duration", 1)
                    element(note, "type", "quarter")
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def vlq(number):
    digits = [number & 127]
    while number >> 7:
        number >>= 7
        digits.append(128 | (number & 127))
    return bytes(reversed(digits))


def midi(tempo, tracks):
    chunks = []
    for channel, (player, bars) in enumerate(tracks):
        name = player["id"].encode()
        data = bytearray(b"\x00\xff\x03" + vlq(len(name)) + name)
        if channel == 0:
            data.extend(b"\x00\xff\x51\x03" + round(60000000 / tempo).to_bytes(3, "big"))
        data.extend(bytes((0, 192 + channel, PROGRAM[player["instrument"]])))
        delay = 0
        for bar in bars:
            for cell in bar:
                for n in cell:
                    data.extend(vlq(delay) + bytes((144 + channel, n, 80)))
                    delay = 0
                delay += 96
                for n in cell:
                    data.extend(vlq(delay) + bytes((128 + channel, n, 0)))
                    delay = 0
        data.extend(vlq(delay) + b"\xff\x2f\x00")
        chunks.append(b"MTrk" + struct.pack(">I", len(data)) + data)
    return b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), 96) + b"".join(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "profile", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        source, profile = (json.loads(p.read_text()) for p in (args.source, args.profile))
        decisions = arrange(source, profile)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    tracks = list(parts(source, profile, decisions))
    score = score_xml(source["title"], source["tempo"], tracks, decisions)
    guide = midi(source["tempo"], tracks)
    report = {"source": source, "profile": profile, "decisions": decisions}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "score.musicxml").write_bytes(score)
    (args.output / "guide.mid").write_bytes(guide)
    (args.output / "review.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
