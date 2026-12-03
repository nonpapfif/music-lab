"""Replay existing source evidence against a fresh timeline's key-window contract."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from acoustic.harmony_map import apply_harmony_map
from acoustic.transcription_instruments import source_family
from arrangement.allocation import parts
from arrangement.score.clock import ScoreClock
from arrangement.score.export import midi
from arrangement.score.markings import ScoreMarkings
from arrangement.score.notation import score_xml


def compare(source: dict[str, Any], manifest: dict[str, Any], review: Any) -> dict[str, Any]:
    timeline = manifest["timeline"]
    assert timeline["bars"] == source["timeline"]
    assert manifest["audio"]["sha256"] == source["mix_sha256"]
    expected_windows = [
        {k: section[k] for k in ("start_bar", "end_bar")} for section in source["sections"]
    ]
    assert timeline["key_sections"] == expected_windows
    candidate = copy.deepcopy(source)
    candidate["sections"] = timeline["sections"]
    candidate["key_sections"] = timeline["key_sections"]
    if review is None:
        apply_harmony_map(candidate, family_for=source_family)
    else:
        apply_harmony_map(candidate)
    assert candidate["local_key_candidates"] == source["local_key_candidates"]
    clock = ScoreClock.from_source(source, len(source["timeline"]))
    previous = ScoreMarkings(source, clock)
    current = ScoreMarkings(candidate, clock)
    assert current.key_changes == previous.key_changes
    result: dict[str, Any] = {
        "old_section_count": len(source["sections"]),
        "new_section_count": len(candidate["sections"]),
        "global_key": candidate["key_candidate"],
        "key_changes": current.key_changes,
        "local_key_candidates": candidate["local_key_candidates"],
    }
    if review is not None:
        decisions = review["decisions"]
        # Preserve the already published chord and arrangement decisions.
        candidate["ensemble_chord_candidates"] = source["ensemble_chord_candidates"]
        keys = []
        playback = []
        for item in (source, candidate):
            tracks = list(parts(item, review["profile"], decisions))
            xml = score_xml(item["title"], item["tempo"], tracks, decisions, item)
            keys.append(
                [
                    (measure.attrib["number"], key.findtext("fifths"), key.findtext("mode"))
                    for measure in ET.fromstring(xml).findall("part")[0].findall("measure")
                    for key in measure.findall("attributes/key")
                ]
            )
            playback.append(
                hashlib.sha256(midi(item["tempo"], tracks, decisions, item)).hexdigest()
            )
        assert keys[0] == keys[1]
        assert playback[0] == playback[1]
        result.update(score_keys=keys[1], playback_sha256=playback[1])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(
                json.loads(args.source.read_text()),
                json.loads(args.manifest.read_text()),
                json.loads(args.review.read_text()) if args.review else None,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
