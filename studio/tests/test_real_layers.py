"""Check real-song retention counting and the label-rename equality check."""

from copy import deepcopy

from arrangement.allocation import arrange
from arrangement.domain import Record
from research.arrangement_cover.real_layers import differing_rows, rename_source, retention
from tests.test_nonband_cover import live_profile, passage, phrase


def timed(source: Record) -> Record:
    source.update(
        steps_per_beat=4,
        timeline=[
            {
                "bar": 1,
                "start": 0.0,
                "end": 2.4,
                "cell_starts": [i * 0.15 for i in range(16)],
                "beats": [0.0, 0.6, 1.2, 1.8],
            }
        ],
    )
    return source


def row(name: str, cells: list[list[int]], holds: list[list[int]], status: str) -> Record:
    return {
        "phrase": name,
        "bar": 1,
        "role": "harmony",
        "base_role": "harmony",
        "status": status,
        "player": "Keys" if status == "assigned" else None,
        "instrument": "keys" if status == "assigned" else None,
        "source_instrument": name,
        "cells": cells,
        "continuations": holds,
    }


def test_counts_only_exact_source_pitches_attacked_on_the_staff() -> None:
    profile = live_profile("keys")
    profile["players"][0]["alternates"] = []
    empty: list[list[int]] = [[] for _ in range(14)]
    # Source: 60 attack, 60 held (not an attack), 64 attack.
    keys = phrase("keys", "keys", "harmony", [[60], [60], [64], *empty[:13]])
    keys["continuations"] = [[], [60], [], *empty[:13]]
    other = phrase("pad", "pad", "harmony", [[67], [], *empty])
    source = timed(passage(keys, other))
    rows = [
        # 64 is played an octave up (76), so only the 60 attack is retained.
        row("keys", [[60], [60], [76], *empty[:13]], [[], [60], [], *empty[:13]], "assigned"),
        row("pad", [[67], [], *empty], [[] for _ in range(16)], "player_busy"),
    ]
    lines = retention(source, profile, rows)
    assert lines["keys"]["source_attacks"] == 2
    assert lines["keys"]["retained_attacks"] == 1
    assert lines["keys"]["assigned_bars"] == 1
    assert lines["pad"]["source_attacks"] == 1
    assert lines["pad"]["retained_attacks"] == 0
    assert lines["pad"]["statuses"] == {"player_busy": 1}
    assert not lines["keys"]["has_cover_fields"]


def test_rename_changes_labels_and_ids_and_restores_to_an_equal_ledger() -> None:
    profile = live_profile("keys")
    profile["players"][0]["alternates"] = []
    notes = [[60, 64], [], [], [], [62], *([[]] * 11)]
    source = timed(passage(phrase("synth-1", "synth", "harmony", notes)))
    renamed, back = rename_source(source, {"synth": "synth-pad"})
    assert source["phrases"][0]["id"] == "synth-1"
    assert renamed["phrases"][0]["instrument"] == "synth-pad"
    assert back == {"synth-pad-1": "synth-1"}
    canonical = arrange(source, profile)
    # Allocator-independent: an ideal alias ledger differs only by the renamed strings.
    alias = deepcopy(canonical)
    alias[0].update(phrase="synth-pad-1", source_instrument="synth-pad")
    mapping = {**back, "synth-pad": "synth"}
    assert differing_rows(canonical, alias, mapping) == 0
    alias[0]["cover_sound"] = "soft pad"
    assert differing_rows(canonical, alias, mapping) == 1
    assert differing_rows(canonical, alias[:0], mapping) == 1


def test_alias_comparison_does_not_rename_the_setup() -> None:
    canonical = [{"phrase": "line", "source_instrument": "digital-piano", "instrument": "keys"}]
    alias = [{"phrase": "line", "source_instrument": "keys", "instrument": "keys"}]
    assert differing_rows(canonical, alias, {"keys": "digital-piano"}) == 0
    alias[0]["instrument"] = "synth"
    assert differing_rows(canonical, alias, {"keys": "digital-piano"}) == 1
