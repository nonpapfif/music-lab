"""Prepare one part's local note candidates for comparison."""

from __future__ import annotations


def select_notes(part: str, notes: list[dict], alternate: list[dict]) -> list[dict]:
    return [note for note in notes if note['end_seconds'] - note['start_seconds'] >= 0.05]
