"""Shared instrument labels with independent arrangement and transcription maps."""

import re


def source_families(*, include_guitar_roles: bool = False) -> dict[str, str]:
    guitar_roles = {"lead guitar": "guitar", "rhythm guitar": "guitar"}
    return {
        "piano": "keys",
        "keyboard": "keys",
        "keyboards": "keys",
        "electric piano": "keys",
        "electric guitar": "guitar",
        "acoustic guitar": "guitar",
        "guitars": "guitar",
        **(guitar_roles if include_guitar_roles else {}),
        "vocal harmony candidate": "vocals",
        "backing vocals": "vocals",
        "backing": "vocals",
        "percussion": "drums",
        "vocal": "vocals",
        "voice": "vocals",
        "lead vocals": "vocals",
        "bass guitar": "bass",
        "electric bass": "bass",
        "drum kit": "drums",
        "drum": "drums",
        "synthesizer": "synth",
        "synthesiser": "synth",
    }


def source_name(name: str) -> str:
    return " ".join(name.lower().replace("_", " ").replace("-", " ").split())


def source_family(instrument: object, families: dict[str, str]) -> str | None:
    if not isinstance(instrument, str):
        return None
    name = re.sub(r" \d+$", "", source_name(instrument))
    return families.get(name, name)
