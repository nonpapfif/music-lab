"""Normalize instrument labels without changing their source layer IDs."""

import re

SOURCE_FAMILIES = {
    "piano": "keys",
    "keyboard": "keys",
    "keyboards": "keys",
    "electric piano": "keys",
    "electric guitar": "guitar",
    "acoustic guitar": "guitar",
    "guitars": "guitar",
    "lead guitar": "guitar",
    "rhythm guitar": "guitar",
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


def source_family(instrument: object) -> str | None:
    if not isinstance(instrument, str):
        return None
    name = re.sub(r" \d+$", "", source_name(instrument))
    return SOURCE_FAMILIES.get(name, name)
