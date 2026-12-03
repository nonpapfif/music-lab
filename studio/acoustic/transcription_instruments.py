"""Normalize instrument labels without changing their source layer IDs."""

from collections.abc import Iterable

from . import instrument_labels

SOURCE_FAMILIES = {
    **instrument_labels.source_families(include_guitar_roles=True),
    "digital piano": "keys",
    "organ": "keys",
    "harpsichord": "keys",
    "synth lead": "synth",
    "synth pad": "synth",
    "bowed strings": "strings",
    "wind": "woodwind",
}
source_name = instrument_labels.source_name


def source_family(instrument: object) -> str | None:
    return instrument_labels.source_family(instrument, SOURCE_FAMILIES)


def has_guitar_mix_context(stems: Iterable[str]) -> bool:
    return any(
        source_family(stem) in {"keys", "synth", "bass", "vocals", "drums", "other"}
        for stem in stems
    )
