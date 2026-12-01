"""Normalize instrument labels without changing their source layer IDs."""

from . import instrument_labels

SOURCE_FAMILIES = instrument_labels.source_families(include_guitar_roles=True)
source_name = instrument_labels.source_name


def source_family(instrument: object) -> str | None:
    return instrument_labels.source_family(instrument, SOURCE_FAMILIES)
