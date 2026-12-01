"""Use the arrangement source-family labels in DSP analysis."""

from . import instrument_labels

__all__ = ["source_family", "source_name"]

SOURCE_FAMILIES = instrument_labels.source_families()
source_name = instrument_labels.source_name


def source_family(instrument: object) -> str | None:
    return instrument_labels.source_family(instrument, SOURCE_FAMILIES)
