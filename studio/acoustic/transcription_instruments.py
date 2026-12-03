"""Normalize instrument labels without changing their source layer IDs."""

from typing import Any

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


SW_FIXED_SHA256 = "100ecbba1c52129a573a665e2d5da785ad2f42fcb940d005079a7d82cac73ee6"


def sw_guitar_stems(bundle: dict[str, Any]) -> dict[str, str]:
    """Identify evaluated guitar outputs in a hash-verified separation manifest."""
    model = bundle.get("model", {})
    if (
        model.get("id") not in {"guitar-bsroformer", "bs-roformer-sw-fixed-installed"}
        or model.get("sha256") != SW_FIXED_SHA256
    ):
        return {}
    return {
        name: stem["sha256"]
        for name, stem in bundle["stems"].items()
        if source_family(name) == "guitar"
        and stem.get("model_output", "guitar") == "guitar"
        and stem.get("sha256")
        and stem["sha256"] != bundle.get("source_audio_sha256")
    }
