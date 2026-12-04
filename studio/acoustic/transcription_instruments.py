"""Normalize instrument labels without changing their source layer IDs."""

import hashlib
import json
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
HARMONY_SOURCE_FAMILIES = frozenset(
    {"bass", "keys", "piano", "synth", "guitar", "other", "strings", "brass", "woodwind"}
)
source_name = instrument_labels.source_name


def source_family(instrument: object) -> str | None:
    return instrument_labels.source_family(instrument, SOURCE_FAMILIES)


def validate_transcription_choices(
    *,
    tsumugi_synth: bool | None = None,
    synth_pitch_ranker: bool | None = None,
    synth_pitch_combined: bool | None = None,
    tsumugi_guitar: bool | None = None,
    guitar_palm_mute: bool | None = None,
    guitar_pull_off: bool | None = None,
) -> None:
    if (
        sum(bool(choice) for choice in (tsumugi_synth, synth_pitch_ranker, synth_pitch_combined))
        > 1
    ):
        raise ValueError(
            "Choose one synth pitch decoder: --tsumugi-synth, --synth-pitch-ranker or "
            "--synth-pitch-combined; disable the prior selection explicitly"
        )
    if tsumugi_guitar and (guitar_palm_mute or guitar_pull_off):
        raise ValueError(
            "Tsumugi guitar cannot be combined with --guitar-palm-mute or --guitar-pull-off; "
            "these cues require Basic Pitch guitar notes; disable the prior selection explicitly"
        )


SW_FIXED_SHA256 = "100ecbba1c52129a573a665e2d5da785ad2f42fcb940d005079a7d82cac73ee6"
SW_FIXED_FUNCTIONAL_SHA256 = "0a455ecddf7eceb1181a4cb6832bd1c1c66dbb34c6ebb4b68b46a850bebb629e"
SW_FIXED_ID = "bs-roformer-sw-fixed-installed"


def _verified_sw(model: dict[str, Any]) -> bool:
    if model.get("id") not in {"guitar-bsroformer", SW_FIXED_ID}:
        return False
    if model.get("runner", "msst") != "msst":
        return False
    digest = model.get("sha256")
    if digest == SW_FIXED_SHA256:
        # Historical native receipt for the evaluated installation.
        return True
    if not isinstance(digest, str) or len(digest) != 64:
        return False
    # Native receipts still bind resolved settings (including the installation
    # paths). Match that receipt to the local registry, then independently
    # verify the path-neutral settings and asset content against the benchmark.
    from stem_separation.registry import PACKAGED_REGISTRY, read_models
    from stem_separation.runtime import assets_root
    from stem_separation.separation_model_worker import (
        model_asset_hashes,
        model_functional_sha256,
        model_identity_sha256,
    )

    try:
        settings = next(m for m in read_models(PACKAGED_REGISTRY) if m["id"] == SW_FIXED_ID)
        assets = model_asset_hashes(settings)
        return (
            model_identity_sha256(settings, assets) == digest
            and model_functional_sha256(settings, assets, assets_root())
            == SW_FIXED_FUNCTIONAL_SHA256
        )
    except (OSError, ValueError, StopIteration):
        return False


def _ensemble_sw_guitar(model: dict[str, Any]) -> bool:
    if (
        model.get("id") != "live-video-ensemble"
        or model.get("runner") != "local-ensemble"
        or model.get("profile") != "live-video-ensemble"
        or type(model.get("version")) is not int
        or model["version"] != 1
    ):
        return False
    components, routes = model.get("components"), model.get("routes")
    if (
        not isinstance(components, dict)
        or not isinstance(routes, dict)
        or routes.get("guitar") != "sw"
    ):
        return False
    component = components.get(SW_FIXED_ID)
    if (
        not isinstance(component, dict)
        or component.get("id") != SW_FIXED_ID
        or component.get("runner") != "msst"
    ):
        return False
    identity = {key: model[key] for key in ("profile", "version", "components", "routes")}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return digest == model.get("sha256") and _verified_sw(component)


def sw_guitar_stems(bundle: dict[str, Any]) -> dict[str, str]:
    """Identify evaluated guitar outputs in a hash-verified separation manifest."""
    model = bundle.get("model", {})
    ensemble = model.get("id") == "live-video-ensemble"
    if not (_ensemble_sw_guitar(model) if ensemble else _verified_sw(model)):
        return {}
    return {
        name: stem["sha256"]
        for name, stem in bundle["stems"].items()
        if source_family(name) == "guitar"
        and stem.get("model_output", None if ensemble else "guitar") == "guitar"
        and stem.get("sha256")
        and stem["sha256"] != bundle.get("source_audio_sha256")
    }
