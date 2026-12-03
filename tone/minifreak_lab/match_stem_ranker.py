"""Apply the frozen separated-reference factory ranker, without fitting on a target."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ._file_hash import sha
from .match_features import Audio
from .match_stem_features import PAIR_COLUMNS

CONFIG = Path(__file__).with_name("separated_ranker_v1.json")
CONFIG_SHA = "1bddc219f224293da2fd928650aeb18a5cf4166055824d5f0c0efb347d76624d"
STEM_NAMES = frozenset(
    (
        "synth",
        "keys",
        "digital-piano",
        "piano",
        "organ",
        "bass",
        "brass",
        "strings",
        "bowed_strings",
        "bells",
    )
)


def load_weights() -> Audio:
    if sha(CONFIG) != CONFIG_SHA:
        raise ValueError("Frozen separated ranker configuration changed")
    config = json.loads(CONFIG.read_text())
    if config["columns"] != list(PAIR_COLUMNS):
        raise ValueError("Frozen separated ranker feature columns changed")
    return np.asarray(config["rank_weights"], dtype=float)


def rank_scores(pairs: Audio) -> Audio:
    """Score every eligible candidate together using the original query-local IQR scaling."""
    if pairs.ndim != 2 or pairs.shape[1] != len(PAIR_COLUMNS) or not len(pairs):
        raise ValueError("Expected one row of separated features per eligible candidate")
    if not np.isfinite(pairs).all():
        raise ValueError("Nonfinite separated ranking feature")
    center = np.median(pairs, axis=0, keepdims=True)
    scale = np.maximum(
        np.quantile(pairs, 0.75, axis=0, keepdims=True)
        - np.quantile(pairs, 0.25, axis=0, keepdims=True),
        0.03,
    )
    return np.asarray(np.clip((pairs - center) / scale, -12, 12) @ load_weights())


def candidate_label(metadata: Mapping[str, Any]) -> str:
    """Use only the candidate's installed factory metadata, never inferred query truth."""
    if "electric piano" in (metadata.get("comment") or "").casefold():
        return "ep"
    if "Plucked" in (metadata.get("subtype") or ""):
        return "pluck"
    labels = {
        "Bass": "bass",
        "Brass & Winds": "brass",
        "Electric Piano": "ep",
        "Keys": "keys",
        "Piano": "keys",
        "Lead": "lead",
        "Organ": "organ",
        "Pad": "pad",
        "Strings": "strings",
    }
    return labels.get(str(metadata.get("category")), "synth")


def stem_paths(stem_map: Path, synth: Path) -> dict[str, Path]:
    """Require exactly the ten outputs used during calibration, aligned by the caller."""
    value = json.loads(stem_map.read_text())
    if not isinstance(value, dict) or set(value) != STEM_NAMES - {"synth"}:
        raise ValueError("Stem map must contain the nine non-synth Mega53 output names")
    if any(not isinstance(path, str) or not path for path in value.values()):
        raise ValueError("Stem map paths must be nonempty strings")
    paths = {
        name: (stem_map.parent / Path(path).expanduser()).resolve() for name, path in value.items()
    }
    paths["synth"] = synth
    if len(set(paths.values())) != len(paths):
        raise ValueError("Stem map must use distinct WAV files")
    if any(path.suffix.lower() != ".wav" or not path.is_file() for path in paths.values()):
        raise ValueError("Every separated reference must be an existing WAV")
    return paths
