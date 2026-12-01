"""Look up official Quad Cortex devices and write reproduction settings."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import _qc_catalog

CATALOG_PATH = Path(
    os.environ.get(
        "TONEDESK_QC_CATALOG", str(Path(__file__).with_name("reference") / "qc-devices.json")
    )
).expanduser()
SETUP_TEXT = json.loads(Path(__file__).with_name("qc_setup.json").read_text())
CORTEX_LABELS = {
    "212 Zila Fatboy V30 '02": "212 Zila Fatboy V30 02 (M)",
    "212 CA Recto V30 ’98": "212 CA Recto V30 98 (M)",
}
OBSERVED_CONTROLS = {
    "Green 808": ("OVERDRIVE", "TONE", "LEVEL"),
    "Brit 2203": ("GAIN", "BASS", "MID", "TREBLE", "PRESENCE", "MASTER", "OUTPUT"),
    "CA Duo Ch3 Vintage": ("GAIN", "BASS", "MID", "TREBLE", "PRESENCE", "MASTER", "OUTPUT"),
}
CHAINS = _qc_catalog.CHAINS.copy()


def load_catalog() -> list[dict[str, Any]]:
    return _qc_catalog.load_catalog(CATALOG_PATH)


def add_native_chain(
    amp_index: int,
    controls: dict[str, float],
    title: str,
    room: str,
    echo: str,
    include_boost: bool,
) -> dict[str, Any]:
    return _qc_catalog.add_native_chain(
        amp_index,
        controls,
        title,
        room,
        echo,
        include_boost,
        chains=CHAINS,
        cortex_labels=CORTEX_LABELS,
        observed_controls=OBSERVED_CONTROLS,
        normalize_observed_controls=False,
    )


def describe_chain(path: Path, rows: list[dict[str, Any]]) -> None:
    _qc_catalog.describe_chain(
        path,
        rows,
        catalog=load_catalog(),
        setup_text=SETUP_TEXT,
        cortex_labels=CORTEX_LABELS,
        require_observed_mics=True,
    )
