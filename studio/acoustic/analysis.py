"""Public entry point for local audio analysis."""

from pathlib import Path
from typing import Any

from acoustic.analyzer import AudioAnalyzer


def analyze_audio(
    path: Path,
    output: Path,
    *,
    bpm: float | None = None,
    beats_per_bar: int = 4,
    steps_per_beat: int = 2,
    stems: dict[str, Path] | None = None,
    backend: str = "auto",
    first_downbeat: float | None = None,
    prepared_reference: dict[str, Any] | None = None,
    prepared_input: bool = False,
    tsumugi_bass: bool = False,
    synth_pitch_ranker: bool = False,
    guitar_palm_mute: bool = False,
    guitar_mix_provenance: dict[str, Any] | None = None,
    guitar_pull_off: bool = False,
    synth_pitch_combined: bool = False,
    tsumugi_guitar: bool = False,
    tsumugi_synth: bool | None = None,
    tsumugi_keys: bool = False,
    meter_map: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return AudioAnalyzer().analyze(
        path,
        output,
        bpm=bpm,
        beats_per_bar=beats_per_bar,
        steps_per_beat=steps_per_beat,
        stems=stems,
        backend=backend,
        first_downbeat=first_downbeat,
        prepared_reference=prepared_reference,
        prepared_input=prepared_input,
        tsumugi_bass=tsumugi_bass,
        synth_pitch_ranker=synth_pitch_ranker,
        guitar_palm_mute=guitar_palm_mute,
        guitar_mix_provenance=guitar_mix_provenance,
        guitar_pull_off=guitar_pull_off,
        synth_pitch_combined=synth_pitch_combined,
        tsumugi_guitar=tsumugi_guitar,
        tsumugi_synth=tsumugi_synth,
        tsumugi_keys=tsumugi_keys,
        meter_map=meter_map,
    )
