"""Match an aligned reference WAV with editable MiniFreak V presets."""

import argparse
import fcntl
import json
import math
import random
import secrets
import shutil
import time
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from itertools import combinations, zip_longest
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory
from typing import Any, Literal
from zipfile import BadZipFile

import numpy as np

from .__main__ import output_directory, write_json
from ._file_hash import sha
from .match_features import CLIP_PEAK, WEIGHTS, Audio, PhraseFeatures, distance, measure, read_wav
from .match_midi import read_midi
from .match_refine import refine
from .match_render import (
    MiniFreakRenderer,
    OscillatorEngine,
    OscillatorSlot,
    PatchInspection,
    RawParameter,
    RenderConfig,
    SilentRenderError,
    write_raw_wav,
)
from .match_search_features import (
    FACTORY_RANKING_METHOD,
    FACTORY_RANKING_WEIGHTS,
    factory_ranking_score,
)
from .match_stem_features import PAIR_COLUMNS, measure_references, measure_stem, paired_components
from .match_stem_ranker import CONFIG_SHA, candidate_label, rank_scores, stem_paths
from .presets import LIBRARY, catalog, digest, resolve_preset

CACHE_FORMAT = "minifreak-lab.match-render.v2"
REPORT_FORMAT = "minifreak-lab.match.v2"
FACTORY_COUNT = 48
SHORTLIST_COUNT = 3
ADAPTIVE_TRIAL_COUNT = 72
PRE_SAVE_REPEAT_COUNT = 4
RELOAD_COUNT = 5
RELOAD_DISTANCE_GAP_FLOOR = 0.005
RELOAD_DISTANCE_GAP_FACTOR = 0.5
RELOAD_RMS_DB_FLOOR = 0.1
RELOAD_RMS_DB_SHIFT_FACTOR = 3.0
RELOAD_RMS_DB_GAP_FACTOR = 1.25
TUNING_RADII = {
    "Vcf_Cutoff": 0.25,
    "Env_Attack": 0.20,
    "Env_Release": 0.24,
    "Vcf_Resonance": 0.20,
    "Env_Decay": 0.20,
    "Env_Sustain": 0.24,
}
FX_RADIUS = 0.24
SCORE_MARGIN = 0.0001
MIN_OSCILLATOR_LEVEL = 0.02
SearchMode = Literal["full", "filter", "adaptive"]
FactoryRanking = Literal["baseline", "shared", "separated"]


@dataclass(frozen=True)
class CachedRender:
    key: str
    wav: Path
    preset: Path
    settings: dict[str, float]
    cache_hit: bool
    seconds: float


class RenderCache:
    def __init__(
        self,
        root: Path,
        renderer: MiniFreakRenderer,
        config: RenderConfig,
        midi_sha256: str,
    ) -> None:
        self.root = root.expanduser().resolve()
        if self.root.is_relative_to(Path("/Library/Arturia")):
            raise ValueError("Cache must be outside the Arturia installation")
        self.root.mkdir(parents=True, exist_ok=True)
        self.renderer = renderer
        modules = ("match_render.py", "match_midi.py", "audio.py", "presets.py", "_preset_codec.py")
        self.inputs = {
            "format": CACHE_FORMAT,
            "midi_sha256": midi_sha256,
            "plugin": renderer.plugin_identity,
            "render_config": asdict(config),
            "render_implementation": {
                module: sha(Path(__file__).with_name(module)) for module in modules
            },
        }
        self.hits = 0
        self.render_count = 0
        self.render_seconds = 0.0

    def render(self, source: Path, edits: Mapping[str, float]) -> CachedRender:
        inputs = {**self.inputs, "preset_sha256": sha(source), "edits": dict(edits)}
        key = digest(json.dumps(inputs, sort_keys=True, allow_nan=False).encode())
        entry = self.root / key[:2] / key
        entry.mkdir(parents=True, exist_ok=True)
        wav = entry / "raw.wav"
        preset = entry / "rendered.vstpreset"
        manifest = entry / "entry.json"
        with (entry / ".lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                saved = json.loads(manifest.read_text(encoding="utf-8"))
                settings = saved["settings"]
                if (
                    saved["inputs"] == inputs
                    and saved["wav_sha256"] == sha(wav)
                    and saved["preset_sha256"] == sha(preset)
                    and isinstance(settings, dict)
                    and settings
                    and all(
                        isinstance(value, float) and math.isfinite(value)
                        for value in settings.values()
                    )
                ):
                    self.hits += 1
                    return CachedRender(key, wav, preset, settings, True, 0.0)
            except (OSError, ValueError, KeyError, TypeError):
                pass
            started = time.monotonic()
            self.render_count += 1
            try:
                result = self.renderer.render_candidate(source, edits=edits)
            finally:
                elapsed = time.monotonic() - started
                self.render_seconds += elapsed
            with TemporaryDirectory(prefix=".write-", dir=entry) as temporary:
                staging = Path(temporary)
                temp_wav, temp_preset = staging / wav.name, staging / preset.name
                write_raw_wav(temp_wav, result.audio, result.sample_rate)
                temp_preset.write_bytes(result.preset_state)
                record = {
                    "inputs": inputs,
                    "wav_sha256": sha(temp_wav),
                    "preset_sha256": sha(temp_preset),
                    "settings": result.raw_readback,
                    "render_seconds": elapsed,
                }
                write_json(staging / manifest.name, record)
                temp_wav.replace(wav)
                temp_preset.replace(preset)
                (staging / manifest.name).replace(manifest)
            return CachedRender(key, wav, preset, result.raw_readback, False, elapsed)


@dataclass(frozen=True)
class Candidate:
    artifacts: CachedRender
    features: PhraseFeatures
    score: dict[str, Any]

    def record(self) -> dict[str, Any]:
        return {
            "cache_key": self.artifacts.key,
            "cache_hit": self.artifacts.cache_hit,
            "render_seconds": self.artifacts.seconds,
            "audio": self.features.summary(),
            **self.score,
        }


@dataclass
class SearchTrials:
    cache: RenderCache
    baseline: Candidate
    reference: PhraseFeatures
    limit: int
    trials: list[dict[str, Any]] = field(default_factory=list)
    seen: set[tuple[tuple[str, float], ...]] = field(default_factory=lambda: {()})
    best_edits: dict[str, float] = field(default_factory=dict)
    best: Candidate = field(init=False)

    def __post_init__(self) -> None:
        self.best = self.baseline

    def run(
        self,
        edits: dict[str, float],
        *,
        anchor: Candidate | None = None,
        consider: bool = True,
        **description: Any,
    ) -> Candidate | None:
        signature = tuple(sorted(edits.items()))
        if len(self.trials) >= self.limit or signature in self.seen:
            return None
        self.seen.add(signature)
        trial: dict[str, Any] = {**description, "edits": edits}
        self.trials.append(trial)
        try:
            candidate = _evaluate(self.cache, self.baseline.artifacts.preset, edits, self.reference)
        except SilentRenderError:
            trial.update(status="silence", outcome="unusable")
            return None
        except (OSError, RuntimeError, ValueError) as exc:
            trial.update(error=str(exc), outcome="failed")
            return None
        trial.update(candidate.record())
        score = candidate.score["score"]
        if score is None:
            trial["outcome"] = "unusable"
            return candidate
        if anchor is not None:
            change = distance(anchor.features, candidate.features)["score"]
            trial["distance_from_anchor"] = change
            if change <= 1e-7:
                stable_level = math.isclose(
                    anchor.features.rms, candidate.features.rms, rel_tol=1e-5, abs_tol=1e-9
                )
                trial["outcome"] = "no_measurable_change" if stable_level else "level_only"
                return None
        trial["outcome"] = "scored"
        if consider and score + SCORE_MARGIN < self.best.score["score"]:
            self.best, self.best_edits = candidate, edits
        return candidate


def _align(audio: Audio, frames: int) -> Audio:
    if audio.shape[1] == frames - 1:
        return np.pad(audio, ((0, 0), (0, 1)))
    if audio.shape[1] < frames:
        raise ValueError(f"Audio has {audio.shape[1]} frames but the comparison requires {frames}")
    return audio[:, :frames]


def _factory_candidates(values: Sequence[str], list_path: Path | None) -> list[Path]:
    if list_path is not None:
        selected = json.loads(list_path.read_text(encoding="utf-8"))
        if (
            not isinstance(selected, list)
            or not selected
            or any(not isinstance(value, str) or not value.strip() for value in selected)
        ):
            raise ValueError("Factory list must be a nonempty JSON array of preset names or paths")
        paths = []
        for value in selected:
            relative = list_path.parent / value
            paths.append(relative.resolve() if relative.is_file() else resolve_preset(value))
        return list(dict.fromkeys(paths))
    if values:
        return list(dict.fromkeys(resolve_preset(value) for value in values))
    groups: dict[str, list[Path]] = defaultdict(list)
    for row in catalog():
        path = Path(row["file_path"])
        if path.is_relative_to(LIBRARY / "Factory") and path.is_file():
            groups[row["category"] or "Uncategorized"].append(path)
    # Spread each category's selections across the sorted catalog before taking the next pass.
    generator = random.Random(0)
    for paths in groups.values():
        generator.shuffle(paths)
    selected_paths = []
    for index in range(max(map(len, groups.values()), default=0)):
        for category in sorted(groups):
            if index < len(groups[category]):
                selected_paths.append(groups[category][index])
                if len(selected_paths) == FACTORY_COUNT:
                    return selected_paths
    return selected_paths


def _evaluate(
    cache: RenderCache,
    source: Path,
    edits: Mapping[str, float],
    reference: PhraseFeatures,
) -> Candidate:
    rendered = cache.render(source, edits)
    audio, rate = read_wav(rendered.wav)
    phrase = cache.renderer.midi_info
    if phrase is None:
        raise RuntimeError("MIDI performance was not loaded")
    if abs(audio.shape[1] - reference.frame_count) > 1:
        raise RuntimeError("Render did not match the comparison timeline")
    features = measure(_align(audio, reference.frame_count), rate, phrase.note_spans)
    score = (
        distance(reference, features)
        if features.status == "ok" and features.peak < CLIP_PEAK
        else {"score": None}
    )
    return Candidate(rendered, features, score)


def _spread_engines(
    slot: OscillatorSlot, factory: Sequence[PatchInspection]
) -> list[tuple[OscillatorEngine, int | None]]:
    available = {engine.label: engine for engine in slot.engines if engine.id != slot.engine.id}
    ranked: dict[str, int] = {}
    for rank, patch in enumerate(factory, 1):
        for found in patch.oscillators:
            if found.slot == slot.slot and found.path_active and found.engine.label in available:
                ranked.setdefault(found.engine.label, rank)

    positions = {label: engine.id for label, engine in available.items()}
    remaining = set(available) - ranked.keys()
    anchors = [slot.engine.id, *(positions[label] for label in ranked)]
    distributed = []
    while remaining:
        # Sample across the installed enum; proximity does not imply audio similarity.
        label = max(
            remaining,
            key=lambda key: (
                min(abs(positions[key] - anchor) for anchor in anchors),
                -positions[key],
            ),
        )
        distributed.append(label)
        anchors.append(positions[label])
        remaining.remove(label)
    return [
        (available[label], ranked.get(label))
        for pair in zip_longest(ranked, distributed)
        for label in pair
        if label is not None
    ]


def _oscillator_edits(
    inspection: PatchInspection, anchor: Mapping[str, float], updates: Mapping[str, float]
) -> dict[str, float]:
    return {
        key: value
        for key, value in {**anchor, **updates}.items()
        if not math.isclose(inspection.raw_values[key], value, abs_tol=0.0002)
    }


def _search_oscillators(
    search: SearchTrials,
    inspection: PatchInspection,
    factory: Sequence[PatchInspection],
    limit: int,
) -> dict[str, Any]:
    slots = inspection.oscillators
    available = {slot.slot: _spread_engines(slot, factory) for slot in slots}
    engine_queue = deque(
        (slot, engine, rank)
        for row in zip_longest(*(available[slot.slot] for slot in slots))
        for slot, option in zip(slots, row, strict=True)
        if option is not None
        for engine, rank in (option,)
    )
    budget = limit - len(search.trials)
    engine_budget = max(0, budget - max(6, budget // 4))
    strongest: dict[int, tuple[float, dict[str, float]]] = {}

    def try_engines(count: int) -> None:
        for _ in range(min(count, len(engine_queue))):
            if len(search.trials) >= limit:
                break
            slot, engine, rank = engine_queue.popleft()
            updates = {slot.type_key: engine.value}
            if not slot.path_active or slot.level.value < MIN_OSCILLATOR_LEVEL:
                updates[slot.level.name] = 0.45
            if engine.role == "processor" and slots[0].level.value < MIN_OSCILLATOR_LEVEL:
                updates[slots[0].level.name] = 0.45
            edits = _oscillator_edits(inspection, {}, updates)
            measured = search.run(
                edits,
                anchor=search.baseline,
                kind="oscillator_engine",
                slot=slot.slot,
                engine=engine.label,
                factory_rank=rank,
            )
            if measured is not None:
                score = measured.score["score"]
                if score is not None and (
                    slot.slot not in strongest or score < strongest[slot.slot][0]
                ):
                    strongest[slot.slot] = (score, edits)

    def try_control(
        slot: OscillatorSlot,
        control: str,
        step: float,
        anchor: dict[str, float],
        anchor_candidate: Candidate,
    ) -> None:
        if len(search.trials) >= limit:
            return
        parameter = {"level": slot.level, "coarse": slot.coarse, "fine": slot.fine}[control]
        current = anchor.get(parameter.name, parameter.value)
        if control == "coarse":
            semitones = min(slot.coarse_values, key=lambda item: abs(item[1] - current))[0]
            semitones_by_raw = dict(slot.coarse_values)
            offered = min(semitones_by_raw, key=lambda value: abs(value - semitones - step))
            value = semitones_by_raw[offered]
        elif control == "fine" and slot.fine_values:
            value = min(slot.fine_values, key=lambda item: abs(item[1] - current - step))[1]
        elif control == "level" and current < MIN_OSCILLATOR_LEVEL:
            value = 0.45
        else:
            value = round(min(parameter.maximum, max(parameter.minimum, current + step)), 6)

        if math.isclose(value, current, abs_tol=0.0002):
            return
        updates = {parameter.name: value}
        current_engine = anchor.get(slot.type_key, slot.engine.value)
        engine = next(
            (option for option in slot.engines if math.isclose(option.value, current_engine)),
            slot.engine,
        )
        pitch_activation = {}
        if control != "level":
            if anchor.get(slot.level.name, slot.level.value) < MIN_OSCILLATOR_LEVEL:
                pitch_activation[slot.level.name] = 0.45
            oscillator_input = slots[0].level
            if (
                engine.role == "processor"
                and anchor.get(oscillator_input.name, oscillator_input.value) < MIN_OSCILLATOR_LEVEL
            ):
                pitch_activation[oscillator_input.name] = 0.45
        updates.update(pitch_activation)
        search.run(
            _oscillator_edits(inspection, anchor, updates),
            anchor=anchor_candidate,
            kind=f"oscillator_{control}",
            slot=slot.slot,
            parameter=parameter.name,
            pitch_activation=pitch_activation,
        )

    first_engine_count = min(len(slots), max(0, budget))
    try_engines(first_engine_count)
    pitch_anchor, pitch_candidate = search.best_edits, search.best
    for offset in (-12, 12):
        for slot in slots:
            try_control(slot, "coarse", offset, pitch_anchor, pitch_candidate)
    for control, first, second in (
        ("level", -0.32, 0.32),
        ("fine", 0.125, -0.125),
    ):
        for slot in slots:
            before = len(search.trials)
            try_control(slot, control, first, search.best_edits, search.best)
            if before == len(search.trials):
                try_control(slot, control, second, search.best_edits, search.best)
    try_engines(max(0, engine_budget - first_engine_count))
    if len(strongest) > 1 and budget >= 24 and len(search.trials) < limit:
        joint = {key: value for _, edits in strongest.values() for key, value in edits.items()}
        search.run(
            joint,
            anchor=search.baseline,
            kind="oscillator_engine_pair",
            slots=sorted(strongest),
        )
    for control, step in (
        ("coarse", 12),
        ("level", 0.32),
        ("fine", -0.125),
        ("coarse", 7),
        ("coarse", -7),
        ("level", -0.18),
        ("coarse", 1),
        ("coarse", -1),
        ("fine", 0.25),
        ("fine", -0.25),
    ):
        for slot in slots:
            try_control(slot, control, step, search.best_edits, search.best)
    try_engines(len(engine_queue))
    return {
        str(slot.slot): {
            "initial_engine": asdict(slot.engine),
            "initially_active": slot.path_active,
            "engine_alternatives": [
                {**asdict(engine), "factory_rank": rank} for engine, rank in available[slot.slot]
            ],
            "coarse_values": slot.coarse_values,
            "fine": asdict(slot.fine),
            "fine_values": slot.fine_values,
            "level": asdict(slot.level),
        }
        for slot in slots
    }


def _search(
    cache: RenderCache,
    baseline: Candidate,
    inspection: PatchInspection,
    reference: PhraseFeatures,
    max_trials: int,
    mode: SearchMode = "full",
    factory: Sequence[PatchInspection] = (),
) -> tuple[Candidate, dict[str, float], dict[str, Any]]:
    search = SearchTrials(cache, baseline, reference, max_trials)
    domains = {
        key: (inspection.parameters[key], fraction)
        for key, fraction in TUNING_RADII.items()
        if key in inspection.parameters
    }
    full = mode == "full"
    fx_limit = min(3, max_trials // 8) if full and inspection.oscillators else max_trials
    prominences = []
    for slot in inspection.fx_slots:
        if (
            not slot.enabled
            or (slot.wet is None and slot.time is None)
            or len(search.trials) >= fx_limit
        ):
            continue
        probe = search.run(
            {f"FX{slot.slot}_Enable": 0.0}, consider=False, kind="fx_mute_probe", slot=slot.slot
        )
        trial = search.trials[-1]
        if probe is not None and probe.score["score"] is not None:
            effect_distance = distance(baseline.features, probe.features)["score"]
            trial["distance_from_a"] = effect_distance
            prominences.append((effect_distance, slot))
        elif trial.get("status") == "silence" or (
            probe is not None and probe.features.status == "silence"
        ):
            trial["distance_from_a"] = 1.0
            prominences.append((1.0, slot))
    prominent_slot = None
    if prominences:
        prominence, slot = max(prominences, key=lambda pair: pair[0])
        prominent_slot = {**asdict(slot), "distance_from_a": prominence}
        for parameter in (slot.wet, slot.time):
            if parameter is not None:
                domains[parameter.name] = (parameter, FX_RADIUS)

    bounds: dict[str, dict[str, Any]] = {
        key: {
            "initial": param.value,
            "raw_minimum": param.minimum,
            "raw_maximum": param.maximum,
            "mapped_minimum": param.mapped_minimum,
            "mapped_maximum": param.mapped_maximum,
            "label": param.label,
            "local_minimum": max(param.minimum, param.value - radius),
            "local_maximum": min(param.maximum, param.value + radius),
        }
        for key, (param, radius) in domains.items()
    }
    oscillator_domains = {}
    if full and inspection.oscillators:
        reserve = min(max_trials // 2, max(9, max_trials // 4)) if domains else 0
        oscillator_domains = _search_oscillators(search, inspection, factory, max_trials - reserve)

    def tune(
        key: str, param: RawParameter, offset: float, pass_number: int, anchor: dict[str, float]
    ) -> None:
        initial = anchor.get(key, param.value)
        value = round(
            min(bounds[key]["local_maximum"], max(bounds[key]["local_minimum"], initial + offset)),
            6,
        )
        if math.isclose(value, initial, abs_tol=0.0002):
            return
        edits = {**anchor, key: value}
        if math.isclose(value, param.value, abs_tol=0.0002):
            edits.pop(key)
        details: dict[str, Any] = {"pass": pass_number, "parameter": key}
        search.run(edits, kind="tuning", **details)

    if full:
        # Probe every available envelope, filter and selected effect axis before refining.
        for key, (param, radius) in domains.items():
            if len(search.trials) >= max_trials:
                break
            first = -0.55 * radius if param.value >= 0.5 else 0.55 * radius
            tune(key, param, first, 0, search.best_edits)
    changes_by_axis: dict[str, float] = {}
    for pass_number, step in enumerate((0.55, 0.25, 0.12), 1):
        starting_score = search.best.score["score"]
        axes = list(domains)
        if pass_number > 1:
            axes.sort(key=lambda key: -changes_by_axis.get(key, 0.0))
        for key in axes:
            if len(search.trials) >= max_trials:
                break
            anchor = search.best_edits
            previous_score = search.best.score["score"]
            param, radius = domains[key]
            for offset in (-step * radius, step * radius):
                tune(key, param, offset, pass_number, anchor)
            changes_by_axis[key] = max(
                changes_by_axis.get(key, 0.0), previous_score - search.best.score["score"]
            )
        if search.best.score["score"] == starting_score or len(search.trials) >= max_trials:
            break

    for slot_number, summary in oscillator_domains.items():
        engine_trials = [
            trial
            for trial in search.trials
            if trial["kind"] == "oscillator_engine" and str(trial["slot"]) == slot_number
        ]
        attempted = {trial["engine"] for trial in engine_trials}
        untested = [
            engine["label"]
            for engine in summary["engine_alternatives"]
            if engine["label"] not in attempted
        ]
        summary.update(
            engines_attempted=sorted(attempted),
            engines_scored=sorted(
                trial["engine"] for trial in engine_trials if trial["outcome"] == "scored"
            ),
            engines_without_usable_score={
                trial["engine"]: trial["outcome"]
                for trial in engine_trials
                if trial["outcome"] != "scored"
            },
            engines_untested=untested,
        )

    attempted_domains = {trial.get("parameter", trial["kind"]) for trial in search.trials}
    known_parameters = bounds.keys() | {
        parameter.name
        for slot in inspection.oscillators
        for parameter in (slot.coarse, slot.fine, slot.level)
    }
    return (
        search.best,
        search.best_edits,
        {
            "method": "oscillator and bounded coordinate search"
            if full
            else "bounded coordinate search",
            "mode": mode,
            "max_trials": max_trials,
            "attempted_trials": len(search.trials),
            "parameter_bounds": bounds,
            "oscillator_domains": oscillator_domains,
            "prominent_effect": prominent_slot,
            "attempted_domains": sorted(attempted_domains),
            "untested_parameters": sorted(known_parameters - attempted_domains),
            "scored_domains": sorted(
                {
                    trial.get("parameter", trial["kind"])
                    for trial in search.trials
                    if trial["outcome"] == "scored"
                }
            ),
            "baseline_score": baseline.score["score"],
            "selected_score": search.best.score["score"],
            "selected_edits": search.best_edits,
            "trials": search.trials,
        },
    )


def reload_rms_metrics(
    pre_save_rms_db: list[float], rms_db: list[float], enough_takes: bool
) -> dict[str, Any]:
    """Measure the production level gate on complete pre-save/reload groups."""
    varied_rms_db = [abs(left - right) for left, right in combinations(rms_db, 2)]
    pre_save_varied_rms_db = [abs(a - b) for a, b in combinations(pre_save_rms_db, 2)]
    rms_spreads = varied_rms_db + pre_save_varied_rms_db
    rms_limit = max(RELOAD_RMS_DB_FLOOR, 1.25 * max(rms_spreads, default=0.0))
    pre_save_rms_center = median(pre_save_rms_db)
    rms_shift = rms_shift_limit = None
    rms_gap = rms_gap_limit = None
    if enough_takes:
        rms_shift = abs(median(rms_db) - pre_save_rms_center)
        rms_shift_limit = max(RELOAD_RMS_DB_FLOOR, RELOAD_RMS_DB_SHIFT_FACTOR * median(rms_spreads))
        # Compare all cross-group pairs against the measured within-group variation.
        # Keep the median-based cap so a large outlier cannot inflate the gap allowance.
        within_rms = fmean(rms_spreads)
        rms_gap = fmean(abs(a - b) for a in pre_save_rms_db for b in rms_db) - within_rms
        rms_gap_limit = min(
            rms_shift_limit, max(RELOAD_RMS_DB_FLOOR, RELOAD_RMS_DB_GAP_FACTOR * within_rms)
        )
    rms_passed = (
        rms_gap is not None
        and rms_gap_limit is not None
        and rms_gap <= rms_gap_limit
        and all(abs(db - pre_save_rms_center) <= rms_limit for db in rms_db)
    )
    return {
        "pre_save_repeat_pairwise_rms_db": pre_save_varied_rms_db,
        "repeat_pairwise_rms_db": varied_rms_db,
        "reload_rms_db_limit": rms_limit,
        "reload_rms_db_difference_range": [min(rms_db), max(rms_db)] if rms_db else None,
        "reload_rms_db_shift": rms_shift,
        "reload_rms_db_shift_limit": rms_shift_limit,
        "reload_rms_db_gap": rms_gap,
        "reload_rms_db_gap_limit": rms_gap_limit,
        "reload_rms_validation_passed": rms_passed,
    }


def _verify(
    output: Path,
    label: str,
    candidate: Candidate,
    renderer: MiniFreakRenderer,
    reference: PhraseFeatures,
    edits: Mapping[str, float],
    *,
    source: Path,
    record_render: Callable[[float], None],
) -> dict[str, Any]:
    final = output / f"{label}.vstpreset"
    before = output / f"reloads/{label}-before.wav"
    phrase = renderer.midi_info
    if phrase is None:
        raise RuntimeError("MIDI performance was not loaded")
    note_spans = phrase.note_spans
    expected = candidate.artifacts.settings

    def verify_render(path: Path | None) -> tuple[dict[str, Any], PhraseFeatures | None]:
        started = time.monotonic()
        row: dict[str, Any] = {}
        try:
            rendered = (
                renderer.render_candidate(source, edits=edits)
                if path is None
                else renderer.render(final)
            )
        except SilentRenderError:
            row["status"] = "silence"
            return row, None
        except (BadZipFile, OSError, RuntimeError, ValueError) as exc:
            row["error"] = str(exc)
            return row, None
        finally:
            elapsed = time.monotonic() - started
            row["elapsed_seconds"] = elapsed
            record_render(elapsed)
        if abs(rendered.audio.shape[1] - reference.frame_count) > 1:
            stage = "Pre-save" if path is None else "Reloaded"
            row["error"] = f"{stage} render did not match the comparison timeline"
            return row, None
        if path is not None:
            write_raw_wav(path, rendered.audio, rendered.sample_rate)
        actual = rendered.raw_readback
        mismatches = [
            key
            for key in sorted(expected.keys() | actual.keys())
            if key not in expected
            or key not in actual
            or not math.isclose(actual[key], expected[key], abs_tol=0.0002)
        ]
        for key, value in edits.items():
            if key not in actual or not math.isclose(actual[key], value, abs_tol=0.0002):
                if key not in mismatches:
                    mismatches.append(key)
        features = measure(
            _align(rendered.audio, reference.frame_count), rendered.sample_rate, note_spans
        )
        raw_peak = float(np.max(np.abs(rendered.audio)))
        clipped = raw_peak >= CLIP_PEAK
        usable = features.status == "ok" and not clipped
        if path is not None:
            row.update(file=str(path.relative_to(output)), sha256=sha(path))
        row.update(
            state_mismatches=mismatches,
            audio={**features.summary(), "raw_peak": raw_peak, "clipping_or_full_scale": clipped},
        )
        if path is not None:
            row.update(
                reference_distance=distance(reference, features) if usable else None,
                pre_save_distance=distance(candidate.features, features) if usable else None,
                pre_save_rms_difference_db=(
                    20 * math.log10(features.rms / candidate.features.rms) if usable else None
                ),
            )
        return row, features if usable else None

    pre_save_repeats = []
    pre_save_measured = [candidate.features]
    for _ in range(PRE_SAVE_REPEAT_COUNT):
        row, take = verify_render(None)
        pre_save_repeats.append(row)
        if take is not None:
            pre_save_measured.append(take)

    shutil.copyfile(candidate.artifacts.preset, final)
    shutil.copyfile(candidate.artifacts.wav, before)
    settings = output / f"{label}-settings.json"
    write_json(settings, {"requested_edits": dict(edits), "render_readback": expected})
    repeats = []
    measured = []
    for index in range(RELOAD_COUNT):
        path = output / (f"{label}.wav" if index == 0 else f"reloads/{label}-{index + 1}.wav")
        row, take = verify_render(path)
        repeats.append(row)
        if take is not None:
            measured.append(take)

    enough_takes = (
        len(pre_save_measured) == PRE_SAVE_REPEAT_COUNT + 1 and len(measured) == RELOAD_COUNT
    )
    varied = [distance(a, b)["score"] for a, b in combinations(measured, 2)]
    pre_save_varied = [distance(a, b)["score"] for a, b in combinations(pre_save_measured, 2)]
    gap = gap_limit = None
    if enough_takes:
        cross_scores = [row["pre_save_distance"]["score"] for row in repeats]
        cross_scores.extend(
            distance(a, b)["score"] for a in pre_save_measured[1:] for b in measured
        )
        # Average the distances to reduce the influence of any single unusual take.
        within = (fmean(pre_save_varied) + fmean(varied)) / 2
        gap = fmean(cross_scores) - within
        gap_limit = max(RELOAD_DISTANCE_GAP_FLOOR, RELOAD_DISTANCE_GAP_FACTOR * within)

    rms_db = [
        row["pre_save_rms_difference_db"]
        for row in repeats
        if row.get("pre_save_rms_difference_db") is not None
    ]
    pre_save_rms_db = [20 * math.log10(a.rms / candidate.features.rms) for a in pre_save_measured]
    rms = reload_rms_metrics(pre_save_rms_db, rms_db, enough_takes)
    scores = [r["reference_distance"]["score"] for r in repeats if r.get("reference_distance")]
    passed = (
        gap is not None
        and gap_limit is not None
        and gap <= gap_limit
        and all(not row["state_mismatches"] for row in pre_save_repeats + repeats)
    )
    return {
        "preset": final.name,
        "preset_sha256": sha(final),
        "settings": settings.name,
        "settings_sha256": sha(settings),
        "pre_save": {
            **candidate.record(),
            "file": str(before.relative_to(output)),
            "sha256": sha(before),
        },
        "fresh_reloads": repeats,
        "repeat_pairwise_distances": varied,
        "reload_distance_gap": gap,
        "reload_distance_gap_limit": gap_limit,
        "pre_save_repeats": pre_save_repeats,
        "pre_save_repeat_pairwise_distances": pre_save_varied,
        **rms,
        "reload_validation_passed": passed and rms["reload_rms_validation_passed"],
        "reference_score_range": [min(scores), max(scores)] if scores else None,
        "reference_score_median": median(scores) if scores else None,
    }


def blind_comparison(
    output: Path, reference_path: Path, a_path: Path, b_path: Path, seed: int
) -> dict[str, Any]:
    """Write a level-matched reference and randomly ordered A/B clips."""
    folder = output / "blind"
    folder.mkdir()
    pairs = [("A", a_path), ("B", b_path)]
    random.Random(seed).shuffle(pairs)
    pairs.insert(0, ("reference", reference_path))
    a_audio, sample_rate = read_wav(a_path)
    clips = [
        (label, _align(read_wav(path, sample_rate)[0], a_audio.shape[1])) for label, path in pairs
    ]
    rms = [float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) for _, audio in clips]
    if not min(rms) > 0:
        raise ValueError("Cannot level-match a silent comparison clip")
    gains = [min(rms) / level for level in rms]
    peak = max(
        float(np.max(np.abs(audio))) * gain for (_, audio), gain in zip(clips, gains, strict=True)
    )
    headroom_gain = min(1.0, 0.98 / peak)
    key: dict[str, Any] = {
        "headroom_gain": headroom_gain,
        "sample_rate": sample_rate,
        "clips": {},
    }
    for index, ((label, audio), gain) in enumerate(zip(clips, gains, strict=True), 1):
        filename = f"{index:02}.wav"
        path = folder / filename
        if audio.ndim == 2 and audio.shape[0] == 1:
            audio = np.repeat(audio, 2, axis=0)
        write_raw_wav(path, (audio * (gain * headroom_gain)).astype(np.float32), sample_rate)
        key["clips"][filename] = {
            "source": label,
            "raw_rms": rms[index - 1],
            "playback_gain": gain * headroom_gain,
            "sha256": sha(path),
        }
    write_json(output / "blind-key.json", key)
    return key


def match(
    target: Path,
    midi: Path,
    destination: Path,
    cache_path: Path,
    *,
    presets: Sequence[str] = (),
    factory_list: Path | None = None,
    plugin_path: Path | None = None,
    tail_seconds: float | None = None,
    max_trials: int | None = None,
    search_mode: SearchMode = "full",
    blind_seed: int | None = None,
    factory_ranking: FactoryRanking = "baseline",
    stem_map: Path | None = None,
) -> str:
    if max_trials is None:
        max_trials = ADAPTIVE_TRIAL_COUNT if search_mode == "adaptive" else 24
    if max_trials < 0 or (presets and factory_list is not None):
        raise ValueError("Use one factory selection and a nonnegative trial budget")
    if search_mode not in {"full", "filter", "adaptive"}:
        raise ValueError("Search mode must be full, filter or adaptive")
    if factory_ranking not in {"baseline", "shared", "separated"}:
        raise ValueError("Factory ranking must be baseline, shared or separated")
    if factory_ranking == "separated" and stem_map is None:
        raise ValueError("Separated factory ranking requires --stem-map")
    if stem_map is not None and factory_ranking != "separated":
        raise ValueError("--stem-map requires --factory-ranking separated")
    if tail_seconds is not None and (not math.isfinite(tail_seconds) or tail_seconds < 0):
        raise ValueError("Tail duration must be nonnegative and finite")
    if target.suffix.lower() != ".wav" or midi.suffix.lower() not in {".mid", ".midi"}:
        raise ValueError("Expected a WAV reference and a Standard MIDI File")
    target, midi = target.expanduser().resolve(), midi.expanduser().resolve()
    separated_paths = (
        stem_paths(stem_map.expanduser().resolve(), target)
        if factory_ranking == "separated" and stem_map is not None
        else None
    )
    candidates = _factory_candidates(presets, factory_list)
    output = output_directory(destination)
    started = time.monotonic()
    report: dict[str, Any] = {
        "format": REPORT_FORMAT,
        "status": "failed",
        "feature_weights": WEIGHTS,
        "factory_ranking": (
            {"method": FACTORY_RANKING_METHOD, "weights": FACTORY_RANKING_WEIGHTS}
            if factory_ranking == "shared"
            else (
                {"method": "separated_ranker_v1", "config_sha256": CONFIG_SHA}
                if factory_ranking == "separated"
                else {"method": "baseline_v1", "weights": {"baseline": 1.0}}
            )
        ),
        "candidate_audio_source": "fresh_reload_of_serialized_state",
        "factory_candidates": [],
        "shortlist": [],
        "listening_status": "not_reviewed",
    }
    cache: RenderCache | None = None
    verification_renders = 0
    verification_seconds = 0.0

    def record_verification_render(elapsed: float) -> None:
        nonlocal verification_renders, verification_seconds
        verification_renders += 1
        verification_seconds += elapsed

    try:
        inputs = output / "inputs"
        inputs.mkdir()
        reference_path = inputs / "reference.wav"
        midi_path = inputs / "performance.mid"
        shutil.copyfile(target, reference_path)
        shutil.copyfile(midi, midi_path)
        midi_sha256 = sha(midi_path)
        report["reference"] = {
            "source": str(target),
            "file": "inputs/reference.wav",
            "sha256": sha(reference_path),
        }
        report["midi"] = {
            "source": str(midi),
            "file": "inputs/performance.mid",
            "sha256": midi_sha256,
        }
        original, original_rate = read_wav(reference_path)
        if tail_seconds is None:
            tail_seconds = original.shape[1] / original_rate - read_midi(midi_path).duration_seconds
            if tail_seconds < -1 / original_rate:
                raise ValueError("Reference ends before the MIDI timeline")
            tail_seconds = max(tail_seconds, 0.0)
        config = RenderConfig(tail_seconds=tail_seconds)
        report["render_config"] = asdict(config)
        with MiniFreakRenderer(plugin_path, midi_path, config) as renderer:
            report["plugin_version"] = renderer.plugin_version
            report["plugin_identity"] = renderer.plugin_identity
            phrase = renderer.midi_info
            if phrase is None:
                raise RuntimeError("MIDI performance was not loaded")
            report["midi"].update(
                {
                    "duration_seconds": phrase.duration_seconds,
                    "note_spans": phrase.note_spans,
                    "ignored_initial_program_changes": phrase.ignored_initial_program_changes,
                }
            )
            frames = int((phrase.duration_seconds + config.tail_seconds) * config.sample_rate)
            original_peak = float(np.max(np.abs(original))) if original.size else 0.0
            audio = (
                original
                if original_rate == config.sample_rate
                else read_wav(reference_path, config.sample_rate)[0]
            )
            reference = measure(_align(audio, frames), config.sample_rate, phrase.note_spans)
            report["reference"].update(
                {
                    **reference.summary(),
                    "original_peak": original_peak,
                    "original_sample_rate": original_rate,
                    "original_over_or_at_full_scale": original_peak >= CLIP_PEAK,
                    "original_frames": original.shape[1],
                    "comparison_frames": frames,
                    "resampled_difference_frames": audio.shape[1] - frames,
                }
            )
            if reference.status != "ok" or original_peak >= CLIP_PEAK:
                report["status"] = "unusable_reference"
                raise ValueError("Reference is silent or reaches full scale")
            stem_references = None
            metadata = {}
            if separated_paths is not None:
                if original.shape[0] != 2:
                    raise ValueError("Separated ranking requires aligned stereo WAVs")
                copied = inputs / "stems"
                copied.mkdir()
                stems = {"synth": _align(audio, frames)}
                report["stem_references"] = {"synth": report["reference"]}
                for name, path in separated_paths.items():
                    if name == "synth":
                        continue
                    dest = copied / f"{name}.wav"
                    shutil.copyfile(path, dest)
                    stem, rate = read_wav(dest)
                    if rate != original_rate or stem.shape != original.shape:
                        raise ValueError(f"Stem {name} does not match the synth WAV timeline")
                    scoring_audio = (
                        stem
                        if rate == config.sample_rate
                        else read_wav(dest, config.sample_rate)[0]
                    )
                    stems[name] = _align(scoring_audio, frames)
                    report["stem_references"][name] = {
                        "source": str(path), "file": str(dest.relative_to(output)),
                        "sha256": sha(dest),
                    }
                stem_references = measure_references(stems, config.sample_rate, phrase.note_spans)
                metadata = {Path(row["file_path"]): row for row in catalog()}
            cache = RenderCache(cache_path, renderer, config, midi_sha256)
            ranked = []
            pair_rows: list[Audio] = []
            for source in candidates:
                row: dict[str, Any] = {"source": str(source)}
                report["factory_candidates"].append(row)
                try:
                    row["source_sha256"] = sha(source)
                    info = renderer.inspect(source)
                    row["name"] = info.name
                    if info.external_input:
                        row["status"] = "external_input"
                        row["external_input"] = info.external_input
                        continue
                    candidate = _evaluate(cache, source, {}, reference)
                    row.update(candidate.record())
                    if candidate.score["score"] is None:
                        row["status"] = (
                            "clipping_or_full_scale"
                            if candidate.features.peak >= CLIP_PEAK
                            else "silence"
                        )
                        continue
                    row["status"] = "ranked"
                    ranking_score = (
                        factory_ranking_score(
                            reference, candidate.features, candidate.score["score"]
                        )
                        if factory_ranking == "shared"
                        else candidate.score["score"]
                    )
                    if stem_references is not None:
                        label = candidate_label(metadata.get(source, {}))
                        profile = measure_stem(
                            candidate.features, config.sample_rate, phrase.note_spans, noisy=False
                        )
                        pair = paired_components(
                            stem_references, candidate.features, profile, label
                        )
                        row["ranking_route"] = label
                        row["ranking_components"] = dict(
                            zip(PAIR_COLUMNS, pair.tolist(), strict=True)
                        )
                        pair_rows.append(pair)
                    row["ranking_score"] = ranking_score
                    ranked.append((ranking_score, row, candidate, source, info))
                except SilentRenderError:
                    row["status"] = "silence"
                except BadZipFile as exc:
                    row.update({"status": "invalid_preset", "error": str(exc)})
                except (OSError, RuntimeError, ValueError) as exc:
                    row.update({"status": "render_failed", "error": str(exc)})
            if stem_references is not None and ranked:
                scores = rank_scores(np.stack(pair_rows))
                ranked = [
                    (float(score), row, candidate, source, info)
                    for score, (_, row, candidate, source, info)
                    in zip(scores, ranked, strict=True)
                ]
                for score, row, _, _, _ in ranked:
                    row["ranking_score"] = score
            ranked.sort(key=lambda item: item[0])
            shortlist_complete = len(ranked) >= SHORTLIST_COUNT
            report["shortlist_availability"] = {
                "required": SHORTLIST_COUNT,
                "available": len(ranked),
                "complete": shortlist_complete,
            }
            if not shortlist_complete:
                report["shortlist_warning"] = (
                    f"Only {len(ranked)} of {SHORTLIST_COUNT} required usable candidates available"
                )
            if not ranked:
                report["status"] = "no_rankable_factory_preset"
                raise ValueError("No factory candidate rendered usable audio")
            shortlist = output / "shortlist"
            shortlist.mkdir()
            for rank, (_, row, candidate, _, _) in enumerate(ranked[:SHORTLIST_COUNT], 1):
                clip = shortlist / f"{rank:02}.wav"
                shutil.copyfile(candidate.artifacts.wav, clip)
                report["shortlist"].append(
                    {
                        **row,
                        "rank": rank,
                        "wav": str(clip.relative_to(output)),
                        "sha256": sha(clip),
                    }
                )
            _, source_row, baseline, source, _ = ranked[0]
            source_copy = inputs / f"source{source.suffix or '.native'}"
            shutil.copyfile(source, source_copy)
            report["selected_source"] = {**source_row, "copy": str(source_copy.relative_to(output))}
            inspection = renderer.inspect(baseline.artifacts.preset)
            factory = [info for _, _, _, _, info in ranked]
            if search_mode == "adaptive":
                render_cache = cache
                revised, edits, tuning = refine(
                    baseline, renderer, inspection, reference, max_trials, factory,
                    lambda changes: _evaluate(
                        render_cache, baseline.artifacts.preset, changes, reference
                    ),
                    objective="balanced",
                )
                tuning["method"] = "sensitivity-guided coordinate search"
                tuning["attempted_trials"] = len(tuning["trials"])
                tuning.setdefault("selected_score", tuning["baseline_score"])
            else:
                revised, edits, tuning = _search(
                    cache, baseline, inspection, reference, max_trials, search_mode, factory,
                )
            report["tuning"] = tuning
            (output / "reloads").mkdir()
            for label, candidate, changes in (("A", baseline, {}), ("B", revised, edits)):
                candidate_source = baseline.artifacts.preset if changes else source
                verified = _verify(
                    output, label, candidate, renderer, reference, changes,
                    source=candidate_source, record_render=record_verification_render,
                )
                report[label] = verified
            a, b = report["A"], report["B"]
            validated = a["reload_validation_passed"] and b["reload_validation_passed"]
            separated = validated and b["reference_score_range"][1] < a["reference_score_range"][0]
            reason = None
            if not validated:
                reason = "reload_validation_failed"
            elif not edits:
                reason = "no_edit_improved_the_search_score"
            elif not separated:
                reason = "b_reload_scores_not_separated_below_a"
            report["comparison"] = {
                "b_has_parameter_edits": bool(edits),
                "b_below_a_reload_range": separated,
                "a_reference_score_median": a["reference_score_median"],
                "b_reference_score_median": b["reference_score_median"],
                "improvement_evidence": "insufficient_evidence" if reason else "improved",
                "improvement_evidence_reason": reason,
            }
            if validated:
                blind = blind_comparison(
                    output,
                    reference_path,
                    output / "A.wav",
                    output / "B.wav",
                    secrets.randbits(64) if blind_seed is None else blind_seed,
                )
                report["blind"] = {
                    "folder": "blind",
                    "key": "blind-key.json",
                    "headroom_gain": blind["headroom_gain"],
                }
            if not validated:
                report["status"] = "reload_validation_failed"
            else:
                report["status"] = "complete" if shortlist_complete else "partial_shortlist"
    except (OSError, RuntimeError, ValueError) as exc:
        report["error"] = str(exc)
    finally:
        report["timing"] = {
            "wall_seconds": time.monotonic() - started,
            "cached_renders": cache.hits if cache else 0,
            "search_render_attempts": cache.render_count if cache else 0,
            "search_render_seconds": cache.render_seconds if cache else 0.0,
            "verification_render_attempts": verification_renders,
            "verification_render_seconds": verification_seconds,
        }
        if cache:
            report["cache"] = str(cache.root)
        write_json(output / "manifest.json", report)
    return str(report["status"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="WAV aligned to the MIDI timeline")
    parser.add_argument("midi", type=Path, help="MIDI performance used to record the reference")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--cache", type=Path, required=True, help="Reusable local render cache")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--preset", action="append", default=[], help="Preset name or path")
    selection.add_argument("--factory-list", type=Path, help="JSON array of preset names or paths")
    parser.add_argument("--plugin", type=Path, help="Alternate MiniFreak V VST3 path")
    parser.add_argument(
        "--tail-seconds", type=float, help="Tail after MIDI ends (default: WAV end)"
    )
    parser.add_argument(
        "--max-trials", type=int,
        help="Maximum B probes and trials (default: 24, or 72 for adaptive)",
    )
    parser.add_argument(
        "--search-mode",
        choices=("full", "filter", "adaptive"),
        default="full",
        help="Original full/filter search or opt-in sensitivity-guided adaptive refinement",
    )
    parser.add_argument("--blind-seed", type=int, help="Optional repeatable A/B shuffle")
    parser.add_argument(
        "--factory-ranking",
        choices=("baseline", "shared", "separated"),
        default="baseline",
        help="Original, shared-activity, or frozen separated-reference ranking",
    )
    parser.add_argument(
        "--stem-map", type=Path,
        help="JSON map of nine aligned non-synth Mega53 stem WAVs for separated ranking",
    )
    args = parser.parse_args()
    try:
        status = match(
            args.reference,
            args.midi,
            args.output,
            args.cache,
            presets=args.preset,
            factory_list=args.factory_list,
            plugin_path=args.plugin,
            tail_seconds=args.tail_seconds,
            max_trials=args.max_trials,
            search_mode=args.search_mode,
            blind_seed=args.blind_seed,
            factory_ranking=args.factory_ranking,
            stem_map=args.stem_map,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{status} {args.output / 'manifest.json'}")
    return 0 if status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
