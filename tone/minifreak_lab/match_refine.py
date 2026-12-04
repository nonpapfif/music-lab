"""Sensitivity-guided MiniFreak parameter search with independently reopened finalists."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from statistics import median
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .match_features import CLIP_PEAK, Audio, NoteSpans, PhraseFeatures, distance, measure, read_wav
from .match_modulation import (
    ModulationProfile,
    lfo_route_keys,
    measure_modulation,
    modulation_distance,
    rate_hz,
    rate_value,
)
from .match_render import MiniFreakRenderer, PatchInspection
from .match_stem_features import masked_distance, measure_stem
from .presets import parameter_definitions

if TYPE_CHECKING:
    from .matcher import Candidate

Objective = Literal["balanced", "masked", "baseline"]
OBJECTIVES: dict[Objective, tuple[float, ...]] = {
    "balanced": (0.60, 0.15, 0.10, 0.10, 0.05),
    "masked": (0.25, 0.30, 0.20, 0.15, 0.10),
    "baseline": (1.0, 0.0, 0.0, 0.0, 0.0),
}
DEFAULT_OBJECTIVE: Objective = "balanced"
MIN_FLOOR = 0.001
SCREEN_STEP = 0.22
FINALISTS = 3


@dataclass(frozen=True)
class Axis:
    key: str
    group: str
    choices: tuple[float, ...] = ()

    def offers(self, value: float, step: float, *, initial: bool) -> tuple[float, ...]:
        if self.choices:
            return tuple(v for v in self.choices if abs(v - value) > 0.0002)
        direction = 1 if value < 0.5 else -1
        values = [value + direction * step, value - direction * step]
        if not initial:
            values = [value - step, value + step]
        return tuple(
            dict.fromkeys(
                round(min(1.0, max(0.0, v)), 6)
                for v in values
                if abs(min(1.0, max(0.0, v)) - value) > 0.0002
            )
        )


def search_axes(info: PatchInspection, factory: Sequence[PatchInspection]) -> list[Axis]:
    """Build legal normalized domains from the actual loaded seed and plugin definitions."""
    raw = info.raw_values
    groups: list[list[Axis]] = []
    definitions = parameter_definitions()

    def axis(key: str, group: str) -> Axis:
        items = definitions.get(key, {}).get("items", [])
        return Axis(
            key,
            group,
            tuple(i / (len(items) - 1) for i in range(len(items))) if len(items) > 1 else (),
        )

    groups.append(
        [axis(k, "filter") for k in ("Vcf_Cutoff", "Vcf_EnvAmount", "Vcf_Resonance", "Vcf_Type")]
    )
    groups.append(
        [axis(k, "envelope") for k in ("Env_Attack", "Env_Release", "Env_Decay", "Env_Sustain")]
    )
    oscillators: list[Axis] = []
    for slot in sorted(info.oscillators, key=lambda slot: not slot.path_active):
        if slot.path_active:
            oscillators.extend(Axis(k.name, "oscillator") for k in slot.knobs)
            legal = {e.label: e.value for e in slot.engines if e.role == "source"}
            ranked = [
                legal[other.engine.label]
                for patch in factory
                for other in patch.oscillators
                if other.slot == slot.slot and other.path_active and other.engine.label in legal
            ]
            choices = tuple(dict.fromkeys([*ranked, *legal.values()]))
            oscillators.append(Axis(slot.type_key, "oscillator", choices))
        oscillators.append(Axis(slot.level.name, "oscillator"))
    groups.append(oscillators)
    modulation: list[Axis] = []
    for slot_id in (1, 2):
        prefix = f"LFO{slot_id}_"
        # Fixed matrix columns: oscillator 1 wave, timbre, cutoff; rows LFO 1/2.
        keys = [f"Mx_Dot_{(slot_id + 1) * 4 + col}" for col in (3, 1, 2)]
        keys.sort(key=lambda k: -abs(raw.get(k, 0.5) - 0.5))
        modulation.extend(axis(k, "lfo") for k in keys)
        modulation.extend(axis(prefix + k, "lfo") for k in ("Rate", "Wave", "SyncEn", "RateSync"))
    groups.append(modulation)
    groups.append(
        [
            Axis("Gen_NoteMode", "unison", (1 / 3, 2 / 3, 0.0, 1.0)),
            axis("Gen_UnisonSpread", "unison"),
            Axis("Gen_UnisonCount", "unison", tuple(i / 4 for i in range(5))),
            axis("Gen_UnisonMode", "unison"),
        ]
    )
    effects: list[Axis] = []
    for fx in sorted(info.fx_slots, key=lambda fx: not fx.enabled):
        prefix = f"FX{fx.slot}_"
        effects.append(axis(prefix + "Enable", "fx"))
        if fx.enabled:
            effects.extend(axis(prefix + f"Param{i}", "fx") for i in (3, 1, 2))
    groups.append(effects)
    # Interleave group coverage rather than exhausting oscillator types first.
    return [
        axes[i]
        for i in range(max(map(len, groups)))
        for axes in groups
        if i < len(axes) and axes[i].key in raw and 0 <= raw[axes[i].key] <= 1
    ]


@dataclass(frozen=True)
class ModulatedPhrase(PhraseFeatures):
    modulation: ModulationProfile | None = None


def with_modulation(
    features: PhraseFeatures, audio: Audio, rate: int, spans: NoteSpans
) -> ModulatedPhrase:
    values = {field.name: getattr(features, field.name) for field in fields(PhraseFeatures)}
    return ModulatedPhrase(**values, modulation=measure_modulation(audio, rate, spans))


class PerceptualMetric:
    def __init__(
        self,
        reference: PhraseFeatures,
        rate: int,
        spans: NoteSpans,
        objective: Objective,
        *,
        noisy: bool = True,
        modulation: ModulationProfile | None = None,
        modulation_weight: float = 0.0,
    ) -> None:
        self.reference = reference
        self.rate = rate
        self.spans = spans
        self.objective = objective
        self.profile = measure_stem(reference, rate, spans, noisy=noisy)
        self.modulation = modulation if modulation_weight > 0 else None
        self.modulation_weight = modulation_weight

    def score(self, candidate: PhraseFeatures) -> float:
        total = self._spectral(candidate)
        if self.modulation is None:
            return total
        if not isinstance(candidate, ModulatedPhrase):
            raise ValueError("Candidate has no modulation measurement")
        # A candidate without a measurable held note cannot reproduce the reference motion.
        distance_value = (
            1.0
            if candidate.modulation is None
            else modulation_distance(self.modulation, candidate.modulation)
        )
        return total + self.modulation_weight * distance_value

    def _spectral(self, candidate: PhraseFeatures) -> float:
        baseline = float(distance(self.reference, candidate)["score"])
        if self.objective == "baseline":
            return baseline
        profile = measure_stem(candidate, self.rate, self.spans, noisy=False)
        components = masked_distance(self.profile, profile)
        values = (
            baseline,
            components["masked_spectral"],
            components["masked_envelope"],
            components["missing_support"],
            components["embedding"],
        )
        return sum(
            value * weight for value, weight in zip(values, OBJECTIVES[self.objective], strict=True)
        )


def usable_features(audio: Any, rate: int, frames: int, spans: NoteSpans) -> PhraseFeatures:
    if audio.shape[1] == frames - 1:
        audio = np.pad(audio, ((0, 0), (0, 1)))
    if abs(audio.shape[1] - frames) > 1:
        raise ValueError("Render did not match comparison horizon")
    feature = measure(audio[:, :frames], rate, spans)
    if feature.status != "ok" or feature.peak >= CLIP_PEAK:
        raise ValueError("Unusable silent or clipped probe")
    return feature


@dataclass(frozen=True)
class Point:
    edits: dict[str, float]
    score: float
    sensitivity: float
    features: PhraseFeatures


def optimize(
    axes: Sequence[Axis],
    raw: Mapping[str, float],
    seed: PhraseFeatures,
    metric: PerceptualMetric,
    probe: Callable[[Mapping[str, float]], PhraseFeatures],
    budget: int,
    floor: float,
    variation: float,
) -> tuple[list[Point], list[dict[str, Any]], dict[str, Any]]:
    """Screen independent axes, combine good changes, then revisit sensitive coordinates."""
    baseline = Point({}, metric.score(seed), 0.0, seed)
    best = baseline
    seen: set[tuple[tuple[str, float], ...]] = {()}
    tried: list[Point] = []
    trials: list[dict[str, Any]] = []
    gains = dict.fromkeys((axis.key for axis in axes), 0.0)
    sensitivities = gains.copy()
    screen: dict[str, Point] = {}

    def attempt(edits: dict[str, float], anchor: Point, stage: str, key: str) -> Point | None:
        nonlocal best
        edits = {k: v for k, v in edits.items() if abs(v - raw[k]) > 0.0002}
        signature = tuple(sorted(edits.items()))
        if len(trials) >= budget or signature in seen:
            return None
        seen.add(signature)
        row: dict[str, Any] = {"stage": stage, "parameter": key, "edits": edits}
        trials.append(row)
        try:
            features = probe(edits)
            score = metric.score(features)
            sensitivity = float(distance(anchor.features, features)["score"])
        except (OSError, RuntimeError, ValueError) as exc:
            row.update(outcome="unusable", error=str(exc))
            return None
        point = Point(edits, score, sensitivity, features)
        row.update(
            outcome="scored", score=score, sensitivity=sensitivity, improvement=anchor.score - score
        )
        tried.append(point)
        if key in gains:
            gains[key] = max(gains[key], anchor.score - score)
            sensitivities[key] = max(sensitivities[key], sensitivity)
        if score + floor < best.score:
            best = point
        return point

    # Leave a coordinate-search reserve even when the requested budget is small.
    screen_count = min(len(axes), max(0, budget * 2 // 3))
    for axis in axes[:screen_count]:
        available = axis.offers(raw[axis.key], SCREEN_STEP, initial=True)
        if available:
            point = attempt({axis.key: available[0]}, baseline, "screen", axis.key)
            if point is not None:
                screen[axis.key] = point
    improving = sorted(
        (point for point in screen.values() if point.score + floor < baseline.score),
        key=lambda point: point.score,
    )
    for count in (3, len(improving)):
        if count > 1 and len(improving) >= 2:
            joint = {k: v for point in improving[:count] for k, v in point.edits.items()}
            attempt(joint, baseline, "combine", "joint")

    # Prefer audible and useful axes, but preserve untested domains and explore both directions.
    def priority(axis: Axis) -> tuple[float, float, bool]:
        return (
            -gains[axis.key],
            -max(0.0, sensitivities[axis.key] - variation),
            axis.key in screen,
        )

    for step in (SCREEN_STEP, 0.11, 0.055):
        for axis in sorted(axes, key=priority):
            if len(trials) >= budget:
                break
            anchor = best
            value = anchor.edits.get(axis.key, raw[axis.key])
            offered = axis.offers(value, step, initial=False)
            if axis.choices:
                # Probe a new legal categorical value, not a numeric interpolation.
                offered = tuple(
                    v
                    for v in offered
                    if tuple(sorted({**anchor.edits, axis.key: v}.items())) not in seen
                )
                offered = offered[:2]
            for alternative in offered:
                attempt({**anchor.edits, axis.key: alternative}, anchor, "coordinate", axis.key)
        if len(trials) >= budget:
            break
    ordered = sorted(tried, key=lambda point: point.score)
    return (
        ordered,
        trials,
        {
            key: {
                "max_distance_from_anchor": sensitivities[key],
                "max_score_gain": gains[key],
                "above_seed_variation": sensitivities[key] > variation,
            }
            for key in gains
        },
    )


LFO_STAGE_TRIALS = 24
LFO_COLUMNS = {"pitch": 0, "wave": 1, "timbre": 2, "cutoff": 3}
LFO_WAVES = {"Sin": 0.0, "Tri": 1 / 8, "Saw": 2 / 8, "Sqr": 3 / 8}
# Measured peak-to-peak pitch cents per unit of bipolar route depth (see synth-lfo REPORT.md).
PITCH_CENTS_PER_DEPTH = 11000.0
DEFAULT_TIMBRE_DEPTH = 0.25


def _wave_guess(harmonics: Sequence[float]) -> str:
    second, third = harmonics
    if second > 0.08:
        return "Saw"
    if third > 0.05:
        return "Sqr"
    return "Tri" if third > 0.004 else "Sin"


def lfo_stage(
    raw: Mapping[str, float],
    anchor: Point,
    target: ModulationProfile,
    metric: PerceptualMetric,
    probe: Callable[[Mapping[str, float]], PhraseFeatures],
    budget: int,
    floor: float,
) -> tuple[list[Point], list[dict[str, Any]], dict[str, Any]]:
    """Set one free-running LFO route from the measured target rate, depth and family."""
    estimate = target.estimate()
    trials: list[dict[str, Any]] = []
    points: list[Point] = []
    seen: set[tuple[tuple[str, float], ...]] = {tuple(sorted(anchor.edits.items()))}
    best = anchor

    def attempt(edits: dict[str, float], stage: str) -> Point | None:
        nonlocal best
        edits = {k: round(v, 6) for k, v in edits.items() if k in raw and abs(v - raw[k]) > 0.0002}
        signature = tuple(sorted(edits.items()))
        if len(trials) >= budget or signature in seen:
            return None
        seen.add(signature)
        row: dict[str, Any] = {"stage": stage, "parameter": "lfo", "edits": edits}
        trials.append(row)
        try:
            features = probe(edits)
            score = metric.score(features)
        except (OSError, RuntimeError, ValueError) as exc:
            row.update(outcome="unusable", error=str(exc))
            return None
        point = Point(edits, score, float(distance(anchor.features, features)["score"]), features)
        row.update(outcome="scored", score=score, improvement=anchor.score - score)
        points.append(point)
        if score + floor < best.score:
            best = point
        return point

    def cleared(edits: Mapping[str, float]) -> dict[str, float]:
        return {**edits, **{k: 0.5 for slot in (1, 2) for k in lfo_route_keys(slot) if k in raw}}

    current = {**raw, **anchor.edits}
    if not estimate["modulated"]:
        attempt(cleared(anchor.edits), "lfo_clear")
        return points, trials, estimate

    # Use the LFO with the least existing routing so other modulation stays intact.
    slot = min(
        (1, 2),
        key=lambda s: sum(abs(current.get(k, 0.5) - 0.5) for k in lfo_route_keys(s)),
    )
    prefix = f"LFO{slot}_"
    trace = estimate["trace"]
    # Osc1 wave and timbre routes also move the tracked pitch, so every column is tried.
    if estimate["destination"] == "pitch":
        columns = ["pitch", "timbre", "wave", "cutoff"]
    elif estimate["destination"] == "cutoff_or_level":
        columns = ["cutoff", "timbre", "wave", "pitch"]
    else:
        columns = ["timbre", "wave", "cutoff", "pitch"]
    target_depth = float(estimate["depth"])
    plan: dict[str, Any] = {
        "rate": rate_value(float(estimate["rate_hz"])),
        "wave": _wave_guess(estimate["harmonic_ratios"]),
        "sign": 1.0,
        "depth": (
            min(0.5, target_depth / PITCH_CENTS_PER_DEPTH)
            if trace == "pitch"
            else DEFAULT_TIMBRE_DEPTH
        ),
        "column": columns[0],
        "clear": False,
    }

    def edits_for(values: Mapping[str, Any]) -> dict[str, float]:
        base = cleared(anchor.edits) if values["clear"] else dict(anchor.edits)
        route = f"Mx_Dot_{(slot + 1) * 4 + LFO_COLUMNS[values['column']]}"
        depth = float(min(0.5, max(0.002, values["depth"])))
        return {
            **base,
            prefix + "SyncEn": 0.0,
            prefix + "Loop": 0.0,
            prefix + "Rate": float(min(1.0, max(0.0, values["rate"]))),
            prefix + "Wave": LFO_WAVES[values["wave"]],
            route: 0.5 + values["sign"] * depth,
        }

    chosen: dict[str, Any] = dict(plan)
    chosen_score = float("inf")

    def run(values: dict[str, Any], stage: str) -> None:
        nonlocal chosen, chosen_score
        point = attempt(edits_for(values), stage)
        if point is not None and point.score < chosen_score:
            chosen, chosen_score = dict(values), point.score

    for clear in (False, True):
        run({**plan, "clear": clear}, "lfo_route")
    for column in columns[1:]:
        run({**plan, "column": column, "clear": chosen["clear"]}, "lfo_route")

    def measured(values: Mapping[str, Any]) -> ModulationProfile | None:
        for point in reversed(points):
            if point.edits == {
                k: round(v, 6)
                for k, v in edits_for(values).items()
                if k in raw and abs(v - raw[k]) > 0.0002
            }:
                return getattr(point.features, "modulation", None)
        return None

    for _ in range(2):
        profile = measured(chosen)
        if profile is None:
            break
        actual = profile.traces[trace]
        if actual.depth > 0:
            scale = min(4.0, max(0.25, target_depth / actual.depth))
            run({**chosen, "depth": chosen["depth"] * scale}, "lfo_depth")
        if actual.peak_ratio > 0.2 and actual.rate > 0:
            # Correct the normalized rate in log frequency, using the plugin rate curve.
            wanted = float(estimate["rate_hz"]) * rate_hz(chosen["rate"]) / actual.rate
            run({**chosen, "rate": rate_value(wanted)}, "lfo_rate")
    for wave in LFO_WAVES:
        run({**chosen, "wave": wave}, "lfo_wave")
    run({**chosen, "sign": -chosen["sign"]}, "lfo_sign")
    for factor in (0.7, 1.4):
        run({**chosen, "depth": chosen["depth"] * factor}, "lfo_depth_fine")
    for offset in (-0.02, 0.02):
        run({**chosen, "rate": chosen["rate"] + offset}, "lfo_rate_fine")
    return points, trials, {**estimate, "slot": slot, "plan": plan, "chosen": chosen}


def refine(
    baseline: Candidate,
    renderer: MiniFreakRenderer,
    inspection: PatchInspection,
    reference: PhraseFeatures,
    max_trials: int,
    factory: Sequence[PatchInspection],
    evaluate: Callable[[dict[str, float]], Candidate],
    *,
    objective: Objective = DEFAULT_OBJECTIVE,
    modulation_reference: Audio | None = None,
    modulation_weight: float = 0.0,
    modulation_trials: int = 0,
) -> tuple[Candidate, dict[str, float], dict[str, Any]]:
    """Find an edited state, requiring fresh-reopen evidence above measured variation.

    With a reference waveform, a positive weight and trials, the score adds an LFO
    modulation distance and a modulation stage follows the adaptive search.
    """
    phrase = renderer.midi_info
    if phrase is None:
        raise ValueError("MIDI required for refinement")
    config = renderer.config
    spans = phrase.note_spans
    target_modulation = (
        measure_modulation(modulation_reference, config.sample_rate, spans)
        if modulation_reference is not None and modulation_weight > 0
        else None
    )
    metric = PerceptualMetric(
        reference,
        config.sample_rate,
        spans,
        objective,
        modulation=target_modulation,
        modulation_weight=modulation_weight,
    )
    modulated = target_modulation is not None

    def attach(features: PhraseFeatures, audio: Audio) -> PhraseFeatures:
        return (
            with_modulation(features, audio, config.sample_rate, spans) if modulated else features
        )

    if modulated:
        audio, _ = read_wav(baseline.artifacts.wav)
        baseline = replace(baseline, features=attach(baseline.features, audio))
    report: dict[str, Any] = {
        "mode": "adaptive",
        "objective": objective,
        "weights": OBJECTIVES[objective],
        "max_trials": max_trials,
        "modulation": (
            {
                "weight": modulation_weight,
                "trials": modulation_trials,
                "reference": target_modulation.record() if target_modulation else None,
            }
            if modulation_reference is not None
            else None
        ),
        "probe_audio_source": "fresh_reload_of_serialized_state",
        "trials": [],
        "finalists": [],
        "selected_edits": {},
        "baseline_score": metric.score(baseline.features),
    }
    if max_trials == 0:
        report["reason"] = "zero_budget"
        return baseline, {}, report

    def fresh(candidate: Candidate) -> PhraseFeatures:
        rendered = renderer.render(candidate.artifacts.preset)
        expected = candidate.artifacts.settings
        actual = rendered.raw_readback
        if expected.keys() != actual.keys() or any(
            abs(value - actual[key]) > 0.0002 for key, value in expected.items()
        ):
            raise ValueError("Fresh candidate readback mismatch")
        features = usable_features(
            rendered.audio, rendered.sample_rate, reference.frame_count, phrase.note_spans
        )
        return attach(features, rendered.audio[:, : reference.frame_count])

    try:
        fresh_seed = [
            baseline.features,
            fresh(baseline),
            fresh(baseline),
        ]
    except (RuntimeError, OSError, ValueError) as exc:
        report.update(reason="seed_repeat_failed", error=str(exc))
        return baseline, {}, report
    scores = [metric.score(feature) for feature in fresh_seed]
    anchor_score = median(scores)
    floor = max(MIN_FLOOR, max(scores) - min(scores))
    variation = max(float(distance(fresh_seed[0], feature)["score"]) for feature in fresh_seed[1:])
    report.update(seed_repeat_scores=scores, score_floor=floor, seed_variation=variation)

    receipts: dict[tuple[tuple[str, float], ...], dict[str, Any]] = {}

    def probe(edits: Mapping[str, float]) -> PhraseFeatures:
        candidate = evaluate(dict(edits))
        receipts[tuple(sorted(edits.items()))] = candidate.record()
        if candidate.score["score"] is None:
            raise ValueError("Unusable fresh candidate")
        if modulated:
            audio, _ = read_wav(candidate.artifacts.wav)
            return attach(candidate.features, audio)
        return candidate.features

    # The coordinate search keeps its spectral objective and floor; modulation is added after.
    search_metric = metric
    search_floor = floor
    if modulated:
        search_metric = PerceptualMetric(reference, config.sample_rate, spans, objective)
        search_scores = [search_metric.score(feature) for feature in fresh_seed]
        search_floor = max(MIN_FLOOR, max(search_scores) - min(search_scores))
    points, trials, sensitivity = optimize(
        search_axes(inspection, factory),
        inspection.raw_values,
        baseline.features,
        search_metric,
        probe,
        max_trials,
        search_floor,
        variation,
    )
    if target_modulation is not None:
        points = sorted(
            (
                Point(point.edits, metric.score(point.features), point.sensitivity, point.features)
                for point in points
            ),
            key=lambda point: point.score,
        )
        start = Point({}, metric.score(baseline.features), 0.0, baseline.features)
        anchor = points[0] if points and points[0].score + floor < start.score else start
        if modulation_trials > 0:
            extra, stage_trials, estimate = lfo_stage(
                inspection.raw_values,
                anchor,
                target_modulation,
                metric,
                probe,
                modulation_trials,
                floor,
            )
            points = sorted([*points, *extra], key=lambda point: point.score)
            trials = [*trials, *stage_trials]
            report["modulation"]["stage"] = estimate
    for trial in trials:
        key = tuple(sorted(trial["edits"].items()))
        if key in receipts:
            trial["candidate"] = receipts[key]
    report.update(trials=trials, sensitivity=sensitivity)
    best, changes, best_score = baseline, {}, anchor_score
    for point in points[:FINALISTS]:
        row: dict[str, Any] = {"edits": point.edits, "probe_score": point.score}
        report["finalists"].append(row)
        try:
            candidate = evaluate(point.edits)
            if candidate.score["score"] is None:
                raise ValueError("Fresh candidate is unusable")
            candidate_scores = [
                metric.score(fresh(candidate)),
                metric.score(fresh(candidate)),
            ]
            score = median(candidate_scores)
            row.update(fresh_scores=candidate_scores, candidate=candidate.record())
            # Both independent takes must improve beyond measured baseline variation.
            if max(candidate_scores) + floor < anchor_score and score < best_score:
                best, changes, best_score = candidate, point.edits, score
        except (RuntimeError, OSError, ValueError) as exc:
            row.update(error=str(exc))
    report.update(
        selected_edits=changes,
        selected_score=best_score,
        reason="fresh_gain_above_floor" if changes else "no_confirmed_gain",
    )
    return best, changes, report
