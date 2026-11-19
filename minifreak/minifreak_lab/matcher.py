"""Match an aligned reference WAV with editable MiniFreak V presets."""

import argparse
import fcntl
import json
import math
import random
import secrets
import shutil
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import BadZipFile

import numpy as np

from .__main__ import output_directory, write_json
from .experiments import sha
from .match_features import CLIP_PEAK, WEIGHTS, Audio, PhraseFeatures, distance, measure, read_wav
from .match_midi import read_midi
from .match_render import (
    MiniFreakRenderer,
    PatchInspection,
    RenderConfig,
    SilentRenderError,
    write_raw_wav,
)
from .presets import LIBRARY, catalog, digest, resolve_preset

CACHE_FORMAT = "minifreak-lab.match-render.v1"
REPORT_FORMAT = "minifreak-lab.match.v1"
FACTORY_COUNT = 48
SHORTLIST_COUNT = 3
RELOAD_COUNT = 3
RELOAD_DISTANCE_FLOOR = 0.005
TUNING_RADII = {
    "Vcf_Cutoff": 0.25,
    "Env_Attack": 0.20,
    "Env_Release": 0.24,
    "Vcf_Resonance": 0.20,
    "Env_Decay": 0.20,
    "Env_Sustain": 0.24,
}
FX_RADIUS = 0.24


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
        modules = ("match_render.py", "match_midi.py", "audio.py", "presets.py")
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
                result = self.renderer.render(source, edits=edits)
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


def _search(
    cache: RenderCache,
    baseline: Candidate,
    inspection: PatchInspection,
    reference: PhraseFeatures,
    max_trials: int,
) -> tuple[Candidate, dict[str, float], dict[str, Any]]:
    source = baseline.artifacts.preset
    trials: list[dict[str, Any]] = []
    domains = {
        key: (inspection.parameters[key], fraction)
        for key, fraction in TUNING_RADII.items()
        if key in inspection.parameters
    }
    prominences = []
    for slot in inspection.fx_slots:
        if (
            not slot.enabled
            or (slot.wet is None and slot.time is None)
            or len(trials) >= max_trials
        ):
            continue
        edits = {f"FX{slot.slot}_Enable": 0.0}
        trial: dict[str, Any] = {"kind": "fx_mute_probe", "slot": slot.slot, "edits": edits}
        trials.append(trial)
        try:
            probe = _evaluate(cache, source, edits, reference)
            trial.update(probe.record())
            # A silent probe means the original effect supplied all measurable output.
            if probe.features.peak < CLIP_PEAK:
                effect_distance = distance(baseline.features, probe.features)["score"]
                trial["distance_from_a"] = effect_distance
                prominences.append((effect_distance, slot))
        except SilentRenderError:
            trial.update({"status": "silence", "distance_from_a": 1.0})
            prominences.append((1.0, slot))
        except (OSError, RuntimeError, ValueError) as exc:
            trial["error"] = str(exc)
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
    best = baseline
    best_edits: dict[str, float] = {}
    seen: set[tuple[tuple[str, float], ...]] = {()}
    changes_by_axis: dict[str, float] = {}
    for pass_number, step in enumerate((0.55, 0.25, 0.12), 1):
        starting_score = best.score["score"]
        axes = list(domains)
        if pass_number > 1:
            axes.sort(key=lambda key: -changes_by_axis.get(key, 0.0))
        for key in axes:
            if len(trials) >= max_trials:
                break
            anchor = best_edits.copy()
            previous_score = best.score["score"]
            param, radius = domains[key]
            initial = anchor.get(key, param.value)
            for offset in (-step * radius, step * radius):
                if len(trials) >= max_trials:
                    break
                value = round(
                    min(
                        bounds[key]["local_maximum"],
                        max(bounds[key]["local_minimum"], initial + offset),
                    ),
                    6,
                )
                if math.isclose(value, initial, abs_tol=0.0002):
                    continue
                edits = {**anchor, key: value}
                if math.isclose(value, param.value, abs_tol=0.0002):
                    edits.pop(key)
                signature = tuple(sorted(edits.items()))
                if signature in seen:
                    continue
                seen.add(signature)
                trial = {"kind": "tuning", "pass": pass_number, "parameter": key, "edits": edits}
                trials.append(trial)
                try:
                    candidate = _evaluate(cache, source, edits, reference)
                    trial.update(candidate.record())
                except SilentRenderError:
                    trial["status"] = "silence"
                    continue
                except (OSError, RuntimeError, ValueError) as exc:
                    trial["error"] = str(exc)
                    continue
                score = candidate.score["score"]
                if score is not None and score + 0.0001 < best.score["score"]:
                    best, best_edits = candidate, edits
            changes_by_axis[key] = max(
                changes_by_axis.get(key, 0.0), previous_score - best.score["score"]
            )
        if best.score["score"] == starting_score or len(trials) >= max_trials:
            break
    return (
        best,
        best_edits,
        {
            "method": "bounded coordinate search",
            "max_trials": max_trials,
            "parameter_bounds": bounds,
            "prominent_effect": prominent_slot,
            "trials": trials,
        },
    )


def _verify(
    output: Path,
    label: str,
    candidate: Candidate,
    renderer: MiniFreakRenderer,
    reference: PhraseFeatures,
    edits: Mapping[str, float],
) -> dict[str, Any]:
    final = output / f"{label}.vstpreset"
    shutil.copyfile(candidate.artifacts.preset, final)
    before = output / f"reloads/{label}-before.wav"
    shutil.copyfile(candidate.artifacts.wav, before)
    phrase = renderer.midi_info
    if phrase is None:
        raise RuntimeError("MIDI performance was not loaded")
    repeats: list[dict[str, Any]] = []
    measured = []
    expected = candidate.artifacts.settings
    settings = output / f"{label}-settings.json"
    write_json(settings, {"requested_edits": dict(edits), "render_readback": expected})
    for index in range(RELOAD_COUNT):
        started = time.monotonic()
        try:
            rendered = renderer.render(final)
            if abs(rendered.audio.shape[1] - reference.frame_count) > 1:
                raise RuntimeError("Reloaded render did not match the comparison timeline")
        except SilentRenderError:
            repeats.append({"status": "silence", "elapsed_seconds": time.monotonic() - started})
            continue
        except (OSError, RuntimeError, ValueError) as exc:
            repeats.append({"error": str(exc), "elapsed_seconds": time.monotonic() - started})
            continue
        path = output / (f"{label}.wav" if index == 0 else f"reloads/{label}-{index + 1}.wav")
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
            _align(rendered.audio, reference.frame_count), rendered.sample_rate, phrase.note_spans
        )
        measured.append(features)
        usable = features.status == "ok" and features.peak < CLIP_PEAK
        repeats.append(
            {
                "file": str(path.relative_to(output)),
                "sha256": sha(path),
                "elapsed_seconds": time.monotonic() - started,
                "state_mismatches": mismatches,
                "audio": features.summary(),
                "reference_distance": distance(reference, features) if usable else None,
                "pre_save_distance": (distance(candidate.features, features) if usable else None),
            }
        )
    varied = [
        distance(a, b)["score"]
        for a, b in combinations(measured, 2)
        if a.status == b.status == "ok" and max(a.peak, b.peak) < CLIP_PEAK
    ]
    limit = max(RELOAD_DISTANCE_FLOOR, 1.25 * max(varied, default=0.0))
    scores = [r["reference_distance"]["score"] for r in repeats if r.get("reference_distance")]
    passed = all(
        not row.get("state_mismatches")
        and row.get("pre_save_distance") is not None
        and row["pre_save_distance"]["score"] <= limit
        for row in repeats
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
        "reload_distance_limit": limit,
        "reload_validation_passed": passed,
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
    max_trials: int = 24,
    blind_seed: int | None = None,
) -> str:
    if max_trials < 0 or (presets and factory_list is not None):
        raise ValueError("Use one factory selection and a nonnegative trial budget")
    if tail_seconds is not None and (not math.isfinite(tail_seconds) or tail_seconds < 0):
        raise ValueError("Tail duration must be nonnegative and finite")
    if target.suffix.lower() != ".wav" or midi.suffix.lower() not in {".mid", ".midi"}:
        raise ValueError("Expected a WAV reference and a Standard MIDI File")
    target, midi = target.expanduser().resolve(), midi.expanduser().resolve()
    candidates = _factory_candidates(presets, factory_list)
    output = output_directory(destination)
    started = time.monotonic()
    report: dict[str, Any] = {
        "format": REPORT_FORMAT,
        "status": "failed",
        "feature_weights": WEIGHTS,
        "factory_candidates": [],
        "shortlist": [],
        "listening_status": "not_reviewed",
    }
    cache: RenderCache | None = None
    verification_renders = 0
    verification_seconds = 0.0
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
            cache = RenderCache(cache_path, renderer, config, midi_sha256)
            ranked = []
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
                    ranked.append((candidate.score["score"], row, candidate, source))
                except SilentRenderError:
                    row["status"] = "silence"
                except BadZipFile as exc:
                    row.update({"status": "invalid_preset", "error": str(exc)})
                except (OSError, RuntimeError, ValueError) as exc:
                    row.update({"status": "render_failed", "error": str(exc)})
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
            for rank, (_, row, candidate, _) in enumerate(ranked[:SHORTLIST_COUNT], 1):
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
            _, source_row, baseline, source = ranked[0]
            source_copy = inputs / f"source{source.suffix or '.native'}"
            shutil.copyfile(source, source_copy)
            report["selected_source"] = {**source_row, "copy": str(source_copy.relative_to(output))}
            revised, edits, tuning = _search(
                cache,
                baseline,
                renderer.inspect(baseline.artifacts.preset),
                reference,
                max_trials,
            )
            report["tuning"] = tuning
            (output / "reloads").mkdir()
            for label, candidate, changes in (("A", baseline, {}), ("B", revised, edits)):
                verified = _verify(output, label, candidate, renderer, reference, changes)
                report[label] = verified
                verification_renders += len(verified["fresh_reloads"])
                verification_seconds += sum(
                    item["elapsed_seconds"] for item in verified["fresh_reloads"]
                )
            a, b = report["A"], report["B"]
            validated = a["reload_validation_passed"] and b["reload_validation_passed"]
            report["comparison"] = {
                "b_has_parameter_edits": bool(edits),
                "b_below_a_reload_range": (
                    validated and b["reference_score_range"][1] < a["reference_score_range"][0]
                ),
                "a_reference_score_median": a["reference_score_median"],
                "b_reference_score_median": b["reference_score_median"],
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
    parser.add_argument("--max-trials", type=int, default=24, help="Maximum B probes and trials")
    parser.add_argument("--blind-seed", type=int, help="Optional repeatable A/B shuffle")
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
            blind_seed=args.blind_seed,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{status} {args.output / 'manifest.json'}")
    return 0 if status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
