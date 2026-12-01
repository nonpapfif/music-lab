"""Evaluate a sealed choice on untouched audio and export reproducible listening files."""

import json
import shutil
import time

import numpy as np
from pedalboard.io import AudioFile

from match_dsp import (
    ENGINES, KNOB_KEYS, MIN_NOTE_RMS, SAMPLE_RATE, DryHost, Extractor, Objective,
    digests, fresh, level, passage_from_manifest, read_full, read_manifest, read_packed, sha256,
    stamps, write_wav,
)
from match_run import atomic_json, atomic_text, now, update_status

EXPORT_DURATION_S = 20.0
LISTEN_GAP_S = 0.65
REOPENS = 3


def read_seal(match):
    path = match / "selection.json"
    expected = (match / "selection.sha256").read_text().strip()
    if sha256(path) != expected:
        raise ValueError("Selection seal does not match its contents")
    selection = json.loads(path.read_text())
    if not selection["never_read_heldout_before_selection"]:
        raise ValueError("Selection does not attest to the fit-only boundary")
    checks = {
        "selected.vstpreset": "selected_vstpreset_sha256",
        "search-freeze.json": "search_freeze_sha256",
        "attempts.ndjson": "attempts_sha256",
        "fit-model.npz": "model_sha256",
    }
    for filename, item in checks.items():
        if sha256(match / filename) != selection[item]:
            raise ValueError(f"Sealed input changed: {filename}")
    return selection, expected, (match / "selected.vstpreset").read_bytes()


def eval_split(path, host, engine, knobs, exact):
    source = read_manifest(path)
    expected_path = path.parent / (path.stem + "-audio") / "target.wav"
    target_path = expected_path.resolve(strict=True)
    if expected_path.absolute() != target_path:
        raise RuntimeError("Split WAV may not resolve outside its explicit destination")
    passage = passage_from_manifest(source)
    target = read_packed(target_path, passage)
    extractor = Extractor(passage)
    target_feature = extractor(target)
    objective = Objective(extractor, target_feature)
    audio, result = [], []
    readbacks = []
    for _ in range(REOPENS):
        rendered, readback = fresh(host, engine, knobs, exact, passage.midi_events, passage.duration)
        rendered_features = extractor(rendered)
        result.append(objective.describe(rendered_features))
        audio.append(rendered)
        readbacks.append(readback)
    if len(set(digests(clip) for clip in audio)) > 1:
        pairwise_scores = []
        for take in range(len(audio) - 1):
            take_obj = Objective(extractor, extractor(audio[take]))
            for comparison in audio[take + 1:]:
                pairwise_scores.append(float(take_obj.distance(extractor(comparison))[0]))
    else:
        pairwise_scores = [0.0] * (REOPENS * (REOPENS - 1) // 2)
    if not all(item == readbacks[0] for item in readbacks):
        raise RuntimeError("Preset readback varied between fresh reopens")
    score_values = [item["score_lower_is_closer"] for item in result]
    summary = {
        "manifest_sha256": sha256(path),
        "split_target_wav_sha256": sha256(target_path),
        "packed_reference_float32_sha256": digests(target),
        "fresh_reopen_count": REOPENS,
        "fresh_reopen_scores_lower_is_closer": score_values,
        "fresh_reopen_score_median": float(np.median(score_values)),
        "candidate_repeat_distance_pairwise": pairwise_scores,
        "preset_readback": readbacks[0],
        "packed_passage": passage.record(),
        "coverage": {
            "windows": len(passage.windows),
            "events": len(passage.events),
            "scored_events": len(passage.notes),
            "scored_distinct_midi": len({note["midi"] for note in passage.notes}),
        },
        "first_fresh_reopen": result[0],
    }
    return target, audio, summary, passage.events


def in_notes(audio, events):
    mask = np.zeros(audio.shape[1], dtype=bool)
    for event in events:
        start = round(event["onset_s"] * SAMPLE_RATE)
        end = round(event["offset_s"] * SAMPLE_RATE)
        if not (0 <= start < end <= len(mask)):
            raise ValueError(f"Listen phrase contains an invalid MIDI span: {event}")
        mask[start:end] = True
    if not np.any(mask):
        raise ValueError("No MIDI notes to level-match")
    return level(audio[:, mask])


def listen_audio(output, target, candidate, midi_events):
    ref_rms = in_notes(target, midi_events)
    cand_rms = in_notes(candidate, midi_events)
    if min(ref_rms, cand_rms) < MIN_NOTE_RMS:
        raise ValueError("Audio too quiet to level-match")
    ref = np.asarray(target * (0.06 / ref_rms), dtype=np.float32)
    cand = np.asarray(candidate * (0.06 / cand_rms), dtype=np.float32)
    maximum = max(float(np.max(np.abs(ref))), float(np.max(np.abs(cand))))
    common = min(1.0, 0.95 / maximum)
    gap = np.zeros((2, round(LISTEN_GAP_S * SAMPLE_RATE)), dtype=np.float32)
    write_wav(output, np.concatenate((ref * common, gap, cand * common), axis=1))
    return {
        "played_order": ["target", "silence", "candidate"],
        "gap_s": LISTEN_GAP_S,
        "level_match": "one constant gain each, RMS measured over union of inferred note spans",
        "target_gain": 0.06 * common / ref_rms,
        "candidate_gain": 0.06 * common / cand_rms,
        "rms_before_matching": [ref_rms, cand_rms],
        "shared_headroom_scale": common,
    }


def write_report_md(path, report):
    selection = report["selection"]
    fit = report["fit"]["fresh_reopen_score_median"]
    heldout = report["heldout"]["fresh_reopen_score_median"]
    parts = ", ".join(
        f"{key} {value:.5f}"
        for key, value in zip(selection["engine_control_labels"], selection["knobs"], strict=True)
    )
    fit_coverage = report["fit"]["coverage"]
    hold_coverage = report["heldout"]["coverage"]
    validation = (
        "Validation coverage is limited."
        if report["validation_status"] == "limited_validation"
        else ""
    )
    result = f"""# Pretender MV 3:29–3:49 · MiniFreak V OSC1

The selected engine was **{selection["engine"]}**. Its three normalized controls were {parts}.

- The search tried {selection["engines_offered"]} MiniFreak V OSC1 engines. It scored
  {selection["engines_with_valid_scores"]} of them. The {selection["total_attempts"]:,} attempts
  yielded {selection["accepted_target_scores"]:,} target scores and
  {selection["failed_attempts"]:,} failed renders in {selection["elapsed_s"] / 60:.1f} minutes.
- The stopping reason was `{selection["stop_reason"]}`. Source, settings, and per-patch scores
  are in the parent run's `match` directory.
- Three fresh instances opened the same preset. The median fit score was **{fit:.4f}**.
  The median held-out score, measured after selection, was **{heldout:.4f}**. Scores closer to
  zero indicate more similar measured features.
- Fitting covered {fit_coverage["windows"]} windows and {fit_coverage["scored_events"]} notes.
  Holdout covered {hold_coverage["windows"]} windows and {hold_coverage["scored_events"]} notes.
  {validation}
- OSC2 output and effects were disabled. Other settings, including the filter, envelopes, and
  modulation, stayed fixed. The target MIDI was estimated from separated audio.
- `listen.wav` plays the separated target followed by the candidate, with RMS aligned over the
  active notes. `heldout-listen.wav` compares the held-out passage.
- The original instrument and patch are unknown. Separation artifacts, estimated notes and the
  single-OSC1 constraint may affect the result. Listening review is unrecorded.
"""
    atomic_text(path, result)


def evaluate_phase(run, match, deadline):
    start = time.monotonic()
    selection, seal, preset = read_seal(match)
    update_status(match, "running", phase="heldout_evaluation", selection_sha256=seal)
    host = DryHost()
    engine, knobs = selection["engine"], selection["knobs"]
    if engine not in ENGINES:
        raise ValueError("Sealed engine outside the frozen domain")
    if selection["normalized_state_keys"] != list(KNOB_KEYS):
        raise ValueError("Sealed control set differs from runtime")
    fit_path = run / "performance/fit.json"
    hold_path = run / "performance/heldout.json"
    freeze = json.loads((match / "search-freeze.json").read_text())
    if (sha256(fit_path) != freeze["fit_manifest_sha256"] or
            sha256(run / "performance/fit-audio/target.wav") != freeze["fit_masked_wav_sha256"]):
        raise RuntimeError("Fit assets changed after search freeze")
    fit_manifest = read_manifest(fit_path)
    hold_manifest = read_manifest(hold_path)
    for a in fit_manifest["windows"]:
        for b in hold_manifest["windows"]:
            if max(a["start_s"], b["start_s"]) < min(a["end_s"], b["end_s"]):
                raise ValueError("Held-out audio overlaps the fit passage")
    fit_wave, fit_takes, fit, _ = eval_split(fit_path, host, engine, knobs, preset)
    hold_wave, hold_takes, hold, hold_events = eval_split(hold_path, host, engine, knobs, preset)
    timeline_path = run / "performance/performance.json"
    timeline = read_manifest(timeline_path)
    notes = timeline["events"]
    midi_path = run / "performance/target.mid"
    if midi_path.read_bytes()[:4] != b"MThd":
        raise ValueError("Timeline MIDI file is missing its standard header")
    source = run / "source/synth209-229.wav"
    reference = read_full(source, EXPORT_DURATION_S)
    candidate, readback = fresh(host, engine, knobs, preset, stamps(notes), EXPORT_DURATION_S)
    if not readback == fit["preset_readback"] == hold["preset_readback"]:
        raise RuntimeError("Full passage preset parameters differ from split evaluations")
    if level(candidate) < MIN_NOTE_RMS:
        raise ValueError("Full candidate audio is effectively silent")
    delivery = run / "delivery"
    delivery.mkdir(exist_ok=True)
    restore = delivery / "selected.vstpreset"
    restore.write_bytes(preset)
    shutil.copyfile(midi_path, delivery / "target.mid")
    write_wav(delivery / "target-raw.wav", reference)
    write_wav(delivery / "candidate-raw.wav", candidate)
    write_wav(delivery / "2nd-pass-fit-raw.wav", fit_takes[1])
    listening = listen_audio(delivery / "listen.wav", reference, candidate, notes)
    listening_holdout = listen_audio(
        delivery / "heldout-listen.wav", hold_wave, hold_takes[0], hold_events
    )
    audio_qa = {}
    for name in ("target-raw.wav", "candidate-raw.wav", "2nd-pass-fit-raw.wav",
                 "listen.wav", "heldout-listen.wav"):
        path = delivery / name
        with AudioFile(str(path)) as wav:
            duration = wav.frames / wav.samplerate
            reopened = wav.read(wav.frames)
            if reopened.shape[0] != 2 or wav.samplerate != SAMPLE_RATE:
                raise RuntimeError(f"Reopened WAV has wrong rate or channels: {name}")
        audio_qa[name] = {
            "sha256": sha256(path), "duration_s": duration,
            "rms": level(reopened), "peak_abs": float(np.max(np.abs(reopened))),
            "samples_outside_unit_range": int(np.count_nonzero(np.abs(reopened) > 1.0)),
            "finite": bool(np.isfinite(reopened).all()),
        }
        if not audio_qa[name]["finite"] or audio_qa[name]["rms"] < MIN_NOTE_RMS:
            raise RuntimeError(f"WAV audio is invalid or effectively silent: {name}")
        if name in ("target-raw.wav", "candidate-raw.wav") and duration != EXPORT_DURATION_S:
            raise RuntimeError(f"Raw WAV is not exactly 20 seconds: {name}")
        if name.endswith("listen.wav") and audio_qa[name]["peak_abs"] > 0.95001:
            raise RuntimeError(f"Level-matched WAV exceeds its headroom ceiling: {name}")
    if sha256(restore) != selection["selected_vstpreset_sha256"]:
        raise RuntimeError("Delivered preset hash differs from the search seal")
    coverage_limited = any(
        value["coverage"]["windows"] < 2 or value["coverage"]["scored_distinct_midi"] < 3
        for value in (fit, hold)
    )
    report = {
        "schema": "minifreak-dry-snippet-delivery/v1",
        "validation_status": "limited_validation" if coverage_limited else "scored_fit_and_holdout",
        "evaluated_utc": now(),
        "deadline_utc": deadline.isoformat(),
        "evaluation_elapsed_s": round(time.monotonic() - start, 3),
        "excerpt_seconds": [209, 229],
        "selection_sha256": seal,
        "selection": selection,
        "fit": fit,
        "heldout": hold,
        "source_audio_sha256": sha256(source),
        "full_timeline_sha256": sha256(timeline_path),
        "timeline_midi_sha256": sha256(midi_path),
        "full_render": {
            "sound": "dry MiniFreak V",
            "rate_hz": SAMPLE_RATE,
            "duration_s": EXPORT_DURATION_S,
            "midi_event_count": len(notes),
            "midi_lowest": min(int(note["midi"]) for note in notes),
            "midi_highest": max(int(note["midi"]) for note in notes),
            "exact_preset_readback": readback,
        },
        "listening_full": listening,
        "listening_heldout": listening_holdout,
        "reopened_audio_qa": audio_qa,
        "external_network_or_model_inference": False,
        "human_listening_assessed": False,
        "original_engine_or_controls_known": False,
        "limitations": [
            "The separated stem may contain leakage and missing partials.",
            "Midi notes, timing and voicing are transcribed estimates.",
            "Dry OSC1 cannot reproduce a multi-layer, wet, or acoustic source exactly.",
            "Distance evaluates fixed audio features and has no perceptual acceptance threshold.",
        ],
    }
    atomic_json(delivery / "report.json", report)
    write_report_md(delivery / "REPORT.md", report)
    deliveries = sorted(path for path in delivery.iterdir() if path.name != "SHA256SUMS")
    checksum_lines = {item.name: sha256(item) for item in deliveries}
    atomic_text(delivery / "SHA256SUMS", "".join(
        f"{digest}  {filename}\n" for filename, digest in checksum_lines.items()
    ))
    for filename, digest in checksum_lines.items():
        if digest != sha256(delivery / filename):
            raise RuntimeError(f"Delivery hash changed while verifying: {filename}")
    update_status(
        match, "completed", phase="delivery_verified", selection_sha256=seal,
        engine=engine, total_attempts=selection["total_attempts"],
        report_sha256=sha256(delivery / "report.json"), delivery_sha256=checksum_lines,
    )
    print("delivery_verified", flush=True)
