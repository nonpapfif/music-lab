"""Original, deterministic music and negative controls for local audio analysis."""

import json
from pathlib import Path

import mido  # type: ignore[import-untyped]
import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]

from acoustic.features import RATE, Audio, _effects
from acoustic.media import AudioStageError
from audio_analysis import analyze_audio


def tone(pitch: int, seconds: float, amplitude: float = 0.15) -> Audio:
    time = np.arange(round(RATE * seconds)) / RATE
    return amplitude * np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * time)


def test_stems_align_pitch_chords_and_harmony(tmp_path: Path) -> None:
    vocals = np.concatenate([tone(n, 0.5) + tone(n + 4, 0.5, 0.08) for n in [60, 62, 64, 65]])
    piano = tone(48, 2) + tone(52, 2) + tone(55, 2)
    paths = {name: tmp_path / f"{name}.wav" for name in ("vocals", "piano", "song")}
    for name, audio in [("vocals", vocals), ("piano", piano), ("song", vocals + piano)]:
        sf.write(paths[name], audio, RATE)
    dest = tmp_path / "evidence"
    doc = analyze_audio(
        paths["song"], dest, bpm=120, stems={k: paths[k] for k in ("vocals", "piano")}
    )
    assert json.loads((dest / "source.json").read_text()) == doc
    roles = {phrase["role"]: phrase for phrase in doc["phrases"]}
    assert [c[0] for c in roles["melody"]["cells"][::2]] == [60, 62, 64, 65]
    assert [c[0] for c in roles["backing"]["cells"][::2]] == [64, 66, 68, 69]
    assert set(roles["harmony"]["cells"][0]) == {48, 52, 55}
    assert doc["chord_candidates"][0]["symbol"] == "C"
    assert doc["tracks"][0]["events"][2]["start"] == 0.5
    assert all(
        (dest / t["path"]).is_file() and t["origin"] == "user_supplied" for t in doc["tracks"]
    )


@pytest.mark.parametrize("noise", [False, True])
def test_unpitched_material(tmp_path: Path, noise: bool) -> None:
    x = np.random.default_rng(31).normal(0, 0.08, RATE * 2) if noise else np.zeros(RATE * 2)
    path = tmp_path / "dry.flac"
    sf.write(path, x, RATE)
    doc = analyze_audio(path, tmp_path / "result", backend="dsp")
    assert not doc["tracks"][0]["events"]
    assert doc["phrases"][0]["cells"] == (None if noise else [[]] * 8)
    assert bool(doc["uncertain_regions"]) == noise
    assert doc["key_candidate"] is None


def test_tempo_click_track(tmp_path: Path) -> None:
    spacing = round(RATE * 0.6)
    x = np.zeros(spacing * 24)
    click = np.random.default_rng(12).normal(0, 0.2, 300) * np.exp(-np.arange(300) / 80)
    for i in range(24):
        x[i * spacing : i * spacing + 300] = click
    path = tmp_path / "ticks.wav"
    sf.write(path, x, RATE)
    doc = analyze_audio(path, tmp_path / "result", backend="dsp")
    assert abs(doc["tempo"] - 100) <= 1
    assert doc["tempo_source"] == "onset"
    assert abs(doc["timeline"][2]["start"] - 4.8) < 0.05


def test_amplitude_modulation_and_dry_control() -> None:
    carrier = tone(69, 4)
    x = carrier * (1 + 0.5 * np.sin(2 * np.pi * 5 * np.arange(len(carrier)) / RATE))
    assert _effects(x)["amplitude_modulation_hz"] == pytest.approx(5, abs=0.1)
    assert _effects(carrier)["amplitude_modulation_hz"] is None


def test_invalid_audio_surfaces_stage_and_cause(tmp_path: Path) -> None:
    path = tmp_path / "bad.wav"
    path.write_bytes(b"invalid audio")
    with pytest.raises(AudioStageError) as exc:
        analyze_audio(path, tmp_path / "analysis", backend="dsp")
    assert exc.value.stage == "decode"
    assert exc.value.__cause__ is not None


def test_guitar_holds_reattacks_and_partial_beat(tmp_path: Path) -> None:
    x = tone(52, 1.4) + tone(59, 1.4)
    x[round(0.45 * RATE) : round(0.505 * RATE)] = 0
    path = tmp_path / "guitar.wav"
    sf.write(path, x, RATE)
    doc = analyze_audio(path, tmp_path / "out", backend="dsp", stems={"guitar": path}, bpm=120)
    p = doc["phrases"][0]
    assert set(p["cells"][0]) == {52, 59}
    assert set(p["continuations"][1]) == {52, 59}
    assert p["continuations"][2] == []
    assert doc["timeline"][0]["cell_starts"] == [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    assert p["cell_states"][-2:] == ["padding", "padding"]


def test_repeated_hook_ranked_over_equal_level_counterline(tmp_path: Path) -> None:
    hook = [64, 67, 69, 67]
    bars = [[60, 60, 60, 60], hook, [67, 71, 72, 71], [62, 62, 62, 62], hook, [67, 71, 72, 71]]
    # The two distinct neighboring motifs recur in the same order.
    line = np.concatenate([tone(n, 0.5) for bar in bars for n in bar])
    response = np.concatenate(
        [tone(n, 0.5) for bar in range(6) for n in [48, 50 + bar, 53, 55 - bar]]
    )
    paths = {name: tmp_path / f"{name}.wav" for name in ("song", "guitar", "keys")}
    for name, x in [("guitar", line), ("keys", response), ("song", line + response)]:
        sf.write(paths[name], x, RATE)
    doc = analyze_audio(
        paths["song"],
        tmp_path / "result",
        backend="dsp",
        bpm=120,
        stems={n: paths[n] for n in ("guitar", "keys")},
    )
    phrases = {p["id"]: p for p in doc["phrases"]}
    assert phrases["guitar-2"]["role"] == "hook"
    assert phrases["guitar-2"]["ranking_evidence"]["similar_bars"] == [2, 5]
    assert phrases["guitar-2"]["importance"] > phrases["keys-2"]["importance"]
    assert any(s["name"] == "Chorus candidate" for s in doc["sections"])


def test_passage_delay_and_dry_passage(tmp_path: Path) -> None:
    x = np.zeros(4 * RATE)
    for i in range(4):
        p = i * RATE + 2000
        hit = np.random.default_rng(i).normal(0, 0.3, 1000) * np.hanning(1000)
        x[p : p + 1000] = hit
        if i < 2:
            x[p + 4400 : p + 5400] = 0.37 * hit
    path = tmp_path / "fx.wav"
    sf.write(path, x, RATE)
    doc = analyze_audio(path, tmp_path / "result", backend="dsp", bpm=120, first_downbeat=0)
    assert doc["phrases"][0]["effects"]["delay_candidate_ms"] == pytest.approx(200, abs=12)
    assert doc["phrases"][1]["effects"]["delay_candidate_ms"] is None


def test_verified_onnx_detects_real_note_times(tmp_path: Path) -> None:
    from acoustic.note_model import MODEL, BasicPitch

    if not MODEL.is_file():
        pytest.skip("Install the verified Basic Pitch model for the checkpoint integration test")
    pytest.importorskip("onnxruntime")
    expected = [60, 62, 64, 65, 67, 69]
    t = np.arange(RATE // 2) / RATE
    x = np.concatenate([tone(n, 0.5) * np.minimum(1, t * 30) * np.exp(-t * 5) for n in expected])
    detected = BasicPitch().predict(x)
    assert [n.pitch for n in detected] == expected
    for i, note in enumerate(detected):
        assert abs(note.start - 0.5 * i) < 0.05
    path = tmp_path / "keys.wav"
    sf.write(path, x, RATE)
    doc = analyze_audio(path, tmp_path / "out", stems={"keys": path}, bpm=120)
    track = doc["tracks"][0]
    assert track["transcription_backend"] == "basic_pitch_onnx_and_spectrum"
    assert track["model_notes"]
    assert track["events"][0]["method"] == "basic_pitch_with_spectral_agreement"


def test_important_unknown_and_silent_rest(tmp_path: Path) -> None:
    path = tmp_path / "vocals.wav"
    x = np.r_[np.random.default_rng(52).normal(0, 0.12, RATE * 2), np.zeros(RATE * 2)]
    sf.write(path, x, RATE)
    doc = analyze_audio(path, tmp_path / "result", backend="dsp", bpm=120, stems={"vocals": path})
    unknown, rest = doc["phrases"]
    assert unknown["cells"] is None and unknown["review_required"] and unknown["required"]
    assert unknown["importance"] > 0.5 and unknown["confidence"] == 0
    assert rest["importance"] == 0 and not rest["review_required"]


def test_wet_return_not_ranked_as_another_signature_part(tmp_path: Path) -> None:
    pattern = [60, 64, 67, 62]
    sequence = [pattern, [62] * 4, pattern, [64] * 4]
    direct = np.concatenate([tone(n, 0.5) for bar in sequence for n in bar])
    lag = round(RATE * 0.045)
    wet = np.zeros_like(direct)
    for k in range(1, 5):
        wet[k * lag :] += 0.09 ** (0.5 * k) * direct[: -k * lag]
    paths = {n: tmp_path / f"{n}.wav" for n in ("guitar", "return", "song")}
    for name, x in [("guitar", direct), ("return", wet), ("song", direct + wet)]:
        sf.write(paths[name], x, RATE)
    doc = analyze_audio(
        paths["song"],
        tmp_path / "result",
        backend="dsp",
        bpm=120,
        stems={n: paths[n] for n in ("guitar", "return")},
    )
    phrases = {p["id"]: p for p in doc["phrases"]}
    assert phrases["guitar-1"]["required"]
    assert phrases["guitar-1"]["role"] == "hook"
    assert not phrases["return-1"]["required"]
    assert phrases["guitar-1"]["importance"] > phrases["return-1"]["importance"]


def test_auto_prefers_cached_six_source_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from acoustic.media import DemucsSeparator, select_strategy

    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    monkeypatch.setattr("acoustic.media.importlib.util.find_spec", lambda _: True)
    cache = tmp_path / "hub/checkpoints"
    cache.mkdir(parents=True)
    (cache / "5c90dfd2-34c22ccb.th").touch()
    chosen = select_strategy("auto")
    assert isinstance(chosen, DemucsSeparator) and chosen.model == "htdemucs_6s"
    four = select_strategy("demucs")
    assert isinstance(four, DemucsSeparator) and four.model == "htdemucs"


def test_independent_quality_fixture_measures_missed_notes(tmp_path: Path) -> None:
    from acoustic.quality import run

    report = run(tmp_path)
    case = report["cases"]["supplied_dsp"]
    assert case["quantized_pitch_and_onset"]["reference"] == 24
    assert case["quantized_pitch_and_onset"]["f1"] >= 0.95
    assert case["beat_mae_ms"] < 20
    assert case["estimated_beat_count"] == case["reference_beat_count"] == 16
    assert report["cases"]["master_dsp"]["quantized_pitch_and_onset"]["recall"] < 1


@pytest.mark.parametrize("pickup", [False, True])
def test_accented_downbeat_after_leadin_or_pickup(tmp_path: Path, pickup: bool) -> None:
    # One unaccented pickup precedes the first low-register accented downbeat.
    first = 0.70
    x = np.zeros(round((first + 8) * RATE))
    if pickup:
        i = round((first - 0.5) * RATE)
        x[i : i + round(0.15 * RATE)] = tone(76, 0.15, 0.06)
    for beat in range(16):
        i = round((first + beat * 0.5) * RATE)
        t = np.arange(round(0.13 * RATE)) / RATE
        hz = 62 if beat % 4 == 0 else 400
        amplitude = 0.65 if beat % 4 == 0 else 0.12
        x[i : i + len(t)] += amplitude * np.sin(2 * np.pi * hz * t) * np.exp(-t * 23)
    path = tmp_path / "pickup.wav"
    sf.write(path, x, RATE)
    doc = analyze_audio(path, tmp_path / "out", backend="dsp")
    evidence = doc["first_downbeat"]
    assert evidence["seconds"] == pytest.approx(first, abs=0.04)
    assert evidence["method"] == "repeated_meter_accents"
    assert doc["timeline"][0]["kind"] == ("pickup" if pickup else "preroll")
    assert doc["timeline"][0]["start"] == 0
    assert doc["timeline"][1]["start"] == evidence["seconds"]
    assert doc["timeline"][-1]["end"] == pytest.approx(len(x) / RATE)
    if pickup:
        assert any(e["start"] < first - 0.12 for e in doc["tracks"][0]["events"])


def test_downbeat_override_and_unknown_phase(tmp_path: Path) -> None:
    path = tmp_path / "pad.wav"
    sf.write(path, tone(69, 4), RATE)
    original = analyze_audio(path, tmp_path / "auto", backend="dsp", bpm=120)
    assert original["first_downbeat"]["uncertain"]
    manual = analyze_audio(path, tmp_path / "manual", backend="dsp", bpm=120, first_downbeat=2.13)
    assert manual["first_downbeat"]["method"] == "user"
    assert [bar["kind"] for bar in manual["timeline"]] == ["pickup", "pickup", "measure"]
    assert manual["timeline"][-1]["cell_starts"][0] == 2.13
    with pytest.raises(ValueError, match="first_downbeat"):
        analyze_audio(path, tmp_path / "bad", backend="dsp", first_downbeat=4.0)


def test_structural_boundaries_with_ornament_and_changing_holds(tmp_path: Path) -> None:
    # ABAB, four bars each; identical loudness and register overlap.
    cells = []
    for bar in range(16):
        is_b = bar // 4 % 2 == 1
        pitches = [50, 57, 53, 58] if is_b else [60, 64, 67, 64]
        if bar >= 8 and bar % 4 == 2:
            pitches[2] += 2
        if is_b:
            cells.extend([tone(pitches[0], 1), tone(pitches[2], 1)])
        else:
            cells.extend([tone(n, 0.5) for n in pitches])
    x = np.concatenate(cells)
    path = tmp_path / "theme.wav"
    sf.write(path, x, RATE)
    d = analyze_audio(path, tmp_path / "result", backend="dsp", bpm=120, first_downbeat=0)
    sections = d["sections"]
    boundaries = {p["start_bar"] for p in sections}
    assert {1, 5, 9, 13}.issubset(boundaries)
    assert len(sections) <= 6
    assert any(p["evidence"]["similar_passages"] for p in sections)


def test_sixteenth_motif_and_quantized_source_midi(tmp_path: Path) -> None:
    expected = [60, 64, 67, 65, 62, 69, 67, 64]
    # Keep an exact integer sample boundary while retaining a 120 BPM source clock.
    x = np.concatenate([tone(n, 0.125) for n in expected])
    path = tmp_path / "motion.wav"
    sf.write(path, x, RATE)
    fine = analyze_audio(
        path,
        tmp_path / "fine",
        backend="dsp",
        bpm=120,
        first_downbeat=0,
        steps_per_beat=4,
        stems={"guitar": path},
    )
    coarse = analyze_audio(
        path,
        tmp_path / "coarse",
        backend="dsp",
        bpm=120,
        first_downbeat=0,
        steps_per_beat=2,
        stems={"guitar": path},
    )
    track = fine["tracks"][0]
    assert [c[0] for c in fine["phrases"][0]["cells"][:8]] == expected
    assert len(coarse["timeline"][0]["cell_starts"]) == 4
    assert len(fine["timeline"][0]["cell_starts"]) == 8
    assert track["midi_kind"] == "quantized_source_candidates"
    midi = mido.MidiFile(tmp_path / "fine" / track["midi_path"])
    clock = 0.0
    attacks = []
    for msg in midi:
        clock += msg.time
        if msg.type == "note_on" and msg.velocity:
            attacks.append((msg.note, clock))
    assert [n for n, _ in attacks] == expected
    assert [t for _, t in attacks] == pytest.approx([i * 0.125 for i in range(8)], abs=0.001)


def test_raw_source_midi_preserves_offgrid_onset(tmp_path: Path) -> None:
    from acoustic.note_model import MODEL

    if not MODEL.is_file():
        pytest.skip("Requires verified Basic Pitch checkpoint")
    pytest.importorskip("onnxruntime")
    path = tmp_path / "pluck.wav"
    x = np.r_[np.zeros(round(0.18 * RATE)), tone(64, 0.6), np.zeros(round(0.23 * RATE))]
    sf.write(path, x, RATE)
    doc = analyze_audio(path, tmp_path / "out", stems={"guitar": path}, bpm=120, first_downbeat=0)
    track = doc["tracks"][0]
    assert track["midi_kind"] == "raw_model_spans"
    note = next(n for n in track["model_notes"] if n["pitch"] == 64)
    midi = mido.MidiFile(tmp_path / "out" / track["midi_path"])
    clock = 0.0
    events = []
    for msg in midi:
        clock += msg.time
        if msg.type in {"note_on", "note_off"} and msg.note == 64:
            events.append(clock)
    assert events == pytest.approx([note["start"], note["end"]], abs=0.001)
    assert midi.length == pytest.approx(len(x) / RATE, abs=0.001)


def test_drum_source_midi_uses_gm_channel(tmp_path: Path) -> None:
    path = tmp_path / "kick.wav"
    t = np.arange(round(0.25 * RATE)) / RATE
    x = np.r_[0.6 * np.sin(2 * np.pi * 62 * t) * np.exp(-t * 40), np.zeros(round(0.25 * RATE))]
    sf.write(path, x, RATE)
    doc = analyze_audio(
        path,
        tmp_path / "out",
        stems={"drums": path},
        bpm=120,
        first_downbeat=0,
        backend="dsp",
        steps_per_beat=1,
    )
    midi = mido.MidiFile(tmp_path / "out" / doc["tracks"][0]["midi_path"])
    assert [(m.channel, m.note) for m in midi if m.type == "note_on"] == [(9, 36)]


def test_busy_bass_requires_skill_and_changes_live_arrangement(tmp_path: Path) -> None:
    from engine import arrange

    path = tmp_path / "bass.wav"
    jumps = np.concatenate([tone(n, 0.125) for n in [40, 52] * 4])
    x = np.r_[tone(40, 1.0), jumps]
    sf.write(path, x, RATE)
    doc = analyze_audio(
        path, tmp_path / "out", backend="dsp", bpm=240, first_downbeat=0, stems={"bass": path}
    )
    easy, hard = doc["phrases"]
    assert easy["level"] == 1
    assert hard["level"] >= 4 and hard["difficulty_evidence"]["quick_register_shifts"] >= 6
    template = {
        "id": "Bass",
        "instrument": "bass",
        "roles": ["bass"],
        "range": [28, 72],
        "polyphony": 1,
        "simplify": True,
    }
    novice = arrange(doc, {"name": "Novice", "players": [{**template, "level": 1}]})
    expert = arrange(doc, {"name": "Expert", "players": [{**template, "level": 5}]})
    assert expert[1]["status"] == "assigned" and expert[1]["cells"] == hard["cells"]
    assert novice[1]["status"] == "assigned" and novice[1]["cells"] != hard["cells"]
    assert sum(bool(c) for c in novice[1]["cells"]) < sum(bool(c) for c in hard["cells"])


def test_optional_runtime_selected_only_for_eligible_track(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from acoustic import analyzer

    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.write_bytes(b"bad weights")
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    monkeypatch.setattr(analyzer.importlib.util, "find_spec", lambda name: None)
    path = tmp_path / "voice.wav"
    sf.write(path, tone(60, 1.0), RATE)
    d = analyze_audio(path, tmp_path / "baseline", stems={"guitar": path}, bpm=120)
    assert (
        d["note_model_status"] == "runtime_absent"
        and d["tracks"][0]["transcription_backend"] == "dsp"
    )
    monkeypatch.setattr(analyzer.importlib.util, "find_spec", lambda name: object())
    d = analyze_audio(path, tmp_path / "voice", stems={"vocals": path}, bpm=120)
    assert d["note_model_status"] == "no_eligible_instrument"
    with pytest.raises(ValueError, match="checksum mismatch"):
        analyze_audio(path, tmp_path / "invalid", stems={"guitar": path}, bpm=120)
