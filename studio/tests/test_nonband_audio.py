"""Model-free residual and family-aware note evaluation regression tests."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from acoustic.features import RATE
from acoustic.nonband import pitch_support, residual_notes
from acoustic.note_model import OUTPUT_FRAMES, BasicPitch, NoteSpan


def test_residual_decoder_sustains_weak_frames_and_rejects_short_events() -> None:
    model = object.__new__(BasicPitch)
    activity = np.zeros((1, OUTPUT_FRAMES, 88), dtype=np.float32)
    attacks = np.zeros_like(activity)
    model.session = Mock(run=Mock(return_value=(activity, attacks)))
    # Weak sustained pitch plus a strong transient lasting less than 15 frames.
    activity[0, 16:36, 40] = 0.22
    activity[0, 16:25, 50] = 0.8
    attacks[0, 16, (40, 50)] = 0.8
    audio = np.zeros(RATE)
    assert [n.pitch for n in model.predict(audio)] == [71]
    assert [n.pitch for n in model.predict(audio, family="other")] == [61]
    assert [n.pitch for n in model.predict(audio, family="keys")] == [71]


def test_residual_gate_preserves_distinct_pitch_and_rejects_dominant_core_bleed() -> None:
    t = np.arange(RATE) / RATE
    guitar = np.sin(2 * np.pi * 440 * t)
    pad = 0.04 * guitar + 0.2 * np.sin(2 * np.pi * 261.625565 * t)
    notes = [NoteSpan(69, 0.2, 0.8, 0.9), NoteSpan(60, 0.2, 0.8, 0.8)]
    assert pitch_support(guitar, notes[0]) > 8 * pitch_support(pad, notes[0])
    assert residual_notes(notes, pad, [guitar]) == notes[1:]
    assert residual_notes(notes, pad, []) == notes
    loud_pad = pad + 0.2 * guitar
    assert residual_notes(notes, loud_pad, [guitar]) == notes


def test_analyzer_does_not_turn_quiet_core_bleed_into_residual_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import soundfile as sf

    from acoustic import analyzer

    model = object.__new__(BasicPitch)
    activity = np.zeros((1, OUTPUT_FRAMES, 88), dtype=np.float32)
    attacks = np.zeros_like(activity)
    activity[0, 20:60, 48] = 0.9
    attacks[0, 20, 48] = 0.9
    model.session = Mock(run=Mock(return_value=(activity, attacks)))
    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.touch()
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    monkeypatch.setattr(analyzer, "BasicPitch", Mock(return_value=model))

    t = np.arange(RATE) / RATE
    guitar = 0.2 * np.sin(2 * np.pi * 440 * t)
    mix_path = tmp_path / "mix.wav"
    guitar_path = tmp_path / "guitar.wav"
    residual_path = tmp_path / "other.wav"
    sf.write(guitar_path, guitar, RATE)
    sf.write(residual_path, guitar * 0.03, RATE)
    sf.write(mix_path, guitar * 1.03, RATE)
    result = analyzer.AudioAnalyzer().analyze(
        mix_path,
        tmp_path / "out",
        stems={"other": residual_path, "guitar": guitar_path},
        bpm=120,
        first_downbeat=0,
        backend="auto",
    )
    tracks = {r["name"]: r for r in result["tracks"]}
    assert tracks["other"]["model_notes"] == []
    assert [n["pitch"] for n in tracks["guitar"]["model_notes"]] == [69]
    assert all(not any(p["cells"] or []) for p in result["phrases"] if p["instrument"] == "other")


def test_family_attribution_keeps_distinct_and_independently_labeled_notes() -> None:
    from acoustic.nonband import attribute_notes

    time = np.arange(RATE) / RATE
    tone = np.sin(2 * np.pi * 440 * time)
    note = NoteSpan(69, 0.1, 0.4, 0.8)
    duplicate = NoteSpan(69, 0.12, 0.43, 0.9)
    repeated = NoteSpan(69, 0.5, 0.8, 0.9)
    groups = {
        "strings": ("strings", [duplicate], tone),
        "strings-2": ("strings", [duplicate], tone * 0.1),
        "brass": ("brass", [duplicate, repeated], tone * 0.1),
        "other": ("other", [note, repeated], tone),
    }
    selected = attribute_notes(groups, residual_ratio=0.25)
    assert selected["strings"] == [duplicate]
    assert selected["strings-2"] == [duplicate]  # separate same-family evidence
    assert selected["brass"] == [repeated]
    assert selected["other"] == [repeated]  # weaker brass does not displace residual


@pytest.mark.parametrize(
    ("name", "model_family"),
    [
        ("strings", "strings"),
        ("bowed_strings", "strings"),
        ("brass", "brass"),
        ("woodwind", "woodwind"),
        ("wind", "woodwind"),
    ],
)
def test_named_pitched_stem_routing(name: str, model_family: str) -> None:
    from acoustic.transcription import GridTranscriber

    model = object.__new__(BasicPitch)
    activity = np.zeros((1, OUTPUT_FRAMES, 88), dtype=np.float32)
    attacks = np.zeros_like(activity)
    activity[0, 16:36, 40] = 0.24
    attacks[0, 16, 40] = 0.9
    model.session = Mock(run=Mock(return_value=(activity, attacks)))
    model.predict = Mock(wraps=model.predict)  # type: ignore[method-assign]
    timeline = [
        {
            "bar": 1,
            "start": 0.0,
            "end": 1.0,
            "beats": [0.0, 0.5],
            "cell_starts": [0.0, 0.25, 0.5, 0.75],
        }
    ]
    result = GridTranscriber(model).transcribe(name, "user_supplied", np.zeros(RATE), timeline, 2)
    assert model.predict.call_args.kwargs == {"family": model_family}
    assert result["transcription_backend"] == "basic_pitch_onnx_and_spectrum"
    assert [span["pitch"] for span in result["model_notes"]] == [61]
    assert result["phrases"][0]["instrument"] == name


def test_analyzer_prefers_named_family_without_double_counting_residual(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import soundfile as sf

    from acoustic import analyzer

    model = object.__new__(BasicPitch)
    activity = np.zeros((1, OUTPUT_FRAMES, 88), dtype=np.float32)
    attacks = np.zeros_like(activity)
    activity[0, 20:60, 48] = 0.9
    attacks[0, 20, 48] = 0.9
    model.session = Mock(run=Mock(return_value=(activity, attacks)))
    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.touch()
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    monkeypatch.setattr(analyzer, "BasicPitch", Mock(return_value=model))

    t = np.arange(RATE) / RATE
    pad = 0.2 * np.sin(2 * np.pi * 440 * t)
    core = 0.2 * np.sin(2 * np.pi * 261.625565 * t)
    waves = {"guitar": core, "other": pad, "brass": pad * 0.05, "strings": pad}
    stems = {}
    for name, wave in waves.items():
        path = tmp_path / f"{name}.wav"
        sf.write(path, wave, RATE)
        stems[name] = path
    mix = tmp_path / "mix.wav"
    sf.write(mix, core + pad, RATE)
    result = analyzer.AudioAnalyzer().analyze(
        mix,
        tmp_path / "out",
        stems=stems,
        bpm=120,
        first_downbeat=0,
        backend="auto",
    )
    tracks = {r["name"]: r for r in result["tracks"]}
    assert [n["pitch"] for n in tracks["guitar"]["model_notes"]] == [69]
    assert [n["pitch"] for n in tracks["strings"]["model_notes"]] == [69]
    assert tracks["other"]["model_notes"] == tracks["brass"]["model_notes"] == []
    assert all(
        t["transcription_backend"] == "basic_pitch_onnx_and_spectrum" for t in tracks.values()
    )
    assert {p["instrument"] for p in result["phrases"]} == set(stems)


@pytest.mark.parametrize(
    ("canonical", "alias"),
    [
        ("guitar", "lead-guitar"),
        ("guitar", "rhythm-guitar"),
        ("guitar", "acoustic-guitar"),
        ("guitar", "electric-guitar"),
        ("guitar", "guitars"),
        ("keys", "keyboard"),
        ("keys", "keyboards"),
        ("keys", "piano"),
        ("keys", "electric-piano"),
        ("keys", "digital-piano"),
        ("keys", "organ"),
        ("keys", "harpsichord"),
        ("synth", "synth-lead"),
        ("synth", "synth-pad"),
        ("synth", "synthesizer"),
        ("synth", "synthesiser"),
    ],
)
@pytest.mark.parametrize("nonband", [("other",), ("woodwind",), ("other", "woodwind")])
def test_nonband_gate_uses_transcription_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    canonical: str,
    alias: str,
    nonband: tuple[str, ...],
) -> None:
    import soundfile as sf

    from acoustic import analyzer

    model = object.__new__(BasicPitch)
    activity = np.zeros((1, OUTPUT_FRAMES, 88), dtype=np.float32)
    attacks = np.zeros_like(activity)
    activity[0, 20:60, 48] = 0.9
    attacks[0, 20, 48] = 0.9
    model.session = Mock(run=Mock(return_value=(activity, attacks)))
    checkpoint = tmp_path / "nmp.onnx"
    checkpoint.touch()
    monkeypatch.setattr(analyzer, "MODEL", checkpoint)
    monkeypatch.setattr(analyzer, "BasicPitch", Mock(return_value=model))

    time = np.arange(RATE) / RATE
    core = 0.2 * np.sin(2 * np.pi * 440 * time)
    paths = {name: tmp_path / f"{name}.wav" for name in ("mix", "core", "bleed")}
    sf.write(paths["core"], core, RATE)
    sf.write(paths["bleed"], core * 0.03, RATE)
    sf.write(paths["mix"], core * 1.03, RATE)

    # Exercise prefetched named/residual attribution with a second, unrelated comparator.
    extra = {}
    if len(nonband) > 1:
        extra_path = tmp_path / "decoy.wav"
        sf.write(extra_path, 0.2 * np.sin(2 * np.pi * 261.625565 * time), RATE)
        extra = {"piano-2" if canonical == "guitar" else "guitar-2": extra_path}

    outputs = []
    for name in (canonical, alias):
        stems = {name: paths["core"], **extra, **{part: paths["bleed"] for part in nonband}}
        source = analyzer.AudioAnalyzer().analyze(
            paths["mix"],
            tmp_path / name,
            stems=stems,
            bpm=120,
            first_downbeat=0,
            backend="auto",
            tsumugi_synth=False,
        )
        tracks = {track["name"]: track for track in source["tracks"]}
        assert [note["pitch"] for note in tracks[name]["model_notes"]] == [69]
        assert {phrase["instrument"] for phrase in source["phrases"]} == set(stems)
        outputs.append((tracks[name]["model_notes"], [tracks[part] for part in nonband]))
    assert outputs[0] == outputs[1]
    for part, track in zip(nonband, outputs[0][1]):
        # Synth was not part of the measured guitar/keyboard comparison.
        # If both named and residual candidates are present, the named one wins.
        expected = [69] if canonical == "synth" and part == nonband[-1] else []
        assert [note["pitch"] for note in track["model_notes"]] == expected
