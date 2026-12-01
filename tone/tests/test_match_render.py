import struct
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock, PropertyMock, call, patch

import numpy as np
from numpy.typing import NDArray
from pedalboard.io import AudioFile

from minifreak_lab.audio import snapshot
from minifreak_lab.match_midi import MidiPhrase, read_midi
from minifreak_lab.match_render import (
    MiniFreakRenderer,
    RenderConfig,
    _unchanged_settings,
    write_raw_wav,
)
from minifreak_lab.presets import (
    LIBRARY,
    PLUGIN,
    Preset,
    read_preset,
    resolve_preset,
    unwrap_vstpreset,
    wrap_vstpreset,
)
from tests.test_presets import fixture


def _midi(*tracks: bytes, division: int = 480) -> bytes:
    header = b"MThd" + struct.pack(">IHHH", 6, int(len(tracks) > 1), len(tracks), division)
    return header + b"".join(b"MTrk" + struct.pack(">I", len(track)) + track for track in tracks)


def _fixture_with_fields(fields: dict[str, float]) -> bytes:
    tail = b" 0 0\xff\x00opaque"
    native = fixture().replace(b"66 4 0 0 0 ", f"66 {4 + len(fields)} 0 0 0 ".encode())
    entries = "".join(f" {len(name)} {name} {value}" for name, value in fields.items())
    return native.removesuffix(tail) + entries.encode() + tail


class DerivedMacroSettingsTests(unittest.TestCase):
    new_names = (
        "__Macro1", "__Macro2", "__Macro3", "__Macro4", "Macro3_TotalValue1", "Macro4_TotalValue12",
    )

    def test_cutoff_edit_allows_derived_macro_values(self) -> None:
        before = Preset.parse(fixture())
        edits = {"Vcf_Cutoff": 0.25}
        for name in (*self.new_names, "Macro1_Amount1", "Macro2_BaseValue0"):
            with self.subTest(name=name):
                after = replace(before, values={**before.values, **edits, name: 0.25})
                _unchanged_settings(before, after, edits)
                changed = replace(after, values={**after.values, name: 0.75})
                _unchanged_settings(after, changed, edits)
                _unchanged_settings(changed, before, edits)

    def test_reopen_allows_legacy_derived_names_and_normal_saved_value_tolerance(self) -> None:
        before = Preset.parse(fixture())
        values = {**before.values, "__Macro1": 0.2}
        saved = replace(before, values=values)
        reopened = replace(saved, values={**values, "__Macro1": 0.2000001, "Macro1_Amount1": 0.5})
        _unchanged_settings(saved, reopened, {})

    def test_reopen_rejects_changed_added_and_removed_derived_settings(self) -> None:
        def vst(name: str, value: float | None) -> bytes:
            native = fixture() if value is None else _fixture_with_fields({name: value})
            return wrap_vstpreset(native, b"VST3" + bytes(44))

        renderer = MiniFreakRenderer.__new__(MiniFreakRenderer)
        renderer.config = RenderConfig(tail_seconds=0)
        renderer.plugin_version = "test"
        phrase = MidiPhrase((), (), 0.01)
        audio = np.full((2, 480), 0.1, dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source.vstpreset"
            for name in self.new_names:
                for old, new in ((0.25, 0.75), (None, 0.75), (0.25, None)):
                    saved, restored = vst(name, old), vst(name, new)
                    source.write_bytes(saved)
                    original = Mock(preset_data=saved, return_value=audio)
                    reopened = Mock(preset_data=restored, return_value=audio)
                    error = f"changed unedited setting {name}: {old} -> {new}"
                    with (
                        self.subTest(path="candidate", name=name, old=old, new=new),
                        patch.object(renderer, "_load", side_effect=(original, reopened)),
                        self.assertRaisesRegex(RuntimeError, error),
                    ):
                        renderer.render_candidate(source, phrase)
                    for suffix in (".vstpreset", ".mnfx"):
                        output = Path(temp) / f"{name}-{old}-{new}{suffix}"
                        with (
                            self.subTest(path=suffix, name=name, old=old, new=new),
                            patch.object(renderer, "_load", side_effect=(original, reopened)),
                        ):
                            with self.assertRaisesRegex(RuntimeError, error):
                                renderer.export_preset(source, {}, output)
                            self.assertFalse(output.exists())

    def test_legacy_vst_load_can_add_missing_state(self) -> None:
        template = b"VST3" + bytes(44)
        audio = np.full((2, 480), 0.1, dtype=np.float32)
        defaults = {f"FX{slot}_{key}": 0.0 for slot in (1, 2, 3) for key in ("Type", "Enable")}
        legacy = Preset.parse(_fixture_with_fields(defaults))
        expanded = Preset.parse(_fixture_with_fields({**defaults, "MxCtrl_Dest_3": 0.0}))
        definitions = {f"FX{slot}_Type": {"items": ["Off"], "versions": {}} for slot in (1, 2, 3)}

        def load_host(_: str) -> Mock:
            cutoff = Mock(raw_value=None)
            plugin = Mock(preset_data=template, parameters={"cutoff": cutoff}, return_value=audio)
            plugin.name = "MiniFreak V"

            def sync(*written: bytes) -> bytes:
                if written:
                    state = Preset.parse(unwrap_vstpreset(plugin.preset_data))
                    if "MxCtrl_Dest_3" not in state.values:
                        state = expanded.change({"Vcf_Cutoff": state.values["Vcf_Cutoff"]})
                    if cutoff.raw_value is not None:
                        state = state.change({"Vcf_Cutoff": cutoff.raw_value})
                    plugin.preset_data = wrap_vstpreset(state.data, template)
                return b""

            type(plugin).raw_state = PropertyMock(side_effect=sync)
            return plugin

        renderer = MiniFreakRenderer.__new__(MiniFreakRenderer)
        renderer.config = RenderConfig(tail_seconds=0)
        renderer.plugin_path = Path("test.vst3")
        renderer.plugin_version = "test"
        renderer._engine_domains = {}
        phrase = MidiPhrase((), (), 0.01)
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("minifreak_lab.match_render.load_plugin", side_effect=load_host),
            patch("minifreak_lab.match_render.parameter_definitions", return_value=definitions),
            patch.object(renderer, "_check_loaded_engines"),
            patch.object(renderer, "_inspect_oscillators", return_value=()),
        ):
            root = renderer._resources = Path(temp)
            (root / "screens").mkdir()
            for name in ("minifreak_vst_params.xml", "minifreak_internal_params.xml",
                         "minifreak_fx_presets_params.xml", "screens/synth.xml"):
                (root / name).write_text("<root/>", encoding="utf-8")
            source = root / "legacy.vstpreset"
            source.write_bytes(wrap_vstpreset(legacy.data, template))
            for edits in ({}, {"Vcf_Cutoff": 0.37}):
                expected = {**expanded.values, **edits}
                for render in (renderer.render, renderer.render_candidate):
                    with self.subTest(path=render.__name__, edits=edits):
                        rendered = render(source, phrase, edits=edits)
                        self.assertEqual(rendered.raw_readback, expected)
                        np.testing.assert_array_equal(rendered.audio, audio)
                with self.subTest(path="inspect", edits=edits):
                    already_saved = root / "inspect.vstpreset"
                    already_saved.write_bytes(wrap_vstpreset(legacy.change(edits).data, template))
                    self.assertEqual(renderer.inspect(already_saved).raw_values, expected)
                for suffix in (".vstpreset", ".mnfx"):
                    with self.subTest(path="export", suffix=suffix, edits=edits):
                        output = root / f"output-{bool(edits)}{suffix}"
                        self.assertEqual(renderer.export_preset(source, edits, output), expected)
                        self.assertEqual(renderer.inspect(output).raw_values, expected)
            self.assertNotIn("MxCtrl_Dest_3", read_preset(source).values)

    def test_cutoff_edit_still_protects_saved_macro_controls_and_other_names(self) -> None:
        for name in (
            "__Macro0", "__Macro5", "__Macro10", "__Macro1Extra", "Macro3_BaseValue1",
            "Macro4_TotalValue", "Macro4_TotalValue_1", "Macro5_TotalValue1", "Macro3_Amount1",
            "Macro1_Value", "Macro2_Value", "Macro1_Amount_0", "Macro4_Amount_1",
            "Macro1_Dest_0", "Macro4_Dest_1",
        ):
            with self.subTest(name=name):
                preset = Preset.parse(fixture())
                before = replace(preset, values={**preset.values, name: 0.25})
                after = replace(before, values={**before.values, name: 0.75, "Vcf_Cutoff": 0.25})
                with self.assertRaisesRegex(RuntimeError, f"changed unedited setting {name}:"):
                    _unchanged_settings(before, after, {"Vcf_Cutoff": 0.25})


class MidiAndAudioTests(unittest.TestCase):
    def test_candidate_renders_the_new_instance_even_with_identical_parameter_readback(
        self,
    ) -> None:
        renderer = MiniFreakRenderer.__new__(MiniFreakRenderer)
        renderer.config = RenderConfig(tail_seconds=0)
        renderer.plugin_version = "4.0.2.6369"
        preset = Path("source.mnfx")
        phrase = MidiPhrase((), (), 0.01)

        for edits in ({}, {"Vcf_Cutoff": 0.37}):
            with self.subTest(edits=edits):
                native = Preset.parse(fixture()).change(edits)
                vst = wrap_vstpreset(native.data, b"VST3" + bytes(44))
                transient_audio = np.full((2, 480), 0.1, dtype=np.float32)
                reopened_audio = np.full((2, 480), 0.2, dtype=np.float32)
                original = Mock(preset_data=vst, return_value=transient_audio)
                reopened = Mock(preset_data=vst, return_value=reopened_audio)
                with patch.object(renderer, "_load", side_effect=(original, reopened)) as load:
                    candidate = renderer.render_candidate(preset, phrase, edits=edits)
                self.assertEqual(load.call_args_list, [call(preset, edits), call(vst, {})])
                original.assert_not_called()
                reopened.assert_called_once()
                self.assertEqual(candidate.preset_state, vst)
                self.assertEqual(candidate.raw_readback, native.values)
                np.testing.assert_array_equal(candidate.audio, reopened_audio)

    def test_tracks_tempo_running_status_and_sustain(self) -> None:
        conductor = bytes.fromhex("00 ff 51 03 07 a1 20 83 60 ff 51 03 0f 42 40 00 ff 2f 00")
        performance = bytes.fromhex(
            "00 c2 04 60 92 3c 74 00 40 6a 00 40 00 81 10 e2 00 60"
            "81 70 b2 40 7f 78 82 3c 31 78 b2 40 00 81 70 ff 2f 00"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "performance.mid"
            path.write_bytes(_midi(conductor, performance))
            midi = read_midi(path)
        self.assertEqual(midi.ignored_initial_program_changes, 1)
        self.assertEqual(
            midi.events[:3], ((b"\x92\x3ct", 0.1), (b"\x92@j", 0.1), (b"\x92@\x00", 0.1))
        )
        self.assertEqual(midi.events[3], (b"\xe2\x00`", 0.25))
        self.assertEqual(midi.events[5], (b"\x82\x3c1", 0.75))
        self.assertEqual(midi.note_spans, ((0.1, 1.0),))
        self.assertEqual(midi.duration_seconds, 1.5)

    def test_smpte_frames_and_program_change_diagnostic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "video.mid"
            path.write_bytes(
                _midi(bytes.fromhex("18 90 3c 64 30 80 3c 00 00 ff 2f 00"), division=0xE818)
            )
            midi = read_midi(path)
            self.assertAlmostEqual(midi.note_spans[0][0], 1 / 24)
            self.assertAlmostEqual(midi.note_spans[0][1], 1 / 8)
            path.write_bytes(_midi(bytes.fromhex("00 90 3c 64 10 c0 05 10 80 3c 00 00 ff 2f 00")))
            with self.assertRaisesRegex(ValueError, "changes programs"):
                read_midi(path)

    def test_write_raw_float_wav_preserves_amplitude_and_stereo(self) -> None:
        audio = np.array([[1.25, -0.75, 0.3528412], [-1.75, 0.5, -0.9823728]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.wav"
            write_raw_wav(path, audio, 48000)
            with AudioFile(str(path)) as wav:
                self.assertEqual(wav.samplerate, 48000)
                np.testing.assert_array_equal(wav.read(wav.frames), audio)


@unittest.skipUnless(PLUGIN.exists() and LIBRARY.is_dir(), "Requires the local MiniFreak V")
class MiniFreakPhraseIntegrationTests(unittest.TestCase):
    def test_candidate_audio_matches_an_independent_open_of_its_exact_bytes(self) -> None:
        from pedalboard import load_plugin  # type: ignore[attr-defined]

        renderer = MiniFreakRenderer(config=RenderConfig(tail_seconds=0.15))
        source = resolve_preset("Default")
        phrase = MidiPhrase(((b"\x90\x45p", 0.1), (b"\x80\x45\x00", 0.8)), ((0.1, 0.8),), 0.85)
        edits = {"Osc2_Type": 6 / 29, "Osc2_Volume": 0.75, "Vcf_Cutoff": 0.62}
        candidate = renderer.render_candidate(source, phrase, edits=edits)
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / "candidate.vstpreset"
            saved.write_bytes(candidate.preset_state)
            reopened = renderer.render(saved, phrase)
            repeat = renderer.render(saved, phrase)
            expected = read_preset(saved)
            plugin: Any = load_plugin(str(PLUGIN))
            plugin.load_preset(str(saved))
            plugin.raw_state = plugin.raw_state
            loaded = snapshot(plugin)
            self.assertEqual(loaded.name, expected.name)
            for control, value in expected.values.items():
                with self.subTest(control=control):
                    self.assertIn(control, loaded.values)
                    self.assertAlmostEqual(loaded.values[control], value, delta=0.0002)
            direct_audio = plugin(
                list(phrase.events), duration=1.0, sample_rate=48000, buffer_size=512, reset=True
            )
            self.assertEqual(direct_audio.shape, (2, 48000))
            self.assertTrue(np.isfinite(direct_audio).all())
            peak = float(np.max(np.abs(direct_audio)))
            self.assertGreater(peak, 1e-7)
            self.assertLess(peak, 1.0)

        variation = float(np.sqrt(np.mean((reopened.audio - repeat.audio) ** 2)))
        distance = float(np.sqrt(np.mean((reopened.audio - candidate.audio) ** 2)))
        self.assertLess(distance, max(1e-4, 3 * variation))
        self.assertEqual(candidate.raw_readback, reopened.raw_readback)
        for key, value in edits.items():
            self.assertAlmostEqual(candidate.raw_readback[key], value, places=6)

    def test_oscillator_domains_use_saved_version_and_installed_processor_ids(self) -> None:
        renderer = MiniFreakRenderer()
        default = renderer.inspect(resolve_preset("Default"))
        first, second = default.oscillators
        self.assertEqual([len(slot.engines) for slot in (first, second)], [23, 21])
        self.assertNotIn(14, [engine.id for engine in first.engines])
        self.assertEqual(
            [(engine.id, engine.role) for engine in second.engines[-6:]],
            [(15, "hybrid"), *((engine_id, "processor") for engine_id in range(16, 21))],
        )
        self.assertEqual(first.engines[-1].value, 1.0)
        self.assertEqual(second.engines[-1].value, 20 / 29)
        self.assertTrue(first.path_active)
        self.assertFalse(second.path_active)
        self.assertEqual(tuple(knob.label for knob in first.knobs), ("Morph", "Sym", "Sub"))

        older = renderer.inspect(resolve_preset("Nioukoto"))
        osc1, osc2 = older.oscillators
        self.assertEqual(
            (osc1.engine.id, osc1.engine.label, osc1.engine.value), (6, "Two Op. FM", 6 / 23)
        )
        self.assertEqual(
            (osc2.engine.id, osc2.engine.label, osc2.engine.value), (10, "Modal", 10 / 29)
        )
        self.assertAlmostEqual(older.raw_values["Osc1_Type"], 6 / 23)
        self.assertAlmostEqual(older.raw_values["Osc2_Type"], 10 / 29)

    def test_both_oscillators_pitch_level_and_enabled_engine_survive_reopen(self) -> None:
        source = resolve_preset("Default")
        renderer = MiniFreakRenderer(config=RenderConfig(tail_seconds=0.1))
        phrase = MidiPhrase(((b"\x90\x45p", 0.1), (b"\x80\x45\x00", 0.8)), ((0.1, 0.8),), 0.85)
        other_controls = renderer.inspect(source).raw_values

        def dominant_frequency(audio: NDArray[np.float32]) -> float:
            held = audio[0, 9000:36000]
            spectrum = np.abs(np.fft.rfft(held * np.hanning(held.size)))
            return float(np.fft.rfftfreq(held.size, d=1 / 48000)[np.argmax(spectrum)])

        def rms_difference(left: NDArray[np.float32], right: NDArray[np.float32]) -> float:
            return float(np.sqrt(np.mean((left - right) ** 2)))

        with tempfile.TemporaryDirectory() as directory:
            for slot in renderer.inspect(source).oscillators:
                with self.subTest(slot=slot.slot):
                    base_settings = {
                        "FX3_Enable": 0.0,
                        f"Osc{3 - slot.slot}_Volume": 0.0,
                        slot.level.name: 1.0,
                        slot.coarse.name: 0.5,
                        slot.fine.name: 0.5,
                        slot.knobs[0].name: 0.25,
                    }
                    self.assertEqual((slot.coarse.unit, slot.fine.unit), ("st", "ct"))
                    self.assertEqual(
                        (slot.coarse.mapped_minimum, slot.coarse.mapped_maximum), (-48, 48)
                    )
                    self.assertEqual(
                        (slot.fine.mapped_minimum, slot.fine.mapped_maximum), (-50, 50)
                    )
                    baseline = renderer.render(source, phrase, edits=base_settings)
                    repeat = renderer.render(source, phrase, edits=base_settings)
                    repeat_distance = rms_difference(baseline.audio, repeat.audio)
                    self.assertAlmostEqual(dominant_frequency(baseline.audio), 440.0, delta=2)

                    pitched = {
                        **base_settings,
                        slot.coarse.name: dict(slot.coarse_values)[12],
                        slot.fine.name: dict(slot.fine_values)[22],
                        slot.level.name: 0.42,
                    }
                    result = renderer.render(source, phrase, edits=pitched)
                    self.assertAlmostEqual(
                        dominant_frequency(result.audio), 880 * 2 ** (22 / 1200), delta=2
                    )
                    self.assertLess(float(np.std(result.audio)), 0.55 * np.std(baseline.audio))

                    engine = next(engine for engine in slot.engines if engine.label == "Two Op. FM")
                    changes = {**pitched, slot.type_key: engine.value, slot.knobs[1].name: 0.65}
                    adjusted = renderer.render(source, phrase, edits=changes)
                    self.assertGreater(
                        rms_difference(result.audio, adjusted.audio),
                        5 * max(1e-4, repeat_distance),
                    )
                    suffix = ".vstpreset" if slot.slot == 1 else ".mnfx"
                    output = Path(directory) / f"oscillator-{slot.slot}{suffix}"
                    readback = renderer.export_preset(source, changes, output)
                    reopened = renderer.render(output, phrase)
                    self.assertEqual(
                        renderer.inspect(output).oscillators[slot.slot - 1].engine, engine
                    )
                    for key, value in changes.items():
                        self.assertAlmostEqual(readback[key], value, places=6)
                        self.assertAlmostEqual(reopened.raw_readback[key], value, places=6)
                    for key in ("Osc_Freerun", "Macro1_Value", "Macro2_Value", "Vcf_Cutoff"):
                        self.assertEqual(readback[key], other_controls[key])
                    self.assertLess(
                        rms_difference(adjusted.audio, reopened.audio),
                        3 * max(1e-4, repeat_distance),
                    )

    def test_muted_source_and_processor_dry_path_are_distinct(self) -> None:
        source = resolve_preset("Default")
        renderer = MiniFreakRenderer(config=RenderConfig(tail_seconds=0.1))
        phrase = MidiPhrase(((b"\x90\x45p", 0.1), (b"\x80\x45\x00", 0.8)), ((0.1, 0.8),), 0.85)
        second = renderer.inspect(source).oscillators[1]
        generator = next(engine for engine in second.engines if engine.label == "Two Op. FM")
        processor = next(engine for engine in second.engines if engine.label == "Destroy")
        baseline = renderer.render(source, phrase)
        repeated = renderer.render(source, phrase)
        muted = renderer.render(source, phrase, edits={second.type_key: generator.value})
        dry = renderer.render(source, phrase, edits={second.type_key: processor.value})
        wet_edits = {
            second.type_key: processor.value,
            second.level.name: 1.0,
            second.knobs[0].name: 0.95,
        }
        wet = renderer.render(source, phrase, edits=wet_edits)

        def distance(audio: NDArray[np.float32]) -> float:
            return float(np.sqrt(np.mean((baseline.audio - audio) ** 2)))

        repeat_limit = 3 * max(1e-4, distance(repeated.audio))
        self.assertEqual(muted.raw_readback[second.level.name], 0)
        self.assertLess(distance(muted.audio), repeat_limit)
        self.assertLess(distance(dry.audio), repeat_limit)
        self.assertGreater(distance(wet.audio), 3 * repeat_limit)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "wet.vstpreset"
            renderer.export_preset(source, wet_edits, output)
            slot = renderer.inspect(output).oscillators[1]
            self.assertTrue(slot.path_active)
            self.assertEqual(slot.level.label, "Dry / Wet")
            for key, value in (("Osc1_Type", 14 / 23), ("Osc2_Type", 21 / 29), ("Osc2_Type", 0.13)):
                with self.assertRaisesRegex(ValueError, "supported discrete oscillator type"):
                    renderer.render(source, phrase, edits={key: value})

    def test_controller_fx_inspection_and_both_editable_exports(self) -> None:
        source = resolve_preset("Default")
        original = source.read_bytes()
        renderer = MiniFreakRenderer(config=RenderConfig(tail_seconds=0.4))
        phrase = MidiPhrase(((b"\x93\x3cp", 0.1), (b"\x83\x3c7", 0.4)), ((0.1, 0.4),), 0.5)
        changes = {"Vcf_Cutoff": 0.32, "FX3_Enable": 1.0, "FX3_Param1": 0.64, "FX3_Param3": 0.52}
        baseline = renderer.render(source, phrase)
        initial = renderer.render(source, phrase, edits=changes)
        repeat = renderer.render(source, phrase, edits=changes)
        self.assertEqual(initial.audio.shape, (2, 43200))
        self.assertEqual(len(initial.plugin_version.split(".")), 4)

        def distance(left: np.ndarray, right: np.ndarray) -> float:
            return float(np.sqrt(np.mean((left - right) ** 2)))

        repeat_variation = distance(initial.audio, repeat.audio)
        change_distance = distance(initial.audio, baseline.audio)
        self.assertGreater(change_distance, max(1e-3, repeat_variation) * 5)
        with tempfile.TemporaryDirectory() as directory:
            for suffix in (".vstpreset", ".mnfx"):
                output = Path(directory) / f"draft{suffix}"
                renderer.export_preset(source, changes, output)
                restored = renderer.render(output, phrase)
                for parameter, expected in changes.items():
                    self.assertAlmostEqual(restored.raw_readback[parameter], expected, places=5)
                self.assertLess(
                    distance(initial.audio, restored.audio), max(1e-3, 3 * repeat_variation)
                )
                inspected = renderer.inspect(output)
                cutoff = inspected.parameters["Vcf_EnvAmount"]
                self.assertEqual((cutoff.minimum, cutoff.maximum), (0, 1))
                self.assertEqual((cutoff.mapped_minimum, cutoff.mapped_maximum), (-1, 1))
                slot = inspected.fx_slots[2]
                self.assertEqual(
                    (slot.algorithm, slot.mode, slot.routing), ("Reverb", "Default", "Send")
                )
                self.assertEqual(slot.wet and slot.wet.label, "Level")
                self.assertEqual(slot.time and slot.time.label, "Decay")
        self.assertEqual(source.read_bytes(), original)

    def test_macro_assigned_cutoff_survives_controller_sync(self) -> None:
        source = resolve_preset("Suraci Cloud")
        renderer = MiniFreakRenderer()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "draft.vstpreset"
            renderer.export_preset(source, {"Vcf_Cutoff": 0.618729}, output)
            loaded = renderer.inspect(output)
        self.assertAlmostEqual(loaded.raw_values["Vcf_Cutoff"], 0.618729, places=5)
        baseline = renderer.inspect(source).raw_values
        for key in ("Macro1_Dest_0", "Macro1_Amount_0", "FX3_Type", "FX3_Enable"):
            self.assertEqual(loaded.raw_values[key], baseline[key])


if __name__ == "__main__":
    unittest.main()
