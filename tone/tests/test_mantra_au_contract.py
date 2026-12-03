"""Offline integration regressions for the installed Mantra AU and actual preset files."""

from __future__ import annotations

import json
import struct
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from mantra_presets import build_mantra, harmony_controls, shelf_band_settings
from neural_preset import Node, load
from vocal_fx import preset_fields

PRESETS = Path("/Library/Audio/Presets/Neural DSP/Mantra")
PLUGIN = Path("/Library/Audio/Plug-Ins/Components/Mantra.component")
RATE = 48000
BLOCK = 512


def overlay(node: Node, target: ET.Element) -> None:
    for key, value in node.attrs.items():
        if value[:1] == b"\x05" and value[-1:] == b"\0":
            target.set(key, value[1:-1].decode())
    for child in node.children:
        actual = target.find(child.tag)
        if actual is not None:
            overlay(child, actual)


def state_from_preset(base: bytes, preset: Node) -> bytes:
    """Overlay serialized preset parameters onto a fresh AU's JUCE state for readback."""
    if base[:4] != b"VC2!":
        raise ValueError("Unknown JUCE state header")
    xml = ET.fromstring(base[8:-1])
    parameters = xml.find("./subModels/parameters")
    if parameters is None:
        raise ValueError("Missing AU parameters")
    node, scale = preset.field("parameters.scale")
    overlay(node, parameters)
    # A legacy preset has no custom-scale mirror; the current AU state does.
    mirror = parameters.find(".//customScalesParameters")
    if mirror is not None:
        mirror.set("scale", scale)
    data = ET.tostring(xml, encoding="utf-8", xml_declaration=True)
    return bytes(struct.pack("<4sI", b"VC2!", len(data)) + data + b"\0")


class MantraScaleLayoutTests(unittest.TestCase):
    def test_legacy_and_current_both_get_global_scale(self) -> None:
        for current in (False, True):
            with self.subTest(current=current), tempfile.TemporaryDirectory() as tmp:
                root = Node("mantra", {"reverbSize": b"\x051\0"}, [
                    Node("parameters", {"scale": b"\x052\0", "key": b"\x050\0"}, [])
                ])
                if current:
                    root.children.append(Node("customScalesParameters", {"scale": b"\x052\0"}, []))
                source = Path(tmp) / "source.xml"
                target = Path(tmp) / "target.xml"
                source.write_bytes(root.encode())
                build_mantra(source, target, {"scale": "1", "parameters.key": "3"})
                saved = load(target, "mantra")
                self.assertEqual(saved.field("parameters.scale")[1], "1")
                self.assertEqual(saved.field("parameters.key")[1], "3")
                if current:
                    self.assertEqual(saved.field("customScalesParameters.scale")[1], "1")
                self.assertEqual(source.read_bytes(), root.encode())


@unittest.skipUnless(PLUGIN.exists() and PRESETS.exists(), "Mantra AU not installed")
class MantraAUContractTests(unittest.TestCase):
    def test_all_current_templates_and_real_au_key_scale(self) -> None:
        current = []
        for path in PRESETS.rglob("*.xml"):
            preset = load(path, "mantra")
            if preset.field("version")[1] == "1.2.1":
                current.append(path)
        if not current:
            self.skipTest("No current-version Mantra preset installed")
        legacy = PRESETS / "Default.xml"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            # Exercise every installed current layout with actual harmony and Tune edits.
            for i, source in enumerate(current):
                for effect in ("harmony", "tune"):
                    edits = preset_fields({effect: 1., "harmony_scale": 1.,
                                           "harmony_interval": -2.}, key=11)
                    target = folder / f"template-{i}-{effect}.xml"
                    original = source.read_bytes()
                    build_mantra(source, target, edits)
                    restored = load(target, "mantra")
                    for key, value in edits.items():
                        self.assertEqual(restored.field(key)[1], value)
                    self.assertEqual(restored.field("customScalesParameters.scale")[1], "1")
                    self.assertEqual(source.read_bytes(), original)
            host = folder / "state-probe"
            subprocess.run(["swiftc", "-O", "-suppress-warnings",
                            str(Path(__file__).with_name("mantra_state_readback.swift")),
                            "-o", str(host)], check=True, timeout=120)
            base = folder / "base.state"
            subprocess.run([str(host), "--dump", str(base)], check=True, timeout=60)
            cases = []
            expected: dict[str, tuple[int | None, str, int]] = {}
            for layout, source in (("legacy", legacy), ("current", current[0])):
                for root in (0, 2, 9, 11):
                    for effect in ("harmony", "tune"):
                        identifier = f"{layout}-{root}-{effect}"
                        edits = preset_fields({effect: 1., "harmony_scale": 1.,
                                               "harmony_interval": -2.}, key=root)
                        target = folder / f"{identifier}.xml"
                        build_mantra(source, target, edits)
                        state = folder / f"{identifier}.state"
                        state.write_bytes(state_from_preset(
                            base.read_bytes(), load(target, "mantra")))
                        cases.append({"id": identifier, "state": str(state)})
                        expected[identifier] = (root, effect, 1)
                for effect in ("harmony", "tune"):
                    identifier = f"{layout}-minor-{effect}"
                    edits = preset_fields({effect: 1., "harmony_scale": 1.,
                                           "harmony_interval": -2.}, key=9, key_mode="minor")
                    target = folder / f"{identifier}.xml"
                    build_mantra(source, target, edits)
                    state = folder / f"{identifier}.state"
                    state.write_bytes(state_from_preset(
                        base.read_bytes(), load(target, "mantra")))
                    cases.append({"id": identifier, "state": str(state)})
                    expected[identifier] = (9, effect, 2)
                for effect in ("harmony", "tune"):
                    identifier = f"{layout}-chromatic-{effect}"
                    edits = preset_fields({effect: 1., "harmony_scale": 0.,
                                           "harmony_interval": 7.})
                    target = folder / f"{identifier}.xml"
                    build_mantra(source, target, edits)
                    state = folder / f"{identifier}.state"
                    state.write_bytes(state_from_preset(
                        base.read_bytes(), load(target, "mantra")))
                    cases.append({"id": identifier, "state": str(state)})
                    expected[identifier] = (None, effect, 0)
            jobs = folder / "jobs.json"
            jobs.write_text(json.dumps(cases))
            result = subprocess.run([str(host), "--readback", str(jobs)],
                                    capture_output=True, check=True, timeout=600)
            actual = json.loads(result.stdout)
            for identifier, (expected_root, effect, scale) in expected.items():
                a = actual[identifier]
                if expected_root is not None:
                    self.assertEqual(a["Key Root Note"], expected_root, identifier)
                self.assertEqual(a["Scale"], scale, identifier)
                self.assertEqual(a["Tune Active"], int(effect == "tune"), identifier)
                self.assertEqual(
                    a["Harmonies Section Active"], int(effect == "harmony"), identifier)
                if effect == "harmony":
                    if scale:
                        self.assertAlmostEqual(a["Voice 1 L Interval"], 5 / 14, places=5)
                    else:
                        self.assertAlmostEqual(a["Voice 1 L Semitones"], 19 / 24, places=5)
                    self.assertEqual(a["Voice 1 L Active"], 1)

    def test_repeated_label_queries_exit_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            host = folder / "host"
            source = Path(__file__).parents[1] / "scripts" / "render_fx.swift"
            subprocess.run(
                ["swiftc", "-O", "-suppress-warnings", str(source), "-o", str(host)],
                check=True, timeout=120,
            )
            requests = folder / "labels.json"
            requests.write_text(json.dumps([
                {"control": "Key Root Note",
                 "value": harmony_controls(1, 0, 2)["Key Root Note"]},
            ]))
            for attempt in range(12):
                with self.subTest(attempt=attempt):
                    result = subprocess.run(
                        [str(host), "--labels", str(requests)],
                        capture_output=True, check=True, timeout=60,
                    )
                    self.assertEqual(json.loads(result.stdout), ["C"])

    def test_shelf_active_flags_change_real_audio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            host = folder / "host"
            source = Path(__file__).parents[1] / "scripts" / "render_fx.swift"
            subprocess.run(["swiftc", "-O", "-suppress-warnings", str(source), "-o", str(host)],
                           check=True, timeout=120)
            names = ["C", "C#/Db", "D", "D#/Eb", "E", "F", "F#/Gb", "G",
                     "G#/Ab", "A", "A#/Bb", "B"]
            requests = [
                {"control": "Key Root Note",
                 "value": harmony_controls(mode, key, 2)["Key Root Note"]}
                for mode in (1, 2) for key in range(12)
            ]
            label_probe = folder / "key-labels.json"
            label_probe.write_text(json.dumps(requests))
            labels = subprocess.run([str(host), "--labels", str(label_probe)],
                                    capture_output=True, check=True, timeout=60)
            self.assertEqual(json.loads(labels.stdout), names * 2)
            t = np.arange(192000) / RATE
            x = .08 * np.sum([np.sin(2 * np.pi * f * t) for f in (500, 4400, 14000)], axis=0)
            x = np.pad(x, (0, (-len(x)) % BLOCK))
            raw = folder / "input.f32"
            x.astype("<f4").tofile(raw)
            base: dict[str, int | float] = {f"{name} Active": 0 for name in (
                "Tune", "Gate", "Sculpt", "De-esser", "EQ", "Compressor", "Saturation",
                "Delay", "Reverb", "Modulation", "Doubler", "Limiter"
            )}
            base.update({"Input Gain": .5, "Output Gain": .5, "Correction Section Active": 1,
                         "Post FX Section Active": 1, "Harmonies Section Active": 0})
            jobs = [{"id": "dry", "settings": base, "midi": False}]
            for gain in (-10, 10):
                settings = {**base, **shelf_band_settings(), "EQ Active": 1,
                            "EQ Gain Scale": 1, "EQ Output": .5,
                            "EQ High Shelf Gain": (gain+24)/48,
                            "EQ High Shelf Frequency": .7388758}
                jobs.append({"id": str(gain), "settings": settings, "midi": False})
            manifest = folder / "jobs.json"
            manifest.write_text(json.dumps(jobs))
            subprocess.run([str(host), str(raw), str(manifest), str(folder)],
                           check=True, timeout=180, capture_output=True)
            spectra = {}
            for job in jobs:
                y = np.fromfile(folder / f"{job['id']}.f32", "<f4")
                mono = y.reshape(-1, 2, BLOCK).transpose(1,0,2).reshape(2,-1).mean(axis=0)
                spectra[job["id"]] = abs(np.fft.rfft(mono[RATE:2*RATE]))
            for gain in (-10, 10):
                response = 20 * np.log10(spectra[str(gain)][14000] / spectra["dry"][14000])
                self.assertAlmostEqual(response, gain, delta=2.0)
                low = 20 * np.log10(spectra[str(gain)][500] / spectra["dry"][500])
                self.assertLess(abs(low), 1.0)
