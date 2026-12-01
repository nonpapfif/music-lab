import tempfile
import unittest
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from minifreak_lab.exchange import document, reconstruct, write_mnfx
from minifreak_lab.presets import Preset
from tests.test_presets import fixture


class ExchangeTests(unittest.TestCase):
    def test_no_op_preserves_every_byte_including_opaque_tail(self) -> None:
        source = Preset.parse(fixture())
        definitions = {"Osc1_Type": {"items": ["A", "B", "C"], "versions": {}}}
        doc = document(source, definitions, "source", "definitions", "hash", {})
        self.assertEqual(reconstruct(doc, source, definitions).data, source.data)
        doc["name"] = "Edited"
        doc["parameters"]["oscillators"]["Osc1_Type"] = "C"
        doc["parameters"]["filter"]["Vcf_Cutoff"] = 0.25
        result = reconstruct(doc, source, definitions)
        self.assertEqual(result.values["Osc1_Type"], 1.0)
        self.assertEqual(result.values["Vcf_Cutoff"], 0.25)
        self.assertEqual(result.values["Env_Attack"], source.values["Env_Attack"])
        self.assertTrue(result.data.endswith(b"\xff\x00opaque"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "edited.mnfx"
            write_mnfx(path, result)
            with ZipFile(path) as archive:
                self.assertEqual(archive.namelist(), ["MiniFreak/User/Factory/Edited"])
                self.assertEqual(archive.infolist()[0].compress_type, ZIP_STORED)
                self.assertEqual(archive.read(archive.namelist()[0]), result.data)

    def test_rejects_missing_parameters_bad_types_and_wrong_template(self) -> None:
        source = Preset.parse(fixture())
        for bad in (True, "0.5", float("nan"), 2.0):
            doc = document(source, {}, "source", "definitions", "hash", {})
            doc["parameters"]["filter"]["Vcf_Cutoff"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                reconstruct(doc, source, {})
        doc = document(source, {}, "source", "definitions", "hash", {})
        del doc["parameters"]["filter"]["Vcf_Cutoff"]
        with self.assertRaises(ValueError):
            reconstruct(doc, source, {})
        doc = document(source, {}, "source", "definitions", "hash", {})
        with self.assertRaises(ValueError):
            reconstruct(doc, source.change({"Vcf_Cutoff": 0.2}), {})

    def test_archive_rejects_path_components(self) -> None:
        source = Preset.parse(fixture()).change({}, "../Escape")
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            write_mnfx(Path(directory) / "bad.mnfx", source)
