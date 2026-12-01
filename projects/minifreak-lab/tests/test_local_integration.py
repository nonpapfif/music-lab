import tempfile
import unittest
from pathlib import Path

from minifreak_lab.audio import load_native, render, snapshot, verify_changes
from minifreak_lab.presets import LIBRARY, PLUGIN, digest, read_preset


@unittest.skipUnless(LIBRARY.is_dir(), "Requires the installed Arturia preset library")
class LibraryTests(unittest.TestCase):
    def test_installed_native_presets_parse_without_changes(self) -> None:
        count = 0
        for path in LIBRARY.rglob("*"):
            if not path.is_file() or path.suffix == ".xml":
                continue
            with self.subTest(preset=str(path)):
                before = digest(path.read_bytes())
                preset = read_preset(path)
                self.assertEqual(digest(preset.data), before)
                self.assertEqual(digest(path.read_bytes()), before)
                count += 1
        self.assertGreater(count, 0)

    @unittest.skipUnless(PLUGIN.exists(), "Requires MiniFreak V")
    def test_draft_reload_and_non_silent_render(self) -> None:
        path = LIBRARY / "Factory/Factory/Default"
        before = digest(path.read_bytes())
        current = snapshot(load_native(read_preset(path)))
        changes = {"Vcf_Cutoff": 0.6, "Env_Attack": 0.1, "FX1_Enable": 0.0}
        plugin = load_native(current.change(changes, "Test Draft"))
        verify_changes(plugin, changes)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            preset_path = output / "test.vstpreset"
            preset_path.write_bytes(plugin.preset_data)
            reloaded = load_native(read_preset(preset_path))
            verify_changes(reloaded, changes)
            result = render(reloaded, output / "test.wav")
            self.assertGreater(result["raw_peak"], 1e-7)
        self.assertEqual(digest(path.read_bytes()), before)


if __name__ == "__main__":
    unittest.main()
