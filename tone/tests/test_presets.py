import math
import struct
import unittest

from minifreak_lab.presets import (
    HEADER,
    Preset,
    enum_label,
    enum_value,
    unwrap_vstpreset,
    wrap_vstpreset,
)


def fixture() -> bytes:
    values = {
        "AftCurve": 0,
        "Env_Attack": 0,
        "Osc1_Type": 0,
        "Vcf_Cutoff": 1,
    }
    entries = " ".join(f"{len(key)} {key} {value}" for key, value in values.items()).encode()
    return HEADER + b"4 Test 7 Factory 66 4 0 0 0 " + entries + b" 0 0\xff\x00opaque"


class PresetTests(unittest.TestCase):
    def test_change_preserves_opaque_tail_and_untouched_values(self) -> None:
        original = fixture()
        preset = Preset.parse(original)
        changed = preset.change({"Vcf_Cutoff": 0.25}, "Warm Pad")
        self.assertEqual(changed.name, "Warm Pad")
        self.assertEqual(changed.values, {**preset.values, "Vcf_Cutoff": 0.25})
        self.assertTrue(changed.data.endswith(b" 0 0\xff\x00opaque"))
        self.assertEqual(preset.data, original)

    def test_reject_invalid_changes(self) -> None:
        preset = Preset.parse(fixture())
        for value in (-0.1, 1.1, math.nan, math.inf, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                preset.change({"Vcf_Cutoff": value})
        with self.assertRaises(ValueError):
            preset.change({"ImaginaryParameter": 0.5})

    def test_reject_truncated_or_duplicate_map(self) -> None:
        with self.assertRaises(ValueError):
            Preset.parse(fixture()[:60])
        with self.assertRaises(ValueError):
            Preset.parse(fixture().replace(b"10 Env_Attack", b"8 AftCurve"))

    def test_vst_container_round_trip(self) -> None:
        template = b"VST3" + struct.pack("<i", 1) + b"0" * 32 + b"\0" * 8
        data = wrap_vstpreset(fixture(), template)
        self.assertEqual(unwrap_vstpreset(data), fixture())
        corrupt = data[:40] + struct.pack("<q", 999999) + data[48:]
        with self.assertRaises(ValueError):
            unwrap_vstpreset(corrupt)

    def test_versioned_enum_uses_saved_version(self) -> None:
        definition = {
            "items": [],
            "versions": {"0.0.0": ["A", "B", "C"], "2.0.0": ["A", "B", "C", "D", "E"]},
        }
        self.assertEqual(enum_label(definition, 0.5, "1.0.0"), "B")
        self.assertEqual(enum_label(definition, 0.5, "2.0.0"), "C")
        self.assertEqual(enum_value(definition, "C", "2.0.0"), 0.5)
        with self.assertRaises(ValueError):
            enum_value(definition, "D", "1.0.0")


if __name__ == "__main__":
    unittest.main()
