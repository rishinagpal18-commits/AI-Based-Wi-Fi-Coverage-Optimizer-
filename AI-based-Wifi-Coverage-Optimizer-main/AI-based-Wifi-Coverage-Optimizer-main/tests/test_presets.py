from __future__ import annotations

from pathlib import Path
import struct
import unittest

from core.layout import Layout, detect_rooms
from core.presets import PRESET_NAMES, build_preset, PRESET_DIR

ROOT = Path(__file__).resolve().parents[1]
CHECK_DIR = ROOT / "examples" / "preset_checks"


class PresetTests(unittest.TestCase):
    def test_all_six_presets_round_trip_and_validate(self):
        self.assertEqual(set(PRESET_NAMES), {"1bhk", "2bhk", "3bhk", "studio", "office_floor", "hostel_corridor"})
        for name in PRESET_NAMES:
            with self.subTest(name=name):
                layout_path = PRESET_DIR / f"{name}.json"
                layout = Layout.from_json(layout_path) if layout_path.exists() else build_preset(name)
                self.assertEqual(layout.validate(), [])
                self.assertGreater(len(layout.walls), 0)
                self.assertGreater(len(layout.routers), 0)
                self.assertGreater(len(detect_rooms(layout)), 0)

    def test_every_preset_has_a_valid_png_check(self):
        for name in PRESET_NAMES:
            with self.subTest(name=name):
                image_path = CHECK_DIR / f"{name}.png"
                self.assertTrue(image_path.exists(), f"Missing {image_path}")
                data = image_path.read_bytes()
                self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
                width, height = struct.unpack(">II", data[16:24])
                self.assertEqual((width, height), (800, 600))
                self.assertGreater(len(data), 1000)


if __name__ == "__main__":
    unittest.main()
