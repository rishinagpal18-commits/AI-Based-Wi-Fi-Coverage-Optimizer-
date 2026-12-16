from __future__ import annotations

import json
from pathlib import Path
import struct
import unittest

ROOT = Path(__file__).resolve().parents[1]
HEATMAP_DIR = ROOT / "examples" / "propagation_heatmaps"


class PropagationArtifactTests(unittest.TestCase):
    def test_heatmap_png_exists_for_every_preset(self):
        expected = {"1bhk", "2bhk", "3bhk", "studio", "office_floor", "hostel_corridor"}
        self.assertEqual({path.stem for path in HEATMAP_DIR.glob("*.png")}, expected)
        for name in sorted(expected):
            with self.subTest(preset=name):
                data = (HEATMAP_DIR / f"{name}.png").read_bytes()
                self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
                self.assertEqual(struct.unpack(">II", data[16:24]), (900, 640))
                self.assertGreater(len(data), 1000)

    def test_benchmark_contains_real_run_metadata_for_three_presets(self):
        payload = json.loads((ROOT / "benchmarks" / "propagation_benchmark.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["cell_size_m"], 0.25)
        self.assertGreater(payload["repeats_per_router_after_warmup"], 0)
        self.assertEqual({item["preset"] for item in payload["presets"]}, {"1bhk", "office_floor", "hostel_corridor"})
        for item in payload["presets"]:
            self.assertGreater(item["median_seconds_per_router"], 0)
            self.assertTrue(item["per_router"])
            for router in item["per_router"]:
                self.assertGreater(router["median_seconds"], 0)
                self.assertGreater(router["repeats"], 0)


if __name__ == "__main__":
    unittest.main()
