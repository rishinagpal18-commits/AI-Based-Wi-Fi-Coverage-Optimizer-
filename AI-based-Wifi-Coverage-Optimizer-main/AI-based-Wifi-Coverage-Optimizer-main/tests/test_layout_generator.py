from __future__ import annotations

import unittest

from core.validation import validate_layout
from ml.layout_generator import generate_layout


class ProceduralLayoutGeneratorTests(unittest.TestCase):
    def test_same_seed_produces_identical_layout(self):
        a = generate_layout(12345, layout_id="same-id")
        b = generate_layout(12345, layout_id="same-id")
        self.assertEqual(a.to_dict(), b.to_dict())

    def test_generated_layout_passes_schema_and_semantic_validation(self):
        for seed in range(25):
            layout = generate_layout(seed)
            self.assertEqual(validate_layout(layout.to_dict()), [], f"seed={seed}")
            self.assertEqual(len(layout.routers), 1)

    def test_dimensions_thicknesses_and_router_position_are_in_expected_ranges(self):
        layout = generate_layout(77)
        meta = layout.metadata
        self.assertGreaterEqual(meta["width_m"], 8.0)
        self.assertLessEqual(meta["width_m"], 20.0)
        self.assertGreaterEqual(meta["height_m"], 7.0)
        self.assertLessEqual(meta["height_m"], 18.0)
        self.assertTrue(all(0.07 <= w.thickness_m <= 0.30 for w in layout.walls))
        router = layout.routers[0]
        self.assertGreater(router.x, 0.0)
        self.assertLess(router.x, meta["width_m"])
        self.assertGreater(router.y, 0.0)
        self.assertLess(router.y, meta["height_m"])
        self.assertIn(router.band_ghz, (2.4, 5.0))

    def test_diagonal_probability_one_marks_every_internal_partition(self):
        layout = generate_layout(991, diagonal_probability=1.0)
        self.assertGreater(layout.metadata["internal_wall_count"], 0)
        self.assertEqual(layout.metadata["diagonal_internal_wall_count"], layout.metadata["internal_wall_count"])

    def test_diagonal_probability_must_be_valid(self):
        with self.assertRaises(ValueError):
            generate_layout(1, diagonal_probability=1.1)


if __name__ == "__main__":
    unittest.main()
