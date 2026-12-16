from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from core.layout import Layout
from core.rasterizer import rasterize_layout, trace_rasterized_loss_db, trace_wall_loss_db
from core.validation import load_material_library


def make_layout(walls: list[dict], router=(1.0, 1.0)) -> Layout:
    return Layout.from_dict({
        "schema_version": 1, "units": "m", "walls": walls,
        "routers": [{"id": "router", "x": router[0], "y": router[1], "tx_power_dbm": 18,
                     "band_ghz": 2.4, "channel": 6, "antenna_gain_dbi": 2}],
    })


def wall(wid: str, start: tuple[float, float], end: tuple[float, float], thickness: float,
         material: str = "brick", openings=None) -> dict:
    item = {"id": wid, "start": {"x": start[0], "y": start[1]}, "end": {"x": end[0], "y": end[1]},
            "thickness_m": thickness, "material": material}
    if openings:
        item["openings"] = openings
    return item


class RasterizerTests(unittest.TestCase):
    def setUp(self):
        self.coeff = load_material_library()["materials"]

    def test_thicker_wall_has_proportionally_greater_loss(self):
        thin = make_layout([wall("thin", (2, 0), (2, 4), 0.05)])
        thick = make_layout([wall("thick", (2, 0), (2, 4), 0.20)])
        ray_start, ray_end = (0, 2), (4, 2)
        thin_loss = trace_wall_loss_db(thin, ray_start, ray_end)
        thick_loss = trace_wall_loss_db(thick, ray_start, ray_end)
        self.assertAlmostEqual(thick_loss / thin_loss, 4.0)
        expected = self.coeff["brick"]["loss_db_per_cm"]["2.4"] * 20.0
        self.assertAlmostEqual(thick_loss, expected)

    def test_sub_cell_thickness_and_diagonal_wall_are_rasterized(self):
        layout = make_layout([wall("diagonal-thin", (0.5, 0.5), (3.5, 3.5), 0.01)])
        coarse = rasterize_layout(layout, cell_size_m=0.8, bounds=(0, 0, 4, 4))
        fine = rasterize_layout(layout, cell_size_m=0.1, bounds=(0, 0, 4, 4))
        self.assertGreater(int(coarse.wall_mask.sum()), 0)
        self.assertGreater(int(fine.wall_mask.sum()), int(coarse.wall_mask.sum()))
        # A 1 cm diagonal strip should be visible despite being much thinner than a coarse cell.
        self.assertTrue(np.any(coarse.wall_coverage > 0))
        self.assertTrue(np.all(coarse.wall_loss_db[coarse.wall_mask] > 0))

    def test_resolution_independent_crossing_loss(self):
        layout = make_layout([wall("diagonal", (0, 0), (4, 4), 0.13, material="concrete_rcc")])
        a, b = (0, 4), (4, 0)
        expected = trace_wall_loss_db(layout, a, b, band_ghz=5)
        observed = []
        for resolution in (1.0, 0.37, 0.1, 0.025):
            raster = rasterize_layout(layout, cell_size_m=resolution, bounds=(-0.5, -0.5, 4.5, 4.5))
            observed.append(trace_rasterized_loss_db(raster, a, b, band_ghz=5))
        for value in observed:
            self.assertAlmostEqual(value, expected, places=7)

    def test_doorway_is_no_loss_but_window_is_thin_glass(self):
        layout = make_layout([wall("partition", (2, 0), (2, 4), 0.12, "brick", openings=[
            {"kind": "doorway", "offset_m": 1.0, "width_m": 1.0},
            {"kind": "window", "offset_m": 2.5, "width_m": 1.0},
        ])])
        # Through doorway: the ray is parallel to the missing centreline interval.
        doorway_loss = trace_wall_loss_db(layout, (0, 1.5), (4, 1.5))
        self.assertAlmostEqual(doorway_loss, 0.0)
        window_loss = trace_wall_loss_db(layout, (0, 3.0), (4, 3.0))
        expected = self.coeff["glass"]["loss_db_per_cm"]["2.4"] * 2.0
        self.assertAlmostEqual(window_loss, expected)
        wall_loss = trace_wall_loss_db(layout, (0, 0.5), (4, 0.5))
        expected_brick = self.coeff["brick"]["loss_db_per_cm"]["2.4"] * 12.0
        self.assertAlmostEqual(wall_loss, expected_brick)

    def test_wall_loss_map_uses_selected_frequency_band(self):
        layout = make_layout([wall("w", (2, 0), (2, 4), 0.20, material="brick")])
        at_24 = rasterize_layout(layout, cell_size_m=0.25, band_ghz=2.4, bounds=(0, 0, 4, 4))
        at_5 = rasterize_layout(layout, cell_size_m=0.25, band_ghz=5.0, bounds=(0, 0, 4, 4))
        expected_24 = self.coeff["brick"]["loss_db_per_cm"]["2.4"] * 20.0
        expected_5 = self.coeff["brick"]["loss_db_per_cm"]["5"] * 20.0
        self.assertAlmostEqual(float(at_24.wall_loss_db.max()), expected_24)
        self.assertAlmostEqual(float(at_5.wall_loss_db.max()), expected_5)
        self.assertEqual(at_5.band_ghz, 5.0)

    def test_router_validity_mask_rejects_wall_cells(self):
        layout = make_layout([wall("partition", (2, 0), (2, 4), 0.2)], router=(1, 1))
        raster = rasterize_layout(layout, cell_size_m=0.25, bounds=(0, 0, 4, 4))
        self.assertTrue(raster.is_valid_router_position(1.125, 1.125))
        self.assertFalse(raster.is_valid_router_position(2.0, 1.125))
        self.assertEqual(raster.router_valid_mask.shape, raster.wall_loss_db.shape)


if __name__ == "__main__":
    unittest.main()
