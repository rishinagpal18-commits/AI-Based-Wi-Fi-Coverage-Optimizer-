from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from core.layout import Layout, Router
from core.propagation import (
    discover_doorway_virtual_sources,
    free_space_path_loss_db,
    predict_multi_router,
    predict_rssi_grid,
)
from core.validation import MATERIALS_PATH
import json


def make_layout(walls: list[dict], routers: list[dict]) -> Layout:
    return Layout.from_dict({"schema_version": 1, "units": "m", "walls": walls, "routers": routers}, validate=bool(walls))


def router(rid: str, x: float, y: float, band: float = 2.4, power: float = 20) -> dict:
    return {"id": rid, "x": x, "y": y, "tx_power_dbm": power, "band_ghz": band,
            "channel": 6 if band == 2.4 else 36, "antenna_gain_dbi": 2.0}


def wall(wid: str, start: tuple[float, float], end: tuple[float, float], thickness: float = 0.1,
         material: str = "brick", openings: list[dict] | None = None) -> dict:
    item = {"id": wid, "start": {"x": start[0], "y": start[1]}, "end": {"x": end[0], "y": end[1]},
            "thickness_m": thickness, "material": material}
    if openings is not None:
        item["openings"] = openings
    return item


class PropagationTests(unittest.TestCase):
    def test_free_space_loss_increases_with_distance(self):
        near = float(free_space_path_loss_db(1.0, 2.4))
        far = float(free_space_path_loss_db(4.0, 2.4))
        self.assertGreater(far, near)
        self.assertAlmostEqual(far - near, 20 * np.log10(4.0), places=7)

    def test_open_space_rssi_monotonically_decays_along_a_ray(self):
        layout = make_layout([], [router("ap", 1.0, 3.0)])
        result = predict_rssi_grid(layout, cell_size_m=0.5, bounds=(0, 0, 8, 6))
        row = int(np.argmin(np.abs(result.y_coords_m - 3.25)))
        # Grid-centre y is offset from the router by a constant, so distance rises with x.
        samples = result.rssi_dbm[row, 2:12]
        self.assertTrue(np.all(np.diff(samples) < 0), samples)

    def test_calibration_tx_offset_shifts_rssi_by_expected_amount(self):
        layout = make_layout([], [router("ap", 1.0, 3.0)])
        kwargs = {"cell_size_m": 0.5, "bounds": (0, 0, 8, 6)}
        baseline = predict_rssi_grid(layout, **kwargs)
        calibrated = predict_rssi_grid(layout, tx_offset_db=6.0, **kwargs)
        np.testing.assert_allclose(calibrated.rssi_dbm - baseline.rssi_dbm, 6.0, atol=1e-5)

    def test_calibration_parameters_are_range_checked(self):
        layout = make_layout([], [router("ap", 1.0, 3.0)])
        with self.assertRaisesRegex(ValueError, "material_loss_scale"):
            predict_rssi_grid(layout, material_loss_scale=5.0)
        with self.assertRaisesRegex(ValueError, "tx_offset_db"):
            predict_rssi_grid(layout, tx_offset_db=21.0)

    def test_wall_attenuation_matches_material_thickness_and_incidence(self):
        base = make_layout([], [router("ap", 1.0, 3.0)])
        blocked = make_layout([wall("partition", (4, 0), (4, 6), thickness=0.1)], [router("ap", 1.0, 3.0)])
        kwargs = {"cell_size_m": 0.5, "bounds": (0, 0, 8, 6)}
        free = predict_rssi_grid(base, **kwargs)
        with_wall = predict_rssi_grid(blocked, **kwargs)
        row = int(np.argmin(np.abs(free.y_coords_m - 3.25)))
        col = int(np.argmin(np.abs(free.x_coords_m - 6.25)))
        material = json.loads(MATERIALS_PATH.read_text())["materials"]["brick"]
        coeff = material["loss_db_per_cm"]["2.4"]
        surface = material["surface_loss_db"]["2.4"]
        dx = free.x_coords_m[col] - 1.0
        dy = free.y_coords_m[row] - 3.0
        distance = np.hypot(dx, dy)
        sine = abs(dx) / distance
        expected = (coeff * 10.0 + surface) / sine
        observed = float(free.rssi_dbm[row, col] - with_wall.rssi_dbm[row, col])
        self.assertAlmostEqual(observed, expected, places=4)
        self.assertAlmostEqual(float(with_wall.wall_loss_db[row, col]), expected, places=4)

    def test_wall_endpoint_should_not_zero_out_loss_at_shared_corner(self):
        layout = make_layout([
            wall("v", (2, 0), (2, 4), thickness=0.12, material="brick"),
            wall("h", (0, 2), (4, 2), thickness=0.12, material="brick"),
        ], [router("ap", 1.0, 1.0)])
        result = predict_rssi_grid(layout, cell_size_m=0.25, bounds=(0, 0, 4.5, 4.5))
        row = int(np.argmin(np.abs(result.y_coords_m - 3.25)))
        col = int(np.argmin(np.abs(result.x_coords_m - 3.25)))
        self.assertGreater(float(result.wall_loss_db[row, col]), 0.0)
        self.assertGreater(float(result.rssi_dbm[row, col]), -120.0)

    def test_ray_through_wall_midpoint_and_parallel_ray_are_distinct(self):
        source = router("ap", 0.0, 2.0)
        vertical = make_layout([wall("partition", (2, 0), (2, 4), thickness=0.15, material="brick")], [source])
        baseline = make_layout([], [source])
        kwargs = {"cell_size_m": 0.25, "bounds": (0, 0, 4.5, 4.5)}
        blocked = predict_rssi_grid(vertical, **kwargs)
        open_space = predict_rssi_grid(baseline, **kwargs)
        row = int(np.argmin(np.abs(open_space.y_coords_m - 2.25)))
        midpoint_col = int(np.argmin(np.abs(open_space.x_coords_m - 3.25)))
        parallel_col = int(np.argmin(np.abs(open_space.x_coords_m - 1.25)))
        self.assertGreater(float(open_space.rssi_dbm[row, midpoint_col]), float(blocked.rssi_dbm[row, midpoint_col]))
        self.assertAlmostEqual(float(open_space.rssi_dbm[row, parallel_col]), float(blocked.rssi_dbm[row, parallel_col]), delta=0.5)

    def test_non_intersecting_ray_has_negligible_loss(self):
        layout = make_layout([wall("partition", (2, 0), (2, 4), thickness=0.1, material="brick")], [router("ap", 0.0, 0.0)])
        result = predict_rssi_grid(layout, cell_size_m=0.25, bounds=(0, 0, 4.5, 4.5))
        row = int(np.argmin(np.abs(result.y_coords_m - 0.25)))
        col = int(np.argmin(np.abs(result.x_coords_m - 1.25)))
        self.assertLess(float(result.wall_loss_db[row, col]), 0.01)

    def test_material_loss_scale_changes_wall_attenuation(self):
        blocked = make_layout([wall("partition", (4, 0), (4, 6), thickness=0.1)], [router("ap", 1.0, 3.0)])
        kwargs = {"cell_size_m": 0.5, "bounds": (0, 0, 8, 6)}
        nominal = predict_rssi_grid(blocked, material_loss_scale=1.0, **kwargs)
        zero_material_loss = predict_rssi_grid(blocked, material_loss_scale=0.0, **kwargs)
        row = int(np.argmin(np.abs(nominal.y_coords_m - 3.25)))
        col = int(np.argmin(np.abs(nominal.x_coords_m - 6.25)))
        self.assertGreater(float(zero_material_loss.rssi_dbm[row, col]), float(nominal.rssi_dbm[row, col]))

    def test_symmetry_in_open_space(self):
        layout = make_layout([], [router("ap", 4.0, 3.0)])
        result = predict_rssi_grid(layout, cell_size_m=0.5, bounds=(0, 0, 8, 6))
        row = int(np.argmin(np.abs(result.y_coords_m - 3.25)))
        left = int(np.argmin(np.abs(result.x_coords_m - 2.25)))
        right = int(np.argmin(np.abs(result.x_coords_m - 5.75)))
        self.assertAlmostEqual(float(result.rssi_dbm[row, left]), float(result.rssi_dbm[row, right]), places=5)

    def test_direct_ray_through_doorway_has_less_loss_than_solid_wall(self):
        ap = router("ap", 1.0, 2.75)
        solid = make_layout([wall("partition", (4, 0), (4, 6), 0.2, "brick")], [ap])
        with_door = make_layout([wall("partition", (4, 0), (4, 6), 0.2, "brick", [
            {"kind": "doorway", "offset_m": 2.0, "width_m": 1.0},
        ])], [ap])
        kwargs = {"cell_size_m": 0.5, "bounds": (0, 0, 8, 6)}
        a = predict_rssi_grid(solid, **kwargs)
        b = predict_rssi_grid(with_door, **kwargs)
        row = int(np.argmin(np.abs(a.y_coords_m - 2.75)))
        col = int(np.argmin(np.abs(a.x_coords_m - 6.75)))
        self.assertGreater(float(b.rssi_dbm[row, col]), float(a.rssi_dbm[row, col]) + 5.0)
        self.assertEqual(len(discover_doorway_virtual_sources(with_door)), 1)

    def test_door_routed_virtual_source_can_beat_direct_blocked_path(self):
        ap = router("ap", 1.0, 2.5)
        layout = make_layout([wall("partition", (4, 0), (4, 6), 0.2, "brick", [
            {"kind": "doorway", "offset_m": 2.0, "width_m": 1.0},
        ])], [ap])
        result = predict_rssi_grid(layout, cell_size_m=0.5, bounds=(0, 0, 8, 6))
        row = int(np.argmin(np.abs(result.y_coords_m - 4.75)))
        col = int(np.argmin(np.abs(result.x_coords_m - 6.75)))
        self.assertGreater(float(result.doorway_routed_rssi_dbm[row, col]), float(result.direct_rssi_dbm[row, col]))
        self.assertTrue(result.used_doorway_mask[row, col])

    def test_seeded_spatially_correlated_shadow_is_reproducible(self):
        layout = make_layout([], [router("ap", 1.0, 1.0)])
        kwargs = {"cell_size_m": 0.25, "bounds": (0, 0, 5, 5), "shadow_sigma_db": 4.0,
                  "shadow_correlation_m": 1.0, "shadow_seed": 42}
        a = predict_rssi_grid(layout, **kwargs)
        b = predict_rssi_grid(layout, **kwargs)
        baseline = predict_rssi_grid(layout, cell_size_m=0.25, bounds=(0, 0, 5, 5))
        np.testing.assert_array_equal(a.rssi_dbm, b.rssi_dbm)
        self.assertTrue(np.all(np.isfinite(a.rssi_dbm)))
        self.assertGreater(float(np.std(a.rssi_dbm - baseline.rssi_dbm)), 0.5)

    def test_multi_router_wrapper_aligns_maps_and_returns_strongest(self):
        layout = make_layout([], [router("left", 1.0, 2.0), router("right", 7.0, 2.0, 5.0)])
        result = predict_multi_router(layout, cell_size_m=0.5, bounds=(0, 0, 8, 4))
        self.assertEqual(set(result.per_router), {"left", "right"})
        self.assertEqual(result.shape, result.per_router["left"].shape)
        self.assertEqual(result.shape, result.per_router["right"].shape)
        row = int(np.argmin(np.abs(result.per_router["left"].y_coords_m - 2.25)))
        left_col = int(np.argmin(np.abs(result.per_router["left"].x_coords_m - 1.25)))
        right_col = int(np.argmin(np.abs(result.per_router["left"].x_coords_m - 6.75)))
        self.assertEqual(result.best_router_id_at(row, left_col), "left")
        self.assertEqual(result.best_router_id_at(row, right_col), "right")
        np.testing.assert_allclose(result.strongest_rssi_dbm,
                                   np.maximum(result.per_router["left"].rssi_dbm, result.per_router["right"].rssi_dbm))


    def test_configured_crossing_penalty_is_added_once_per_wall_crossing(self):
        layout = make_layout([wall("partition", (4, 0), (4, 6), thickness=0.1)], [router("ap", 1.0, 3.0)])
        kwargs = {"cell_size_m": 0.5, "bounds": (0, 0, 8, 6)}
        default = predict_rssi_grid(layout, **kwargs)
        penalized = predict_rssi_grid(layout, crossing_loss_db=2.5, **kwargs)
        row = int(np.argmin(np.abs(default.y_coords_m - 3.25)))
        col = int(np.argmin(np.abs(default.x_coords_m - 6.25)))
        self.assertAlmostEqual(float(default.rssi_dbm[row, col] - penalized.rssi_dbm[row, col]), 2.5, delta=0.02)

    def test_grazing_ray_attenuation_is_capped(self):
        layout = make_layout([wall("long-wall", (4, -100), (4, 100), thickness=0.1)], [router("ap", 3.0, 0.0)])
        result = predict_rssi_grid(layout, cell_size_m=0.1, bounds=(4.1, 49.9, 4.4, 50.2), max_grazing_factor=5.0)
        material = json.loads(MATERIALS_PATH.read_text())["materials"]["brick"]
        coeff = material["loss_db_per_cm"]["2.4"]
        surface = material["surface_loss_db"]["2.4"]
        self.assertAlmostEqual(float(result.wall_loss_db.max()), (coeff * 10.0 + surface) * 5.0, places=4)

    def test_clutter_exponent_adds_distance_dependent_loss(self):
        layout = make_layout([], [router("ap", 0.0, 0.0)])
        free = predict_rssi_grid(layout, cell_size_m=1.0, bounds=(0, 0, 10, 2), clutter_exponent=2.0)
        clutter = predict_rssi_grid(layout, cell_size_m=1.0, bounds=(0, 0, 10, 2), clutter_exponent=3.0)
        self.assertAlmostEqual(float(free.rssi_dbm[0, 8] - clutter.rssi_dbm[0, 8]), 10 * np.log10(8.5), delta=0.02)


if __name__ == "__main__":
    unittest.main()
