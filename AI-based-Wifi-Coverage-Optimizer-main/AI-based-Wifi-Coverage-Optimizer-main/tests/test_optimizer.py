from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.layout import Layout
from core.presets import load_preset
from optimizer.engine import candidate_positions, optimize_layout
from services.service import ServiceError, WifiTwinService


class OptimizerTests(unittest.TestCase):
    def test_candidate_positions_stay_inside_and_respect_wall_clearance(self):
        layout = load_preset("studio")
        points = candidate_positions(layout, min_wall_distance_m=0.3, spacing_m=1.0, max_candidates=12, seed=99)
        self.assertGreaterEqual(len(points), 2)
        # Candidate generator determinism is separate from runtime-bounded SA.
        self.assertEqual(points, candidate_positions(layout, min_wall_distance_m=0.3, spacing_m=1.0, max_candidates=12, seed=99))
        for x, y in points:
            for wall in layout.walls:
                dx, dy = wall.end.x-wall.start.x, wall.end.y-wall.start.y
                den = dx*dx+dy*dy
                t = 0 if den <= 1e-12 else max(0, min(1, ((x-wall.start.x)*dx+(y-wall.start.y)*dy)/den))
                distance = ((x-(wall.start.x+t*dx))**2+(y-(wall.start.y+t*dy))**2)**0.5
                self.assertGreaterEqual(distance+1e-6, 0.3 + wall.thickness_m / 2)

    def test_optimizer_returns_physics_verified_recommendation(self):
        layout = load_preset("studio")
        result = optimize_layout(layout, router_count=1, time_budget_s=0.45, seed=13,
                                 physics_cell_size_m=0.75, max_candidates=8)
        self.assertEqual(result["status"], "complete")
        self.assertTrue(result["physics_verified"])
        self.assertEqual(len(result["routers"]), 1)
        self.assertEqual(result["seed"], 13)
        self.assertIn(result["proposal_engine_used"], ("onnx_unet", "physics_fallback"))
        self.assertGreaterEqual(result["after_metrics"]["coverage_percentage"], 0)
        self.assertTrue(result["verified_candidates"])

    def test_allowed_zone_bounds_are_respected(self):
        layout = load_preset("studio")
        points = candidate_positions(layout, min_wall_distance_m=0.25, spacing_m=0.5,
                                     allowed_zones=[{"bounds": {"x_min": 1.0, "x_max": 3.0, "y_min": 1.0, "y_max": 3.0}}],
                                     max_candidates=16, seed=2)
        self.assertGreater(len(points), 0)
        for x, y in points:
            self.assertGreaterEqual(x, 1.0); self.assertLessEqual(x, 3.0)
            self.assertGreaterEqual(y, 1.0); self.assertLessEqual(y, 3.0)

    def test_find_minimum_router_count_reports_target(self):
        layout = load_preset("studio")
        result = optimize_layout(layout, find_minimum=True, max_router_count=2,
                                 target_coverage_pct=95, time_budget_s=0.35,
                                 seed=17, physics_cell_size_m=0.75, max_candidates=8)
        self.assertTrue(result["find_minimum"])
        self.assertLessEqual(result["router_count"], 2)
        self.assertIn("target_reached", result)
        self.assertTrue(result["physics_verified"])

    def test_service_validation_of_optimizer_controls(self):
        with tempfile.TemporaryDirectory() as temp:
            service = WifiTwinService(layouts_dir=Path(temp)/"layouts")
            layout = load_preset("studio").to_dict()
            with self.assertRaises(ServiceError) as caught:
                service.optimize({"layout": layout, "router_count": 1, "time_budget_s": 0.01})
            self.assertEqual(caught.exception.status_code, 422)
            with self.assertRaises(ServiceError):
                service.optimize({"layout": layout, "router_count": 1, "objective_preset": "unicorn"})


if __name__ == "__main__":
    unittest.main()
