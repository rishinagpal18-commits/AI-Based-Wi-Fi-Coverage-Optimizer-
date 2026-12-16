"""Optimality checks for the router optimizer.

The default -85 dBm coverage bar is so easy on the built-in presets that every
placement (even a random one) scores 100, so a plain benchmark cannot tell a
good optimizer from a bad one. These tests raise the bar to -67 dBm (a common
"good for video calls" target) for BOTH the optimizer and an independent
brute-force search, so differences in placement actually show up.
"""
from __future__ import annotations

import unittest
from dataclasses import replace
from unittest import mock

import core.network as network
from core.layout import Router
from core.network import analyze_network
from core.presets import load_preset
from core.propagation import predict_multi_router
from optimizer.engine import _objective, candidate_positions, legal_position_checker, optimize_layout

STRICT_THRESHOLDS = {"poor": -67.0, "fair": -66.0, "good": -65.0, "excellent": -55.0}
CELL = 0.5


def _brute_force_one_router(layout, preset: str, spacing_m: float = 0.5) -> float:
    """Score every legal point on a fine grid at maximum power; return the best."""
    template = layout.routers[0]
    best = -1e9
    for x, y in candidate_positions(layout, spacing_m=spacing_m, max_candidates=10**6):
        router = Router(template.id, x, y, 24.0, template.band_ghz, template.channel, template.antenna_gain_dbi)
        candidate = replace(layout, routers=(router,))
        prop = predict_multi_router(candidate, cell_size_m=CELL, shadow_sigma_db=0.0)
        net = analyze_network(candidate, prop, cell_size_m=CELL)
        best = max(best, float(_objective(net, [router], preset)))
    return best


class OptimizerOptimalityTests(unittest.TestCase):
    def test_optimizer_matches_brute_force_on_strict_target(self):
        # 2bhk used to get stuck 0.26 points below the best spot before
        # fine-tuning was added; it is a good regression case.
        layout = load_preset("2bhk")
        with mock.patch.dict(network.COVERAGE_THRESHOLDS_DBM, STRICT_THRESHOLDS):
            result = optimize_layout(layout, router_count=1, objective_preset="max_coverage",
                                     time_budget_s=3.0, seed=20261010, physics_cell_size_m=CELL)
            best = _brute_force_one_router(layout, "max_coverage")
        gap = best - result["physics_score"]
        self.assertLessEqual(gap, 0.15, f"optimizer {result['physics_score']:.3f} vs brute force {best:.3f}")

    def test_fine_tuning_never_lowers_score_and_stays_legal(self):
        layout = load_preset("hostel_corridor")
        with mock.patch.dict(network.COVERAGE_THRESHOLDS_DBM, STRICT_THRESHOLDS):
            result = optimize_layout(layout, router_count=2, objective_preset="max_coverage",
                                     time_budget_s=2.0, seed=7, physics_cell_size_m=CELL)
        self.assertTrue(result["fine_tuning"])
        for report in result["fine_tuning"]:
            self.assertGreaterEqual(report["final_physics_score"] + 1e-9, report["start_physics_score"])
        is_legal = legal_position_checker(layout, min_wall_distance_m=0.30)
        for router in result["routers"]:
            self.assertTrue(is_legal(router["x"], router["y"]), router)
        xs = [(r["x"], r["y"]) for r in result["routers"]]
        self.assertGreaterEqual(((xs[0][0] - xs[1][0]) ** 2 + (xs[0][1] - xs[1][1]) ** 2) ** 0.5, 1.0 - 1e-9)

    def test_fine_tuning_can_be_switched_off(self):
        layout = load_preset("studio")
        result = optimize_layout(layout, router_count=1, time_budget_s=0.4, seed=3,
                                 physics_cell_size_m=0.75, max_candidates=8, fine_tune=False)
        self.assertEqual(result["fine_tuning"], [])
        self.assertNotIn("fine_tuning", result["search_method"])


if __name__ == "__main__":
    unittest.main()
