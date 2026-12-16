from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from core.layout import Router
from core.network import (
    BAND_THROUGHPUT_CAP_MBPS,
    DEFAULT_NOISE_FLOOR_DBM,
    analyze_network,
    channel_overlap_weight,
)
from core.presets import load_preset
from core.propagation import predict_multi_router


ROOT = Path(__file__).resolve().parents[1]


def radio_layout(router_count: int, *, channels: tuple[int, ...]) :
    base = load_preset("2bhk")
    coords = [(4.0, 3.0), (7.8, 5.8), (2.5, 6.2)]
    routers = []
    for index in range(router_count):
        x, y = coords[index]
        source = base.routers[index] if index < len(base.routers) else base.routers[0]
        routers.append(Router(
            id=f"test-ap-{index + 1}", x=x, y=y, tx_power_dbm=18.0,
            band_ghz=2.4, channel=channels[index], antenna_gain_dbi=3.0,
        ))
    return replace(base, routers=tuple(routers))


class NetworkTests(unittest.TestCase):
    def test_one_router_sinr_is_signal_over_noise_and_maps_are_valid(self):
        layout = radio_layout(1, channels=(1,))
        propagation = predict_multi_router(layout, cell_size_m=0.5)
        result = analyze_network(layout, propagation)
        expected = result.best_server_rssi_dbm - DEFAULT_NOISE_FLOOR_DBM
        np.testing.assert_allclose(result.sinr_db, expected, atol=2e-4)
        self.assertEqual(result.assignment_map.shape, result.shape)
        self.assertTrue(set(np.unique(result.coverage_class_map)).issubset({0, 1, 2, 3, 4}))
        self.assertTrue(np.all(result.throughput_mbps >= 0))
        self.assertLessEqual(float(np.max(result.throughput_mbps)), BAND_THROUGHPUT_CAP_MBPS[2.4])
        self.assertGreaterEqual(result.summary.health_score, 0)
        self.assertLessEqual(result.summary.health_score, 100)
        self.assertEqual(result.summary.total_area_m2, result.shape[0] * result.shape[1] * 0.25)

    def test_one_two_three_routers_shared_vs_different_channels(self):
        for count in (1, 2, 3):
            with self.subTest(router_count=count):
                shared = radio_layout(count, channels=tuple(1 for _ in range(count)))
                spaced_channels = (1, 6, 11)[:count]
                separate = radio_layout(count, channels=spaced_channels)
                shared_model = predict_multi_router(shared, cell_size_m=0.5)
                separate_model = predict_multi_router(separate, cell_size_m=0.5)
                shared_result = analyze_network(shared, shared_model)
                separate_result = analyze_network(separate, separate_model)
                # Layout geometry/RSSI should be invariant to channel assignment.
                np.testing.assert_allclose(shared_result.per_router_rssi_dbm,
                                           separate_result.per_router_rssi_dbm, atol=1e-5)
                if count == 1:
                    np.testing.assert_allclose(shared_result.sinr_db, separate_result.sinr_db, atol=1e-5)
                else:
                    self.assertGreater(float(np.mean(separate_result.sinr_db)),
                                       float(np.mean(shared_result.sinr_db)))
                    self.assertGreater(float(np.mean(separate_result.throughput_mbps)),
                                       float(np.mean(shared_result.throughput_mbps)))

    def test_24ghz_overlap_table_and_5ghz_non_overlapping_rule(self):
        base = Router("a", 0, 0, 18, 2.4, 1, 3)
        self.assertAlmostEqual(channel_overlap_weight(base, replace(base, id="b", channel=1)), 1.0)
        self.assertAlmostEqual(channel_overlap_weight(base, replace(base, id="b", channel=2)), 0.75)
        self.assertAlmostEqual(channel_overlap_weight(base, replace(base, id="b", channel=3)), 0.50)
        self.assertAlmostEqual(channel_overlap_weight(base, replace(base, id="b", channel=4)), 0.25)
        self.assertAlmostEqual(channel_overlap_weight(base, replace(base, id="b", channel=5)), 0.0)
        five = replace(base, band_ghz=5.0, channel=36)
        self.assertEqual(channel_overlap_weight(five, replace(five, id="c", channel=40)), 0.0)
        self.assertEqual(channel_overlap_weight(five, replace(five, id="c", channel=36)), 1.0)
        self.assertEqual(channel_overlap_weight(base, five), 0.0)

    def test_5ghz_shared_vs_different_channels(self):
        base = load_preset("2bhk")
        coords = [(4.0, 3.0), (7.8, 5.8), (2.5, 6.2)]
        for count in (2, 3):
            shared_routers = tuple(Router(f"ap-{i}", *coords[i], 18, 5.0, 36, 3) for i in range(count))
            spaced = (36, 44, 149)[:count]
            separate_routers = tuple(Router(f"ap-{i}", *coords[i], 18, 5.0, spaced[i], 3) for i in range(count))
            shared = replace(base, routers=shared_routers)
            separate = replace(base, routers=separate_routers)
            shared_result = analyze_network(shared, predict_multi_router(shared, cell_size_m=0.5))
            separate_result = analyze_network(separate, predict_multi_router(separate, cell_size_m=0.5))
            self.assertGreater(float(np.mean(separate_result.sinr_db)), float(np.mean(shared_result.sinr_db)))

    def test_roaming_overlap_detected_for_two_close_aps(self):
        base = load_preset("2bhk")
        first = Router("near-a", 4.0, 3.0, 18, 2.4, 1, 3)
        second = Router("near-b", 4.6, 3.0, 18, 2.4, 6, 3)
        layout = replace(base, routers=(first, second))
        result = analyze_network(layout, predict_multi_router(layout, cell_size_m=0.5))
        self.assertEqual(result.roaming_overlap_map.dtype, np.bool_)
        self.assertGreater(int(np.count_nonzero(result.roaming_overlap_map)), 0)
        self.assertGreaterEqual(result.summary.roaming_overlap_percentage, 0.0)

    def test_assignment_threshold_and_dead_area_stats(self):
        layout = radio_layout(1, channels=(1,))
        model = predict_multi_router(layout, cell_size_m=0.5)
        result = analyze_network(layout, model, min_association_rssi_dbm=100.0)
        self.assertTrue(np.all(result.assignment_map == -1))
        self.assertTrue(np.all(result.assignment_id_map == ""))
        self.assertTrue(np.all(result.throughput_mbps == 0.0))
        self.assertAlmostEqual(result.summary.dead_area_m2,
                               np.count_nonzero(result.coverage_class_map == 0) * 0.25)
        self.assertAlmostEqual(sum(result.summary.coverage_class_percentages.values()), 100.0, places=6)

    def test_result_summary_json_shape(self):
        layout = radio_layout(2, channels=(1, 6))
        result = analyze_network(layout, cell_size_m=0.5)
        payload = result.summary.to_dict()
        self.assertEqual(set(payload), {
            "coverage_percentage", "dead_area_m2", "p5_throughput_mbps", "median_throughput_mbps",
            "median_sinr_db", "roaming_overlap_percentage", "health_score", "total_area_m2",
            "coverage_class_percentages",
        })
        for key in ("coverage_percentage", "dead_area_m2", "p5_throughput_mbps", "median_throughput_mbps", "health_score"):
            self.assertTrue(np.isfinite(payload[key]), key)


if __name__ == "__main__":
    unittest.main()
