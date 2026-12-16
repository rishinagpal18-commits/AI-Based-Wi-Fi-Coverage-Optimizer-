from __future__ import annotations

import unittest

import numpy as np

from ml.evaluate import Metrics


class EvaluationMetricTests(unittest.TestCase):
    def test_perfect_rssi_predictions_have_zero_error_and_perfect_dead_zone_f1(self):
        truth = np.array([[-95.0, -80.0], [-60.0, -90.0]], dtype=np.float32)
        mask = np.ones_like(truth)
        metric = Metrics()
        metric.update(truth, truth.copy(), mask)
        result = metric.result()
        self.assertEqual(result["pixel_count"], 4)
        self.assertEqual(result["rmse_db"], 0.0)
        self.assertEqual(result["mae_db"], 0.0)
        self.assertEqual(result["dead_zone_f1"], 1.0)
        self.assertLessEqual(result["p90_absolute_error_db"], 0.02)

    def test_masked_cells_do_not_count_in_metrics(self):
        truth = np.array([[-90.0, -50.0]], dtype=np.float32)
        prediction = np.array([[-80.0, -100.0]], dtype=np.float32)
        mask = np.array([[1.0, 0.0]], dtype=np.float32)
        metric = Metrics()
        metric.update(truth, prediction, mask)
        result = metric.result()
        self.assertEqual(result["pixel_count"], 1)
        self.assertEqual(result["mae_db"], 10.0)
        self.assertEqual(result["dead_zone_f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
