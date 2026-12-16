from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.presets import load_preset
from core.propagation import predict_rssi_grid
from ml.inference import predict_rssi
from ml.layout_generator import generate_layout
from ml.make_dataset import _build_sample, _shard_arrays
from ml.training_data import sample_from_arrays
from ml.evaluate import wall_crossing_count_map


class MLStep6NonTorchTests(unittest.TestCase):
    def test_missing_model_falls_back_to_physics(self):
        layout = load_preset("studio")
        missing = Path(tempfile.gettempdir()) / "wifi_twin_model_definitely_missing.onnx"
        if missing.exists():
            missing.unlink()
        result = predict_rssi(layout, model_path=missing, resolution=32)
        expected = predict_rssi_grid(layout, layout.routers[0], cell_size_m=result.cell_size_m,
                                     bounds=(result.x_coords_m[0] - result.cell_size_m / 2,
                                             result.y_coords_m[0] - result.cell_size_m / 2,
                                             result.x_coords_m[-1] + result.cell_size_m / 2 - result.cell_size_m * 1e-12,
                                             result.y_coords_m[-1] + result.cell_size_m / 2 - result.cell_size_m * 1e-12))
        self.assertEqual(result.method, "physics_fallback")
        self.assertIn("not found", result.fallback_reason)
        self.assertEqual(result.rssi_dbm.shape, (32, 32))
        np.testing.assert_allclose(result.rssi_dbm, expected.rssi_dbm, rtol=0, atol=1e-5)

    def test_dataset_target_is_excess_loss_and_has_mask(self):
        layout = generate_layout(818, layout_id="residual-layout")
        tensors, meta = _build_sample(layout, layout.routers[0], 24, 818, split="train")
        arrays = _shard_arrays([tensors["X"]], [tensors["y"]], [meta])
        with np.load(self._to_npz(arrays), allow_pickle=False) as shard:
            sample = sample_from_arrays(shard, 0)
        self.assertEqual(sample.excess_loss_db.shape, (24, 24))
        self.assertEqual(sample.mask.shape, (24, 24))
        self.assertTrue(np.all(sample.excess_loss_db >= 0))
        self.assertGreater(float(sample.mask.sum()), 0)
        self.assertLess(float(sample.mask.sum()), 24 * 24)
        self.assertGreaterEqual(sample.antenna_gain_dbi, 0)

    @staticmethod
    def _to_npz(arrays):
        import io
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        buffer.seek(0)
        # tests use this helper only to keep the array archive alive in memory
        return buffer

    def test_wall_count_map_shape_and_nonnegative(self):
        layout = generate_layout(9021, layout_id="wall-count-layout")
        tensors, meta = _build_sample(layout, layout.routers[0], 24, 9021, split="test")
        arrays = _shard_arrays([tensors["X"]], [tensors["y"]], [meta])
        import io
        output = io.BytesIO()
        np.savez_compressed(output, **arrays)
        output.seek(0)
        with np.load(output, allow_pickle=False) as shard:
            record = sample_from_arrays(shard, 0)
        wall_counts = wall_crossing_count_map(record)
        self.assertEqual(wall_counts.shape, (24, 24))
        self.assertTrue(np.all(wall_counts >= 0))
        self.assertGreater(float(wall_counts.max()), 0.0)


if __name__ == "__main__":
    unittest.main()
