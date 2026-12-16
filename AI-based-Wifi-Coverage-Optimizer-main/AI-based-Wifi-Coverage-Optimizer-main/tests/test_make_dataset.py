from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ml.layout_generator import generate_layout
from ml.make_dataset import _build_sample, _shard_arrays, create_dataset, split_layout_ids
from ml.training_data import NPZShardDataset


class DatasetBuilderTests(unittest.TestCase):
    def test_split_groups_never_cross_splits_and_are_deterministic(self):
        ids = [f"layout-{i}" for i in range(100)] + ["layout-1", "layout-2"]
        a = split_layout_ids(ids, 77)
        b = split_layout_ids(ids, 77)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 100)
        self.assertEqual(sum(value == "train" for value in a.values()), 80)
        self.assertEqual(sum(value == "val" for value in a.values()), 10)
        self.assertEqual(sum(value == "test" for value in a.values()), 10)

    def test_small_split_has_nonempty_train_val_test(self):
        result = split_layout_ids(["a", "b", "c"], 5)
        self.assertEqual(set(result.values()), {"train", "val", "test"})

    def test_single_router_features_have_expected_shape_and_semantics(self):
        layout = generate_layout(411, layout_id="test-layout")
        tensors, meta = _build_sample(layout, layout.routers[0], 32, 411, split="train")
        X, y = tensors["X"], tensors["y"]
        self.assertEqual(X.shape, (6, 32, 32))
        self.assertEqual(y.shape, (32, 32))
        self.assertEqual(X.dtype, np.float32)
        self.assertEqual(y.dtype, np.float32)
        self.assertEqual(float(X[3, 0, 0]), layout.routers[0].band_ghz)
        self.assertAlmostEqual(float(X[4, 0, 0]), layout.routers[0].tx_power_dbm, places=5)
        self.assertGreater(float(X[5, 0, 0]), 0.0)
        self.assertEqual(int(np.count_nonzero(X[1])), 1)
        self.assertTrue(np.all(np.isfinite(X)))
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertEqual(meta["layout_id"], "test-layout")
        self.assertIn('"routers": [', meta["layout_json"])

    def test_shard_roundtrips_without_pickle(self):
        layout = generate_layout(812, layout_id="one")
        sample, meta = _build_sample(layout, layout.routers[0], 24, 812, split="train")
        arrays = _shard_arrays([sample["X"]], [sample["y"]], [meta])
        output = io.BytesIO()
        np.savez_compressed(output, **arrays)
        output.seek(0)
        with np.load(output, allow_pickle=False) as loaded:
            self.assertEqual(loaded["X"].shape, (1, 6, 24, 24))
            self.assertEqual(loaded["y"].shape, (1, 24, 24))
            self.assertEqual(str(loaded["layout_id"][0]), "one")
            self.assertIn("layout_json", loaded.files)

    def test_end_to_end_smoke_dataset_writes_ood_and_statistics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "dataset"
            stats = create_dataset(mode="fast", seed=32001, output=output, workers=1,
                                   shard_size=2, samples_override=6, resolution_override=24,
                                   include_ood=True)
            self.assertEqual(stats["generated_sample_count"], 6)
            self.assertEqual(stats["split_counts"], {"train": 4, "val": 1, "test": 1})
            self.assertEqual(stats["ood_layout_count"], 6)
            self.assertGreater(stats["ood_sample_count"], 0)
            self.assertEqual(stats["split_group_leakage_check"], "passed")
            self.assertTrue((output / "manifest.json").is_file())
            self.assertTrue((output / "dataset_stats.json").is_file())
            self.assertTrue((output / "dataset_stats.md").is_file())
            self.assertEqual(len(list((output / "ood").glob("*.npz"))), 6)
            dataset = NPZShardDataset(output, "train")
            x, extra, mask = dataset[0]
            self.assertEqual(x.shape, (6, 24, 24))
            self.assertEqual(extra.shape, (1, 24, 24))
            self.assertEqual(mask.shape, (1, 24, 24))
            self.assertTrue(np.all(extra >= 0))
            for split in ("train", "val", "test"):
                shard_paths = list((output / split).glob("*.npz"))
                self.assertTrue(shard_paths, split)
                with np.load(shard_paths[0], allow_pickle=False) as shard:
                    self.assertEqual(shard["X"].shape[1:], (6, 24, 24))
                    self.assertEqual(shard["y"].shape[1:], (24, 24))
                    self.assertEqual(shard["mask"].shape[1:], (24, 24))
                    self.assertIn("antenna_gain_dbi", shard.files)


if __name__ == "__main__":
    unittest.main()
