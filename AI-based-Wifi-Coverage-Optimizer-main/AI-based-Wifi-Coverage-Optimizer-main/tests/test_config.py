from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from core.config import DEFAULTS, load_config


class TestConfig(unittest.TestCase):
    def test_defaults_include_local_offline_policy(self):
        self.assertTrue(DEFAULTS["offline_mode"])
        self.assertEqual(DEFAULTS["default_engine"], "physics")
        self.assertEqual(DEFAULTS["host"], "127.0.0.1")

    def test_config_file_overrides_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"port": 8123, "cache_size": 0}), encoding="utf-8")
            loaded = load_config(path)
        self.assertEqual(loaded["port"], 8123)
        self.assertEqual(loaded["cache_size"], 0)
        self.assertTrue(loaded["offline_mode"])

    def test_environment_override_for_grid_safety_limit(self):
        with patch.dict(os.environ, {"WIFITWIN_MAX_GRID_CELLS": "12345"}):
            loaded = load_config(Path(__file__).resolve().parents[1] / "config.json")
        self.assertEqual(loaded["max_grid_cells"], 12345)

    def test_invalid_port_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"port": 70000}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "port"):
                load_config(path)

    def test_non_object_json_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON object"):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
