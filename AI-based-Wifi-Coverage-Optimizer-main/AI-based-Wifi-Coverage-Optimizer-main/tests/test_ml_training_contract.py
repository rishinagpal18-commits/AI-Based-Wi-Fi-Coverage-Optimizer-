from __future__ import annotations

import json
import unittest
from pathlib import Path

from ml.train import parse_args

ROOT = Path(__file__).resolve().parents[1]


class MLTrainingContractTests(unittest.TestCase):
    def test_smoke_test_cli_argument_and_report_path_parse_without_torch(self):
        args = parse_args(["--smoke-test", "--report", "temp-smoke-report.json"])
        self.assertTrue(args.smoke_test)
        self.assertEqual(args.report, Path("temp-smoke-report.json"))
        self.assertEqual(args.mode, "fast")

    def test_colab_notebook_is_valid_and_contains_full_pipeline(self):
        path = ROOT / "notebooks" / "wifi_twin_step6_train.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        cell_text = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        for expected in ("--smoke-test", "--full", "ml.evaluate", "ml.export_onnx", "files.download"):
            self.assertIn(expected, cell_text)

    def test_ml_dependencies_are_separate_from_core_requirements(self):
        core = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        ml = (ROOT / "requirements-ml.txt").read_text(encoding="utf-8").lower()
        self.assertNotIn("torch", core)
        for package in ("torch", "onnx", "onnxruntime"):
            self.assertIn(package, ml)


if __name__ == "__main__":
    unittest.main()
