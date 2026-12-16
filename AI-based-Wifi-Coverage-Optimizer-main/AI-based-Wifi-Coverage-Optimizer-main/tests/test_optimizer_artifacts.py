from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class OptimizerArtifactTests(unittest.TestCase):
    def test_six_layout_benchmark_is_machine_readable_and_documented(self):
        report_path = ROOT / "benchmarks" / "optimizer_benchmark.json"
        markdown_path = ROOT / "benchmarks" / "OPTIMIZER_BENCHMARK.md"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        names = {row["layout"] for row in report["results"] if row.get("status") == "ok"}
        self.assertGreaterEqual(len(names), 5)
        self.assertTrue({"random", "centre", "optimizer", "exhaustive_physics"}.issubset(set(report["results"][0]["methods"])))
        self.assertTrue(all("optimizer_speedup_vs_exhaustive" in row for row in report["results"] if row.get("status") == "ok"))
        md = markdown_path.read_text(encoding="utf-8")
        self.assertIn("Summary by layout", md)
        self.assertIn("Proposal engine reported by optimizer", md)
        self.assertIn("not RF field measurements", md)


if __name__ == "__main__":
    unittest.main()
