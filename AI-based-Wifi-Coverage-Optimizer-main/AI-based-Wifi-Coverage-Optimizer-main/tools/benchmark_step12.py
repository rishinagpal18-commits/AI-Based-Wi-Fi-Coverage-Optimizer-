"""Run repeatable local physics/report benchmarks and persist measured results."""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import scipy  # noqa: E402

from core.config import configure_logging, load_config  # noqa: E402
from services.service import WifiTwinService  # noqa: E402


def summarize(samples: list[float]) -> dict[str, float]:
    sorted_samples = sorted(samples)
    p95_index = min(len(sorted_samples) - 1, int(np.ceil(0.95 * len(sorted_samples))) - 1)
    return {
        "min_ms": round(min(samples), 3),
        "median_ms": round(statistics.median(samples), 3),
        "mean_ms": round(statistics.mean(samples), 3),
        "p95_ms": round(sorted_samples[p95_index], 3),
        "max_ms": round(max(samples), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3, help="Measured repetitions per layout (1-20)")
    parser.add_argument("--cell-size", type=float, default=0.5, help="Physics grid cell size (0.05-2.0 m)")
    parser.add_argument("--output", default="benchmarks/step12_benchmark.json")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 20:
        parser.error("--repeats must be between 1 and 20")
    if not 0.05 <= args.cell_size <= 2.0:
        parser.error("--cell-size must be between 0.05 and 2.0 metres")
    configure_logging(load_config())
    service = WifiTwinService(cache_size=0)
    layouts_dir = ROOT / "examples" / "presets"
    results: list[dict[str, object]] = []
    for path in sorted(layouts_dir.glob("*.json")):
        layout = json.loads(path.read_text(encoding="utf-8"))
        timings: list[float] = []
        last = None
        for _ in range(args.repeats):
            started = time.perf_counter()
            last = service.predict({"layout": layout, "engine": "physics", "cell_size_m": args.cell_size})
            timings.append((time.perf_counter() - started) * 1000.0)
        assert last is not None
        results.append({
            "layout": path.stem,
            "walls": len(layout.get("walls", [])),
            "routers": len(layout.get("routers", [])),
            "grid_rows": last["grid"]["rows"],
            "grid_cols": last["grid"]["cols"],
            "grid_cells": last["grid"]["rows"] * last["grid"]["cols"],
            "metrics": {key: last["metrics"].get(key) for key in
                        ("coverage_percentage", "dead_area_m2", "health_score", "p5_throughput_mbps")},
            "timing": summarize(timings),
        })
    payload = {
        "benchmark": "wifi_twin_step12_physics_prediction",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "measurement_type": "real local execution timing; synthetic/example floor plans and physics simulator, not RF field measurements",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "engine": "physics",
        "cell_size_m": args.cell_size,
        "repeats_per_layout": args.repeats,
        "cache_enabled": False,
        "results": results,
    }
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Benchmark results written to {output}")
    print("Timings are local runtime measurements on example layouts; they are not claims about real-world Wi-Fi performance.")
    for result in results:
        timing = result["timing"]
        print(f"{result['layout']}: grid={result['grid_rows']}x{result['grid_cols']} "
              f"median={timing['median_ms']:.3f} ms p95={timing['p95_ms']:.3f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
