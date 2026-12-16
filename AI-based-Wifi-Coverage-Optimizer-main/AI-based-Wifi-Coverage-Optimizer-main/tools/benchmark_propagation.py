"""Measure seconds per router at 0.25 m cells on three representative presets."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.layout import Layout
from core.presets import build_preset
from core.propagation import predict_rssi_grid

BENCHMARK_PRESETS = ("1bhk", "office_floor", "hostel_corridor")
REPEATS = 7
CELL_SIZE_M = 0.25
OUT_JSON = ROOT / "benchmarks" / "propagation_benchmark.json"
OUT_MD = ROOT / "BENCHMARKS.md"


def _cpu_description() -> str:
    name = platform.processor().strip()
    if name:
        return name
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "not reported by platform"


def run_benchmarks() -> dict:
    results = []
    for name in BENCHMARK_PRESETS:
        layout = build_preset(name)
        router_runs = []
        for router in layout.routers:
            # Warm-up before recording timings.
            predict_rssi_grid(layout, router, cell_size_m=CELL_SIZE_M)
            durations = []
            for _ in range(REPEATS):
                start = time.perf_counter()
                prediction = predict_rssi_grid(layout, router, cell_size_m=CELL_SIZE_M)
                durations.append(time.perf_counter() - start)
            router_runs.append({
                "router_id": router.id,
                "median_seconds": statistics.median(durations),
                "min_seconds": min(durations),
                "max_seconds": max(durations),
                "repeats": REPEATS,
                "grid_shape": list(prediction.shape),
            })
        results.append({
            "preset": name,
            "router_count": len(layout.routers),
            "cell_size_m": CELL_SIZE_M,
            "per_router": router_runs,
            "median_seconds_per_router": statistics.median(r["median_seconds"] for r in router_runs),
        })
    return {
        "method": "predict_rssi_grid full-call elapsed time, including grid creation and material JSON load",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": _cpu_description(),
        "numpy": __import__("numpy").__version__,
        "scipy": __import__("scipy").__version__,
        "cell_size_m": CELL_SIZE_M,
        "repeats_per_router_after_warmup": REPEATS,
        "presets": results,
    }


def write_report(payload: dict) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Propagation benchmark results",
        "",
        "These timings were measured by `tools/benchmark_propagation.py` in the environment recorded below. They are observations from this run, not performance guarantees.",
        "",
        f"- Python: `{payload['python']}`",
        f"- Platform: `{payload['platform']}`",
        f"- CPU: `{payload['cpu']}`",
        f"- NumPy / SciPy: `{payload['numpy']}` / `{payload['scipy']}`",
        f"- Grid cell size: `{payload['cell_size_m']} m`",
        f"- Repeats per router after warm-up: `{payload['repeats_per_router_after_warmup']}`",
        f"- Timing scope: {payload['method']}.",
        "",
        "| Preset | Routers | Grid rows × cols | Median seconds/router | Min–max router median (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in payload["presets"]:
        shapes = ", ".join("×".join(map(str, r["grid_shape"])) for r in item["per_router"])
        medians = [r["median_seconds"] for r in item["per_router"]]
        lines.append(f"| `{item['preset']}` | {item['router_count']} | {shapes} | {item['median_seconds_per_router']:.6f} | {min(medians):.6f}–{max(medians):.6f} |")
        for router in item["per_router"]:
            lines.append(f"| ↳ `{router['router_id']}` | — | {'×'.join(map(str, router['grid_shape']))} | {router['median_seconds']:.6f} | {router['min_seconds']:.6f}–{router['max_seconds']:.6f} observed |")
    lines += [
        "",
        "## Interpretation",
        "",
        "The figures are single-environment microbenchmarks. They include the model call's grid construction and material-library read. They do not measure HTTP overhead, browser rendering, interference/speed prediction, a learned model, or Windows-native execution. CPU load, Python/SciPy builds, and filesystem cache may change the result.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    payload = run_benchmarks()
    write_report(payload)
    for item in payload["presets"]:
        print(f"{item['preset']}: median {item['median_seconds_per_router']:.6f} s/router; {item['router_count']} router(s)")
    print(f"Wrote {OUT_MD.relative_to(ROOT)} and {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
