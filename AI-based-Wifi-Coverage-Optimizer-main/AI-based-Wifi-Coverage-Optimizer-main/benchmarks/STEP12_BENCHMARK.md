# Step 12 benchmark - measured local run

**Run date:** 2026-10-10 (UTC)  
**Command:** `python tools/benchmark_step12.py --repeats 3 --output benchmarks/step12_benchmark.json`  
**Environment:** Python 3.13.5, Linux x86_64, NumPy 2.3.5, SciPy 1.17.0  
**Engine:** physics; grid cell size 0.5 m; three measured calls per example layout; prediction cache disabled.

These are timings from an actual local execution of the simulator with bundled example floor plans. They are **not** Wi-Fi field measurements and do not validate real-world RF accuracy. The example layouts used in this run reported 100% simulated coverage; that is a property of the bundled examples and selected simulation parameters, not a general accuracy claim.

| Example layout | Grid cells | Routers | Median prediction time | P95 prediction time |
|---|---:|---:|---:|---:|
| studio | 165 | 1 | 2.439 ms | 2.891 ms |
| 1bhk | 285 | 1 | 3.669 ms | 4.310 ms |
| 2bhk | 357 | 2 | 7.630 ms | 7.632 ms |
| 3bhk | 475 | 3 | 19.127 ms | 19.159 ms |
| office_floor | 925 | 3 | 15.195 ms | 15.822 ms |
| hostel_corridor | 697 | 2 | 21.723 ms | 22.999 ms |

The full JSON output includes minimum, mean, maximum, layout metrics and environment metadata. Timings are machine- and workload-dependent; re-run the command on the demo machine before presenting performance numbers as representative of that machine.
