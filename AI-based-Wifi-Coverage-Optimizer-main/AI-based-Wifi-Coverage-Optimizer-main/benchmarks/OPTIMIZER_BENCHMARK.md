# Router optimizer benchmark

Exhaustive physics is exact only over the bounded legal candidate position pool, with two routers and their baseline band/channel/power held fixed. Optimizer additionally explores channels/powers and validates its top three proposals with the physics engine.

Positive objective deltas below mean the method scores better; positive coverage delta means more area meets the -85 dBm coverage threshold. Speed-up is exhaustive elapsed time divided by optimizer elapsed time; values below 1.0× mean the optimizer was slower.

## Summary by layout

| Layout | Optimizer Δ score vs random | vs centre | vs exhaustive | Coverage Δ vs exhaustive (pp) | Optimizer (s) | Exhaustive (s) | Speed-up |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1bhk | +0.000 | +0.000 | +0.000 | +0.00 | 1.0654 | 0.0800 | 0.07× |
| 2bhk | +0.000 | +0.000 | +0.000 | +0.00 | 1.0841 | 0.1551 | 0.14× |
| 3bhk | +0.000 | +0.000 | +0.000 | +0.00 | 1.1054 | 0.4848 | 0.44× |
| studio | +0.000 | +0.000 | +0.000 | +0.00 | 0.9435 | 0.0323 | 0.03× |
| office_floor | +0.000 | +0.000 | +0.000 | +0.00 | 1.1027 | 0.7159 | 0.65× |
| hostel_corridor | +0.000 | +0.000 | +0.000 | +0.00 | 1.1344 | 1.0458 | 0.92× |

## All methods

| Layout | Method | Coverage % | Δ coverage vs exhaustive (pp) | Δ objective vs exhaustive | Time (s) | Speed-up vs exhaustive |
|---|---|---:|---:|---:|---:|---:|
| 1bhk | random | 100.00 | +0.00 | +0.000 | 0.0053 | — |
| 1bhk | centre | 100.00 | +0.00 | +0.000 | 0.0048 | — |
| 1bhk | optimizer | 100.00 | +0.00 | +0.000 | 1.0654 | 0.07× |
| 1bhk | exhaustive_physics | 100.00 | +0.00 | +0.000 | 0.0800 | — |
| 2bhk | random | 100.00 | +0.00 | +0.000 | 0.0070 | — |
| 2bhk | centre | 100.00 | +0.00 | +0.000 | 0.0057 | — |
| 2bhk | optimizer | 100.00 | +0.00 | +0.000 | 1.0841 | 0.14× |
| 2bhk | exhaustive_physics | 100.00 | +0.00 | +0.000 | 0.1551 | — |
| 3bhk | random | 100.00 | +0.00 | +0.000 | 0.0075 | — |
| 3bhk | centre | 100.00 | +0.00 | +0.000 | 0.0079 | — |
| 3bhk | optimizer | 100.00 | +0.00 | +0.000 | 1.1054 | 0.44× |
| 3bhk | exhaustive_physics | 100.00 | +0.00 | +0.000 | 0.4848 | — |
| studio | random | 100.00 | +0.00 | +0.000 | 0.0041 | — |
| studio | centre | 100.00 | +0.00 | +0.000 | 0.0039 | — |
| studio | optimizer | 100.00 | +0.00 | +0.000 | 0.9435 | 0.03× |
| studio | exhaustive_physics | 100.00 | +0.00 | +0.000 | 0.0323 | — |
| office_floor | random | 100.00 | +0.00 | +0.000 | 0.0052 | — |
| office_floor | centre | 100.00 | +0.00 | +0.000 | 0.0053 | — |
| office_floor | optimizer | 100.00 | +0.00 | +0.000 | 1.1027 | 0.65× |
| office_floor | exhaustive_physics | 100.00 | +0.00 | +0.000 | 0.7159 | — |
| hostel_corridor | random | 100.00 | +0.00 | +0.000 | 0.0112 | — |
| hostel_corridor | centre | 100.00 | +0.00 | +0.000 | 0.0160 | — |
| hostel_corridor | optimizer | 100.00 | +0.00 | +0.000 | 1.1344 | 0.92× |
| hostel_corridor | exhaustive_physics | 100.00 | +0.00 | +0.000 | 1.0458 | — |

Measured wall time for all layouts: 9.055 s.
Proposal engine reported by optimizer: physics_fallback.
All values are simulator outputs on synthetic presets; not RF field measurements.
Coverage reached 100% for every preset in this run, so coverage alone saturated and could not discriminate placements; score deltas also reflect fifth-percentile throughput and health.
The optimizer varies TX power/channel and then uses physics to verify finalists, while the exhaustive baseline enumerates bounded position pairs at fixed baseline radio settings. This is a practical comparator, not identical search-space exhaustive optimality.
