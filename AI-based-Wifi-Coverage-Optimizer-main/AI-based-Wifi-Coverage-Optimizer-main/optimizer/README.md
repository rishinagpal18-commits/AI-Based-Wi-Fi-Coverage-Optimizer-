# wifi_twin router optimizer — Step 10

The optimizer proposes router positions, channels, bands and TX power settings, and always re-scores the top candidates with `core.propagation` + `core.network` before returning a result. The default search budget is **10 seconds**, `seed=20261010`, objective `balanced`, and minimum wall-surface clearance `0.30 m`.

## How it works

1. Candidate positions are sampled inside `detect_rooms()` polygons, or the layout bounding box if no room face is detected. When `allowed_zones` is omitted any detected room is permitted; a zone can specify `room_id`, `bounds` (`x_min`, `x_max`, `y_min`, `y_max`) or a polygon of `{x,y}` points / coordinate pairs.
2. Each location is filtered by physical wall-surface clearance: point-to-wall-centreline distance must be at least `min_wall_distance_m + wall.thickness_m / 2`.
3. `ml.inference.predict_rssi` creates proposal maps. A compatible trained ONNX U-Net is used when available. If the model/runtime is absent or fails to load, the inference adapter transparently returns physics output and the optimizer reports `proposal_engine_used="physics_fallback"`.
4. A greedy -75 dBm coverage-seeding pass selects initial positions, then fixed-seed simulated annealing varies location, transmit power (12, 16, 20, 24 dBm) and legal channels. Objectives are heuristics: `max_coverage` weights coverage most, `balanced` mixes coverage/p5 throughput/health, and `min_cost` penalizes larger router counts and higher TX power.
5. The three highest distinct proposal states are evaluated again by the physics simulator. The highest physics score (or target-coverage-aware result for `find_minimum`) is returned with before/after metrics and per-router settings. The final physics verification can make total elapsed time slightly exceed the proposal search budget.
6. **Physics fine-tuning** (on by default, `fine_tune=true`). The coarse pool often misses the best spot, so the physics winner is polished: (a) *relocation* — each router in turn tries every legal point on a 1 m grid while the others stay fixed, repeated until no router wants to move; (b) *local steps* — 8-direction moves of 1.0 → 0.5 → 0.25 m plus every TX power and legal channel. A change is kept only if the physics score rises, and the final result is re-verified with the full multi-router physics call. Budget: `fine_tune_budget_s` (default 30 % of `time_budget_s`, clamped 0.2–4 s), **added on top of** the search budget. The result's `fine_tuning` field reports start/final score, trials and relocations.

   On a strict −67 dBm test (see `tests/test_optimizer_optimality.py`) this closed the gap to a dense brute-force search from up to 0.6 points to 0 on all 8 checked cases (1 and 2 routers; office_floor, hostel_corridor, 3bhk, 2bhk).

## API

`POST /api/optimize` returns JSON. `POST /api/optimize/stream` returns SSE frames (`event: progress`, then `event: result` or `event: error`). Both HTTP adapters use `services.service.WifiTwinService.optimize`.

Example body:

```json
{
  "layout": "<valid layout v1 object>",
  "router_count": 2,
  "objective_preset": "balanced",
  "time_budget_s": 10,
  "seed": 20261010,
  "min_wall_distance_m": 0.3,
  "physics_cell_size_m": 0.5
}
```

For minimum router count, set `find_minimum: true`, `max_router_count`, and `target_coverage_pct`. If no `router_count` is supplied, the current layout's router count is used. Layouts need at least one existing router to provide the default band and radio settings.

## Benchmark reproduction

```bat
python -m optimizer.benchmark --time-budget 0.8 --candidate-count 48 --output-dir benchmarks
```

Benchmark fix: added routers now take a free channel (previously the 1bhk baseline's second router reused channel 6 and interfered with the first, making the optimizer look +7.8 better than exhaustive for an unfair reason). The report includes six handmade presets, a seeded random N=2 placement, centre-of-house heuristic, and a bounded exhaustive physics search. The exhaustive method enumerates all sufficiently separated pairs from the legal candidate pool and caches per-router physics maps at a 0.75 m pitch; it holds each router's baseline band/channel/power fixed. It is exhaustive only within that reduced position space, not all continuous placements or radio combinations. Runtime is reported per method. Speed-up is exhaustive elapsed time / optimizer elapsed time, so values below 1.0× mean the optimizer was slower.

The checked-in run is a sandbox measurement on synthetic presets. It had no trained ONNX model, so all optimizer rows report physics fallback; do not interpret these numbers as AI model speed. All six presets reached 100% coverage at the current -85 dBm threshold, so coverage deltas are saturated. Objective scores also include fifth-percentile throughput and health score. The coefficients, material losses, estimated throughput and health score are assumptions, not measured RF.

## UI workflow

Open the editor's **Optimize** tab. Review ghost APs, before/after statistics and each router's channel, TX power and position. Ghosts are not applied to the layout until you click **Apply verified positions**; **Hide suggestions** clears them without modifying the current router positions.
