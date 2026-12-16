# wifi_twin — Product and Engineering Specification (Steps 1–10)

**Status:** Steps 1–10 code paths are implemented, including the editor, live analysis, optimizer and both backend adapters. Learned proposal scoring requires a trained compatible ONNX model; absent that file the optimizer explicitly falls back to physics. The Step 10 benchmark in this sandbox used that fallback, not a trained model. Simulator coefficients remain assumptions and real-world RF calibration has not been performed.

## 1. Product goal

`wifi_twin` lets a user draw or import a floor plan, describe walls and openings, place multiple Wi-Fi routers, and eventually inspect predicted signal strength, interference, and estimated speed. An optimizer will recommend router positions and channels. The first release is a transparent engineering model; any learned model must be compared against the physics baseline and calibrated data before being presented as trustworthy.

## 2. Compatibility and dependency rules

- Supported runtime: Windows, Python 3.10 or newer.
- Core numerical engine dependencies: **NumPy and SciPy only**. Core layout validation currently uses Python's standard library and does not import either library.
- The Step 1 REST scaffold uses `http.server`; no web framework is required.
- Tests use `unittest` and run via `python -m unittest` from the repository root.
- Geometry coordinates, wall thicknesses, opening offsets/widths, room-label positions, and scale distances are in metres. Background-image pixel coordinates are explicitly in pixels.
- The propagation baseline has a reproducible benchmark report in `BENCHMARKS.md`, measured in the recorded Linux environment; this does not establish Windows laptop latency or measured RF accuracy. Material coefficients are labelled assumptions below.

## 3. Layout JSON schema v1

The canonical schema is [`layout.schema.json`](layout.schema.json), JSON Schema Draft 2020-12. Example documents are in `examples/`.

### 3.1 Top-level object

Required:

- `schema_version`: integer constant `1`.
- `units`: string constant `"m"`.
- `walls`: array of wall segments; at least one wall is required for v1.
- `routers`: array with at least one router.

Optional:

- `layout_id`, `name`: stable ID and user-facing label.
- `room_labels`: labels with a world-coordinate anchor, `[{"label":"Kitchen","x":4.2,"y":3.1}]`.
- `background_image`: image path plus scale reference, described below.
- `metadata`: extra application metadata. It is not used by the propagation model.

World coordinates use a Cartesian floor-plan frame in metres. The origin and orientation are chosen by the user; `x` increases rightward and `y` upward in the editor. Coordinates are allowed to be negative so imported plans can be translated without rewriting geometry.

### 3.2 Walls and endpoints

Each wall has:

```json
{
  "id": "wall-01",
  "start": {"x": 0.0, "y": 0.0},
  "end": {"x": 4.0, "y": 0.0},
  "thickness_m": 0.12,
  "material": "drywall",
  "openings": []
}
```

`start` and `end` define the segment endpoints; equal endpoints are invalid. `thickness_m` must be finite and greater than zero. `material` must name an entry in `materials.json`. Walls may be horizontal, vertical, or angled; joins and room closure are not required by the data contract because rough imported sketches may be incomplete.

### 3.3 Openings on a wall

`openings` is optional and embedded in its host wall. Each opening has `kind`, `offset_m`, and `width_m`:

- `doorway`: a pass-through with no added opening-material attenuation.
- `closed_door`: uses `material` when supplied; otherwise defaults to `wood`.
- `window`: uses `material` when supplied; otherwise defaults to `glass`.

`offset_m` measures distance along the host wall from its `start` endpoint toward `end`; it is not a global x/y value. `offset_m` must be non-negative, `width_m` must be positive, and `offset_m + width_m` may not exceed the host wall length. A doorway must not specify a material override. Closed doors may specify `wood` or `metal_door`, for example; window materials can be overridden if the user knows the glazing type. Overlapping openings on the same wall are rejected by layout validation because their geometry is ambiguous.

### 3.4 Routers

Required router fields:

```json
{
  "id": "router-main",
  "x": 2.0,
  "y": 3.0,
  "tx_power_dbm": 18,
  "band_ghz": 2.4,
  "channel": 1,
  "antenna_gain_dbi": 2
}
```

`band_ghz` is `2.4` or `5`. The v1 channel set is 1–14 for 2.4 GHz, and 36, 40, 44, 48, 52, 56, 60, 64, 100, 104, 108, 112, 116, 120, 124, 128, 132, 136, 140, 144, 149, 153, 157, 161, or 165 for 5 GHz. This is a schema-level common-channel set, **not** a regulatory-domain guarantee. A future deployment setting must apply country-specific channel and transmit-power rules. Power is in dBm and antenna gain is in dBi.

Router coordinates are not currently forced to lie inside a wall-defined polygon because many rough sketches are not closed polygons. A later geometry-quality check should flag routers outside the plausible floor footprint without silently moving them.

### 3.5 Optional background image and scale

```json
{
  "background_image": {
    "path": "assets/floor-plan.png",
    "scale": {
      "pixel_start": [100, 100],
      "pixel_end": [300, 100],
      "distance_m": 4.0
    }
  }
}
```

`path` is relative to the layout file or the application's configured asset root. `pixel_start` and `pixel_end` are two-point pixel coordinates on the image; `distance_m` is the known real-world distance between those pixel points. This gives a scale calibration. The editor remains responsible for translation/rotation and for explicitly aligning the image and drawn geometry. Image existence is an editor/import concern rather than a JSON-shape validation concern.

## 4. Editable material library

The canonical, editable file is [`materials.json`](materials.json). Keys `"2.4"` and `"5"` under `loss_db_per_cm` represent GHz bands; values are assumed attenuation coefficients in dB per centimetre of material thickness. All six initial entries are tagged `source.type: "assumption"`; they are **not citations, laboratory measurements, or universal material constants**.

| Material key | Initial 2.4 GHz assumption (dB/cm) | Initial 5 GHz assumption (dB/cm) | Evidence tag |
|---|---:|---:|---|
| `drywall` | 0.20 | 0.28 | assumption |
| `brick` | 0.35 | 0.50 | assumption |
| `concrete_rcc` | 0.70 | 0.95 | assumption |
| `glass` | 0.08 | 0.12 | assumption |
| `wood` | 0.18 | 0.25 | assumption |
| `metal_door` | 1.20 | 1.60 | assumption |

These seeds are editable placeholders selected to exercise material-aware modelling. Real loss depends on composition, moisture, thickness, reinforcement, coatings, incidence angle, gaps, and building construction. In particular, metal-door behaviour should ultimately be calibrated as a whole-barrier loss rather than trusted as a universal linear dB/cm rule. A measured source may replace an assumption only when its conditions, frequency, units, and applicability are recorded in the `source` object.

Planned baseline interpretation: a ray crossing a wall receives material attenuation based on the configured coefficient and thickness, with opening intervals substituting their opening behavior/material. The engine must document how it handles multiple crossings, corners, and diffraction; none of those modelling choices should be hidden behind the heatmap UI.

## 5. REST API contract

The Step 1 API is dependency-free and binds to `127.0.0.1:8000` for local development.

| Method and path | Step 1 status | Contract |
|---|---|---|
| `GET /health` | Implemented | Returns service status and step number. |
| `GET /api/v1/materials` | Implemented | Returns the editable material library with evidence tags. |
| `GET /api/v1/layouts/schema` | Implemented | Returns `layout.schema.json`. |
| `POST /api/v1/layouts/validate` | Implemented | Body is a layout JSON object; returns `{valid, errors}`; invalid layout returns HTTP 422. |
| `POST /api/v1/predict` | Contract only; core engine exists | Future body: `{layout, options?}`. Future response: signal heatmap grid and per-router contributions, with interference/speed fields added after those models exist. Returns HTTP 501 until the REST route is wired to `core.propagation`. |
| `POST /api/v1/optimize` | Contract only | Future body: `{layout, objective?, constraints?}`. Future response: candidate router positions/channels, objective summary, and before/after comparison. Returns HTTP 501 until optimization is implemented. |

The core propagation engine is implemented, but the REST prediction route is not wired to it yet. The prediction response must make units, coordinate origin, grid spacing, signal units, interference definition, and speed-estimation assumptions explicit. A speed estimate must not be represented as a measured throughput result. The optimizer must preserve user constraints and return its candidate layout rather than mutating the user's saved layout silently.

## 6. Performance and quality targets

- **Prediction latency target:** under 100 ms for a 20 m × 15 m floor plan on a laptop CPU. This is a target supplied for the project. `BENCHMARKS.md` records measured full-call timings at 0.25 m cells for three representative presets on the current Linux CPU; those timings are not a test of a Windows laptop or of every 20 m × 15 m layout.
- Correctness: all example layouts validate; opening offsets must fit their host segment; unknown materials and band/channel mismatches are rejected.
- Developer workflow: `python -m unittest` runs tests without a third-party test runner.
- Dependency boundary: no dependency beyond NumPy/SciPy may be added to the numerical core without an explicit architecture decision.
- Model evaluation (future): compare predictions with survey measurements and report error distributions rather than presenting a single unqualified accuracy claim.

## 7. MVP versus stretch

### MVP

1. Draw/edit wall segments with thickness and material.
2. Add doorway, closed-door, and window intervals to walls.
3. Place multiple routers with band, channel, transmit power, and antenna gain.
4. Validate and save/load layout v1 JSON; import a background image with a scale reference.
5. Generate a baseline received-signal heatmap and distinguish each router's contribution.
6. Estimate co-channel/adjacent-channel interference with documented assumptions.
7. Recommend router positions/channels under user constraints and compare before/after output.
8. Package a repeatable Windows demo and collect ground-truth measurements for calibration.

### Stretch

- Train or fine-tune a learned correction model on measured buildings, with uncertainty estimates.
- Detect workload/environment drift and recommend when a site survey is stale.
- Add multiple floors, stairwells, ceiling/floor materials, furniture, human occupancy, and time-varying interference.
- Add regulatory-domain configuration, 6 GHz, mesh backhaul, and router-specific antenna patterns.
- Add collaborative editing, project persistence, and report export.

## 8. Demo storyline

1. Open the intentionally messy real-house example and point out irregular/angled walls, mixed materials, doors, windows, and several routers.
2. Validate the layout and explain that the editable coefficients are assumptions, not field measurements.
3. Show the generated signal heatmap and per-router contribution maps for the six presets; explain that this physics baseline is still assumption-driven.
4. Highlight a weak-coverage region and compare 2.4 GHz and 5 GHz behaviour under the current model assumptions.
5. Run the optimizer, compare router position/channel recommendations, and show the before/after coverage and interference views.
6. Finish with a caveat: the demo demonstrates a workflow and model, while trustworthy real-world claims require measured calibration and repeatable benchmarks.

## 9. Step 2 layout geometry and rasterization

The implementation is in `core/layout.py`, `core/rasterizer.py`, and `core/presets.py`.

- `Layout`, `Wall`, `Opening`, `Router`, `RoomLabel`, and `BackgroundImage` are dataclasses with JSON dictionary/string/path import and export. `Layout.from_dict()` validates schema v1 before constructing typed models.
- `segment_intersection()` handles perpendicular/diagonal intersections, endpoints, and collinear overlaps. `point_in_polygon()` uses ray casting with a boundary-inclusive default.
- `split_wall_at_openings()` converts the host wall to ordered pieces. A doorway produces a real gap; a closed door produces a wood piece by default (4 cm thickness); a window produces a glass piece by default (2 cm thickness). Explicit material overrides are respected.
- `detect_rooms()` finds bounded faces in the wall-centreline graph and returns polygons, area, centroid, and generic labels. For room topology, an opening does not break its host wall boundary; for path loss, doorway intervals are absent pieces. This separation allows room labels to remain stable while modelling a door as pass-through.
- `rasterize_layout()` clips finite-thickness strip polygons to cells, rather than testing only cell centres. This is intended to preserve sub-cell-thickness and diagonal barriers. `wall_loss_db` is a **per-cell crossing-penalty lookup layer** for the requested band; its repeated values along a wall must not be summed as if they were independent crossings. `trace_wall_loss_db()` and `trace_rasterized_loss_db()` compute authoritative path attenuation by charging each crossed piece once as `loss_db_per_cm × thickness_m × 100`, so total crossing attenuation does not depend on grid size.
- `router_valid_mask` indicates cells whose centres are outside all wall strips; `is_valid_router_position(x, y)` also checks the exact requested point to reject router placements in sub-cell walls.
- Built-in JSON layouts: `1bhk`, `2bhk`, `3bhk`, `studio`, `office_floor`, and `hostel_corridor`. Each has a generated PNG check under `examples/preset_checks/`; regenerate them with `python tools\render_presets.py`.

The room detector auto-labels rooms generically because wall geometry alone cannot reliably infer semantic names like kitchen or bedroom. Every material coefficient remains an editable assumption and the attenuation formula is an engineering convention, not a measured prediction accuracy claim.

## 10. Repository map

- `core/`: typed layout data, geometry helpers, opening splitting, room detection, validation, NumPy rasterization, and vectorized RSSI propagation.
- `ml/`: learned correction model experiments, separate from the core baseline.
- `api/`: local REST server and API contracts.
- `web/`: future browser UI for floor-plan drawing and heatmap inspection.
- `tools/`: repository utilities, including example-layout validation, propagation heatmap rendering, and propagation benchmarks.
- `tests/`: plain `unittest` suite.
- `examples/`: five original layouts, six generated presets, six PNG preset checks, six propagation heatmaps, and the messy-house sketch background. Measured timing metadata is under `benchmarks/`.


## 11. Step 3 propagation baseline

`core/propagation.py` implements a NumPy-vectorized RSSI grid for one router and a multi-router wrapper. The default calculation is free-space path loss at the router's configured band plus centre-line wall-segment crossings. Each crossing applies `crossing_loss_db + material_loss_db_per_cm × thickness_m × 100 / sin(incidence_angle)`; the grazing multiplier is capped. The generic crossing surcharge defaults to zero until calibrated, while wall attenuation comes from the assumption-tagged `materials.json` values.

Each `doorway` opening creates a midpoint virtual source. The candidate router → doorway → target path is evaluated with both leg's wall crossings and a tunable doorway penalty; the strongest of the direct path and first-order portal paths wins. A clutter exponent optionally adjusts distance loss above its 1 m reference. Correlated shadow fading is disabled by default and can be made repeatable with a seed.

The module intentionally does not implement full electromagnetic diffraction, reflections, 3-D propagation, ceiling/floor effects, antenna pattern, furniture/person attenuation, co-channel interference, PHY rate, or throughput prediction. Exact equations and additional limitations are recorded in [`PROPAGATION.md`](PROPAGATION.md). PNG heatmaps for all presets live in `examples/propagation_heatmaps/`; reproduce them with `python tools\render_propagation.py`. Run `python tools\benchmark_propagation.py` to regenerate [`BENCHMARKS.md`](BENCHMARKS.md) and the benchmark JSON.

## 12. Step 4 network-metric baseline

`core/network.py` consumes per-router RSSI maps from `core.propagation` and derives best-server/association maps, channel-aware interference and SINR, a single-stream MCS/Shannon throughput estimate capped by band, roaming overlap, coverage classes, and summary statistics including coverage percentage, dead-area square metres, p5/median throughput, and a 0–100 health score. All thresholds, noise, channel overlap weights, rates, and score weights are documented in `NETWORK.md` as assumptions. **SINR is a proxy for real CSMA/CA contention, not an airtime/contention simulation.** A 2BHK comparison chart is saved at `examples/network_comparison/2bhk_one_vs_two.png`.

## Step 5 — ML dataset pipeline

- Procedural layout generator uses recursive subdivision, realistic sampled room dimensions, external/internal thickness ranges, material variation, doors/windows, and ~10% probability of a skewed internal wall.
- Each generated sample contains exactly one layout and one router. Targets are `core.propagation.predict_rssi_grid` output for that router; multi-router association and combination remain in Step 4.
- Dataset canvas is 64×64 (`--fast`) or 128×128 (`--full`), with an explicit cell-size input plane so physical metre scale is preserved.
- Inputs are wall-loss diagnostic, router-position indicator, router distance metres, band GHz, TX power dBm, and cell size metres. Target is RSSI dBm.
- Train/validation/test splits group by layout ID; all hand-made presets form a separate OOD set with each router simulated independently.
- Windows-safe multiprocessing uses the spawn context. Dataset outputs include sharded NPZ files, a manifest, and JSON/Markdown statistics.

## Step 6 — learned residual propagation (implemented scaffolding)

- Optional PyTorch U-Net in `ml/model.py` predicts non-negative excess path loss relative to free-space RSSI; it does not directly learn the distance-decay term.
- `ml/train.py`: layout-group split loader, masked MSE, deterministic seeds, 90-degree rotations/reflections, early stopping, checkpoints and reports.
- `ml/evaluate.py`: held-out generated layouts and separate handmade-preset OOD evaluation with RSSI RMSE/MAE/p90, -85 dBm dead-zone F1, free-space/log-distance/fixed-wall baselines, and inference timing.
- `ml/export_onnx.py`: ONNX opset 17 export, graph check and ONNX Runtime parity verification.
- `ml/inference.py`: automatic physics fallback when model/runtime is missing or incompatible.
- `notebooks/wifi_twin_step6_train.ipynb`: Colab full-dataset/train/evaluate/export workflow.
- ML dependencies are isolated in `requirements-ml.txt`; the core runtime requirements remain NumPy/SciPy.
- No PyTorch train/ONNX parity result is claimed for this step. Run `python -m ml.train --smoke-test` locally and share the console output plus `ml_smoke_report.json` before relying on model deployment.

## Step 7 backend update

- A framework-free service layer now owns validation, physics/AI prediction, network analysis, catalogues, persistence and serialization.
- The standard-library server and FastAPI adapter expose matching `/api/health`, `/api/predict`, `/api/analyze`, `/api/materials`, `/api/presets`, and `/api/layouts` CRUD route families.
- Requests are bounded to 10 MiB, predicted grids to 1,000,000 cells; repeated canonical requests are cached in a bounded LRU.
- Heatmap tensors use base64-encoded little-endian float16 arrays; optional PNG output has a fixed RSSI colour scale.


## Step 10 — Optimization contract

- `POST /api/optimize` returns a candidate plan and physics-verified metrics. `POST /api/optimize/stream` emits `progress`, then `result` (or `error`) Server-Sent Events. Both are implemented by the framework-free service layer, with adapters in the stdlib and FastAPI servers.
- Router count is either explicit `router_count`/`N`, or `find_minimum=true` with `max_router_count` and `target_coverage_pct`. Default search time budget is 10 seconds; use `seed` for reproducibility. Mandatory final physics rescoring may run slightly beyond the proposal-search budget.
- `allowed_zones` accepts room IDs, bounding rectangles, or polygons; absent zones means detected rooms. Candidate centre points reserve requested clearance plus half of wall thickness from every wall segment.
- Objective presets: `max_coverage` weights coverage most heavily, `balanced` combines coverage, p5 throughput and health, and `min_cost` penalizes router count and high transmit power. These are explicit heuristics, not a monetary cost model.
- The search seeds APs greedily for new -75 dBm area, then uses seeded simulated annealing to vary positions, channels and transmit power. `ml.inference` provides proposal maps through ONNX when a compatible model/runtime exists; it reports `physics_fallback` otherwise. The top three distinct proposal states are rerun through the physics engine; returned recommendations are selected from these physics-verified states.
- The Optimize panel streams status, draws ghost routers without changing the layout, shows before/after network metrics and per-router settings, and commits recommendations only when Apply is clicked.
- Benchmark methodology and results: [`benchmarks/OPTIMIZER_BENCHMARK.md`](benchmarks/OPTIMIZER_BENCHMARK.md). Exhaustive physics is bounded to the legal candidate position pool and fixed baseline radio parameters; it is not a global continuous optimum. Coverage is currently -85 dBm and saturated at 100% for the six handmade presets in the recorded run. The benchmark reported physics fallback because no trained ONNX model was installed in this sandbox.
