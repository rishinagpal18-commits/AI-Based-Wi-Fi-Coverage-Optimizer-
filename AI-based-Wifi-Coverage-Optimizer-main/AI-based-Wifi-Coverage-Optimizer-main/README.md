# wifi_twin

A Windows-friendly Wi-Fi floor-plan modelling project. Users can model walls, materials, doors/windows, and multiple routers, then use geometry-aware foundations for predicted signal/interference maps and router/channel recommendations.

> **Current status: Steps 1–12 implemented as a demo-ready product scaffold, with RF accuracy still requiring on-site validation.** The repository includes layout geometry and rasterization, indoor propagation, network metrics, procedural dataset generation, optional residual U-Net training/inference, dual backend adapters, a vanilla canvas editor with live heatmaps, and router optimization with progress streaming and physics verification. The optimizer uses the ONNX U-Net for proposal scoring when a compatible trained model is installed; this sandbox benchmark had no ONNX model and therefore reported `physics_fallback`. Model training and real-radio calibration remain external validation tasks. Material coefficients are editable assumptions, not measured building values.

## Requirements

- Windows 10/11
- Python 3.10+
- NumPy and SciPy for the numerical propagation engine and spatially correlated fading
- Core tests use `unittest`: no pytest required

## Setup and test (Windows Command Prompt)

From the extracted `wifi_twin` project directory:

```bat
setup.bat
python -m unittest
python tools\validate_layouts.py
```

## Run the local API

```bat
run.bat
```

Then check `http://127.0.0.1:8000/api/health` and `http://127.0.0.1:8000/api/materials`.

The stdlib server exposes `/api/health`, `/api/predict`, `/api/analyze`, `/api/materials`, `/api/presets`, `/api/layouts` CRUD, `/api/optimize`, and the progress-streaming `/api/optimize/stream`. FastAPI exposes the same route families plus OpenAPI documentation. See [`api/README.md`](api/README.md).

## Core API quick start

```python
from core.layout import Layout, detect_rooms, split_wall_at_openings
from core.rasterizer import rasterize_layout, trace_wall_loss_db

layout = Layout.from_json("examples/presets/1bhk.json")
rooms = detect_rooms(layout)
raster = rasterize_layout(layout, cell_size_m=0.1, band_ghz=5.0)
print(raster.wall_loss_db.shape, len(rooms))

# Exact attenuation through crossed wall pieces; independent of grid resolution.
loss_db = trace_wall_loss_db(layout, (1.0, 2.0), (8.0, 2.0), band_ghz=5.0)
```

`Wall`, `Opening`, `Router`, `RoomLabel`, and `Layout` are typed dataclasses. `Layout.from_json(path_or_json_text)`, `Layout.from_dict(...)`, `layout.to_dict()`, and `layout.to_json(path=None)` support import/export. The validation path uses the v1 checks and rejects invalid or overlapping openings.

## Geometry and rasterization behaviour

- `split_wall_at_openings(wall)` splits a wall at interval edges. A `doorway` emits no piece (a true gap); a `closed_door` becomes a wood piece by default, 4 cm thick; a `window` becomes a glass piece by default, 2 cm thick. Explicit opening materials override the defaults.
- `segment_intersection` supports perpendicular, diagonal, endpoint, and collinear segment cases. `point_in_polygon` includes the boundary by default.
- `detect_rooms(layout)` detects bounded faces in the wall-centreline graph and labels them generically (`Room 1`, `Room 2`, ...). Openings are respected for propagation, but room topology treats their host wall as a boundary so rooms remain detectable across doorways.
- `rasterize_layout(...)` clips each wall-strip polygon against individual grid cells. This preserves thin sub-cell walls and diagonal walls. The `wall_loss_db` array uses per-cell **crossing penalties** for the selected `band_ghz` (2.4 or 5); do not sum repeated pixels along a wall. Use `trace_wall_loss_db` or `trace_rasterized_loss_db` for authoritative path attenuation: each crossed wall piece is charged once as `loss_db_per_cm × thickness_m × 100`, independent of raster cell size.
- `router_valid_mask` marks cells whose centres do not lie inside wall strips. `raster.is_valid_router_position(x, y)` also checks the exact requested point, so sub-cell walls reject placements too.

The loss coefficients are initial editable assumptions in `materials.json`. The geometry enforces the project's attenuation formula; it does not claim the coefficients match real buildings.

## Indoor propagation model

```python
from core.layout import Layout
from core.propagation import predict_rssi_grid, predict_multi_router

layout = Layout.from_json("examples/presets/2bhk.json")
# RSSI grid for one router (defaults to the first configured router).
rssi = predict_rssi_grid(layout, cell_size_m=0.25)
print(rssi.rssi_dbm.shape, rssi.band_ghz)

# Per-router grids and strongest router at each cell.
all_aps = predict_multi_router(layout, cell_size_m=0.25)
print(all_aps.strongest_rssi_dbm.shape, all_aps.best_router_id_at(10, 10))

# Optional repeatable, correlated shadow fading; disabled by default.
with_shadow = predict_rssi_grid(layout, shadow_sigma_db=4.0, shadow_correlation_m=1.5, shadow_seed=7)
```

The free-space/log-distance model traces ray intersections through opening-split wall pieces and uses the selected material dB/cm, wall thickness, and incidence angle with a capped grazing factor. Each doorway creates a midpoint virtual source; the strongest direct or doorway-routed path is used. `PROPAGATION.md` lists every equation, heuristic, and simplification. `HEATMAPS.md` documents the fixed heatmap palette. Benchmarks from this environment are recorded in `BENCHMARKS.md` and `benchmarks/propagation_benchmark.json`; they are not a Windows laptop guarantee.

Regenerate propagation heatmaps and benchmark measurements with:

```bat
python tools\render_propagation.py
python tools\benchmark_propagation.py
```

## Presets and PNG checks

The six machine-readable presets are in `examples/presets/`:

- `1bhk.json`
- `2bhk.json`
- `3bhk.json`
- `studio.json`
- `office_floor.json`
- `hostel_corridor.json`

Their PNG visual checks are in `examples/preset_checks/`. Regenerate JSON and PNG outputs with:

```bat
python tools\render_presets.py
```

The renderer uses NumPy and the Python standard library; no Pillow or Matplotlib dependency is required.

## Validation and tests

```bat
python -m unittest
python tools\validate_layouts.py
python tools\render_presets.py
```

The test suite covers schema validation, JSON round-trips, segment intersections, point-in-polygon, opening splitting, generic room detection, wall thickness/material loss, sub-cell and diagonal walls, band-specific loss maps, router validity, resolution independence, free-space decay, incidence-angle wall loss, symmetry, doorway portal paths, clutter exponent, seeded shadow reproducibility, multi-router strongest signal, presets, and PNG presence.

## Step 12 — demo-ready delivery

- `POST /api/site-report` and the WiFi panel's **Export WiFi site report (PDF)** button create a local 4-page PDF with the floor plan, RSSI and throughput heatmaps, network metrics, router-placement heuristics, assumptions and confidence notes.
- `config.json` controls local defaults; environment overrides are documented in `ARCHITECTURE.md`. Logs go to console and rotating `logs/wifi_twin.log`.
- Physics is the offline default. AI mode automatically falls back to physics if no compatible ONNX runtime/model is found.
- `setup.bat` creates `.venv`, installs dependencies and runs unit/layout checks. `run.bat` starts the API and editor and opens the browser.
- CI is defined in `.github/workflows/ci.yml`. For local quality checks, install `requirements-dev.txt`; benchmark command: `python tools/benchmark_step12.py --repeats 3`.
- Generate a PDF from a layout directly: `python tools/generate_site_report.py --layout examples/presets/2bhk.json --output reports/wifi_site_report.pdf`.
- API and module documentation: [`API.md`](API.md) and [`ARCHITECTURE.md`](ARCHITECTURE.md). Actual local test outcomes and limitations: [`STEP12_VALIDATION.md`](STEP12_VALIDATION.md).

**Model artifact note:** No trained ONNX/PyTorch artifact existed in the supplied Step 11 project, so this delivery does not claim to bundle a pre-trained model. The app is still offline-capable using the deterministic physics model; add a validated trained ONNX file under `models/` to enable learned inference.

## Architecture at a glance

```mermaid
flowchart TD
  Browser[Local browser editor] -->|JSON / PDF| API[HTTP API adapter]
  API --> S[Shared WifiTwinService]
  S --> PHY[Offline physics propagation]
  S --> ML[Optional ONNX inference]
  ML -->|model missing or inference fails| PHY
  PHY --> NET[Network metrics and heatmaps]
  NET --> UI[Prediction response]
  S --> CAL[Survey calibration]
  S --> PDF[PDF site report generator]
  S --> OPT[Router optimizer with physics verification]
  S --> DATA[(Local JSON layouts)]
```

Full component responsibilities and request lifecycle: [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Key files

- `SPEC.md` — product scope, schema v1, materials, API, targets, and demo storyline.
- `layout.schema.json`, `materials.json` — canonical schema and editable attenuation library.
- `core/layout.py` — data models, geometry helpers, opening splitting, and room detection.
- `core/rasterizer.py` — cell coverage, per-band wall-loss map, valid router mask, and exact wall-loss helpers.
- `core/propagation.py` — free-space/log-distance RSSI, vectorized wall crossings, doorway virtual-source routes, optional correlated shadowing, and multi-router strongest-signal output.
- `PROPAGATION.md`, `HEATMAPS.md`, `BENCHMARKS.md` — model equations/simplifications, heatmap interpretation, and measured benchmark methodology/results.
- `core/presets.py` — six floor-plan presets.
- `examples/` — original examples plus generated presets and PNG checks.
- `tests/` — standard-library `unittest` suite.
- `CHANGELOG.md` — step history.

## Step 4: channel-aware network metrics

`core/network.py` consumes `predict_multi_router(...)` output and builds best-server and association maps, overlap-weighted SINR, MCS/Shannon-style throughput estimates, roaming-overlap flags, coverage classes, summary statistics, and a 0-100 WiFi health heuristic. Read [`NETWORK.md`](NETWORK.md) before interpreting the metrics: **SINR is a proxy for real CSMA/CA contention**, and throughput is an assumption-based estimate rather than measured goodput.

Generate the one-router vs two-router 2BHK RSSI chart with:

```bat
python tools\render_network_comparison.py
```

Outputs are under `examples/network_comparison/`, with per-scenario summary metrics in `NETWORK_COMPARISON.md`.

## Step 5 — procedural ML dataset generation

The `ml/` folder now includes a seeded procedural layout generator and a sharded single-router RSSI dataset builder. Read [`ml/DATASET.md`](ml/DATASET.md) for channel definitions, the grouping/leakage policy, OOD preset handling, time-estimation method and limitations.

```bat
python ml\make_dataset.py --fast --estimate-only --seed 20261010
python ml\make_dataset.py --fast --seed 20261010 --workers 4
python ml\make_dataset.py --full --seed 20261010 --workers 4
```

`--fast` creates 2,000 generated samples at 64×64; `--full` creates 20,000 at 128×128. Outputs default to `datasets\wifi_twin_fast` and `datasets\wifi_twin_full`. Generated labels are simulator RSSI maps for one router at a time, not measured signal maps. The six hand-made presets are saved as a separate `ood/` set and are never mixed into generated train/validation/test splits.

## Step 6 — optional learned single-router propagation

The optional ML pipeline predicts excess path loss relative to free-space RSSI using a compact PyTorch U-Net. The six input planes remain the Step 5 data channels; the training label is `max(free_space_rssi - simulator_rssi, 0)` and a floor-plan envelope mask excludes square-canvas padding. Multi-router interaction still belongs to `core/network.py` after single-router maps are inferred.

Install ML-only dependencies with `python -m pip install -r requirements-ml.txt`. Follow [`ml/TRAINING.md`](ml/TRAINING.md) for CPU `--fast`, Colab/Kaggle GPU `--full`, evaluation metrics/baselines, ONNX parity checks, physics fallback, and the required user-run `python -m ml.train --smoke-test`. A notebook is included at [`notebooks/wifi_twin_step6_train.ipynb`](notebooks/wifi_twin_step6_train.ipynb). PyTorch training, ONNX export, and ONNX Runtime parity were not executed for this delivery; do not interpret any example or prior simulator metric as ML accuracy.

## Step 7 backend

The backend now exposes one framework-free service layer to both the standard-library server and optional FastAPI adapter. For the dependency-light dev server run `run.bat`; for FastAPI run `setup_api.bat` and `run_fastapi.bat` and visit `http://127.0.0.1:8000/docs`. Route details, request examples, binary float16 grid decoding, PNG behaviour and configuration are documented in [`api/README.md`](api/README.md).


## Step 8 — Browser floor-plan editor

The vanilla ES-module canvas editor is in `web/`. It requires no npm/build step. Run `run_editor.bat` or from the repository root run `python -m http.server 8080`, then open `http://127.0.0.1:8080/web/`. Keep the root as the static server directory so preset JSON files remain available. See [`web/README.md`](web/README.md) for tools/shortcuts and [`web/QA_CHECKLIST.md`](web/QA_CHECKLIST.md) for the manual demo checklist. Playwright screenshots and the automated smoke report are under `web/screenshots/`; the smoke-test script is `web/tests/playwright_editor_smoke.py`.


## Step 9 — live Wi-Fi analysis overlay

The canvas editor now connects to `POST /api/predict`. Start `run.bat` (backend on port 8000) and `run_editor.bat` (editor on port 8080) in separate terminal windows, open `http://127.0.0.1:8080/web/`, and choose the **WiFi** inspector tab. The overlay uses debounced requests with in-flight aborts; dragging uses a coarse 0.75 m preview and release requests 0.25 m cells. Modes include signal, best-server, SINR, throughput and coverage classes. It also includes opacity, contours at −67/−75/−82 dBm, weak-zone highlighting, hover probes, summary metrics, A/B split comparison, and PNG export. Set the API base URL in the WiFi panel when the API is on a different host or port.

The real-API Playwright test is `web/tests/playwright_heatmap_integration.py`. It creates a temporary standard-library API process, scripts a two-room/two-router layout, switches every mode, measures browser-side API and mode rendering latency, tests low-resolution drag and sharp release updates, captures A/B, and exports a PNG. Its run-specific screenshots and timings are stored under `web/screenshots/step9_*.png` and `web/screenshots/step9_playwright_report.json`.


## Step 10 — router-placement optimizer

Open the **Optimize** inspector tab in the editor. Set a fixed router count or enable **Find minimum N** for a target coverage threshold; choose `max_coverage`, `balanced`, or `min_cost`; adjust minimum wall clearance, time budget (10 s default) and seed. Allowed zones default to any detected room; requests may also pass explicit polygon, bounding-box, or room-ID zones. During search the UI receives SSE progress, and recommended APs appear as ghost routers until **Apply verified positions** is pressed. Each finalist is independently rescored with the physics model before applying.

```bat
python -m optimizer.benchmark --time-budget 0.8 --candidate-count 48 --output-dir benchmarks
python -m unittest
python web\tests\playwright_optimizer_smoke.py
```

Six-preset benchmark output is in [`benchmarks/OPTIMIZER_BENCHMARK.md`](benchmarks/OPTIMIZER_BENCHMARK.md) and `benchmarks/optimizer_benchmark.json`. In this recorded run the proposal engine was `physics_fallback` because no trained ONNX file was available. Some small candidate pools were faster with bounded exhaustive search; the timing table keeps these cases rather than implying the optimizer is always faster. All six presets reached 100% in the current synthetic coverage metric, so that metric saturated; objective scores also include p5 throughput and health. See [`optimizer/README.md`](optimizer/README.md) for method, limitations, API usage and seeds.

## Step 11 — survey calibration

See [`CALIBRATION.md`](CALIBRATION.md). Windows signal survey: `python tools/survey_windows.py --x 2.0 --y 3.5 --output survey.csv --layout-id my-house`. Import a phone CSV with `python tools/import_survey_csv.py survey.csv --output measurements.json`. The Survey tab in the editor supports map-click readings and CSV import; the shared API exposes `POST /api/calibrate`. Synthetic calibration demo: `python tools/synthetic_calibration_demo.py`.
