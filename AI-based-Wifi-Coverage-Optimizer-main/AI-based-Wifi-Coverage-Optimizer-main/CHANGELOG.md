# Changelog

## [0.1.0] - 2026-10-10

### Added
- Defined product and engineering contract in `SPEC.md`.
- Added JSON Schema Draft 2020-12 for layout v1, including metre-based wall geometry, wall openings, routers, room labels, and optional background-image scale calibration.
- Added editable material library for drywall, brick, concrete/RCC, glass, wood, and metal door. Every seeded coefficient is explicitly tagged as an assumption rather than a sourced measurement.
- Added five example floor plans, including an intentionally irregular real-house sketch with mixed materials and multiple routers.
- Added standard-library layout validation and unit tests runnable with `python -m unittest`.
- Added dependency-free REST scaffold for health, material library, schema retrieval, and layout validation; prediction and optimization endpoints are documented stubs.
- Added `requirements.txt`, `setup.bat`, `run.bat`, and repository folder scaffolds.

### Not implemented yet
- RF heatmap prediction, interference and speed estimation, learned correction model, browser floor-plan editor, and router/channel optimization.
- Performance benchmarking. The sub-100 ms target for a 20 m × 15 m floor is a target only, not a result measured in this step.

## [0.2.0] - 2026-10-10

### Added
- Added typed dataclasses and JSON path/string/dictionary import/export in `core/layout.py`.
- Added segment-intersection and point-in-polygon helpers, opening-aware wall splitting, and bounded-face room detection with generic auto-labels.
- Doorway openings now emit no wall piece; closed doors default to 4 cm wood pieces and windows to 2 cm glass pieces unless overridden.
- Added `core/rasterizer.py` with polygon-clipped cell coverage, 2.4/5 GHz per-cell crossing-penalty maps, router-placement validity masks, and resolution-independent exact wall crossing loss helpers.
- Added six built-in floor-plan presets (1BHK, 2BHK, 3BHK, studio, office floor, hostel corridor) and saved PNG checks for each.
- Added tests for geometry, import/export, opening behavior, room detection, wall thickness, diagonal/sub-cell walls, band selection, router validity, loss resolution-independence, presets, and PNG checks.
- Validation now rejects overlapping openings on the same wall.

### Notes
- The per-cell `wall_loss_db` array repeats a wall's crossing penalty over every cell touched by that wall; it is a barrier lookup map and must not be summed pixel-by-pixel. `trace_wall_loss_db` / `trace_rasterized_loss_db` charge each crossed wall piece once using the configured `dB/cm × thickness` rule.
- All attenuation values remain assumption-tagged placeholders. Heatmap prediction, interference/speed estimates, optimizer logic, and the sub-100 ms benchmark are not implemented/measured in this step.


## [0.3.0] - 2026-10-10

### Added
- Added `core/propagation.py` with free-space path loss, optional log-distance clutter, NumPy-vectorized ray/segment wall crossing losses, incidence-angle thickness scaling, and a capped grazing-ray multiplier.
- Added first-order doorway virtual-source/portal routes; the strongest direct or doorway-routed path is selected per cell.
- Added optional repeatable spatially correlated shadow fading, disabled by default, and a multi-router wrapper returning per-router grids plus the strongest per-cell RSSI/router.
- Added `PROPAGATION.md` documenting equations, tunable assumptions, approximations, and known simplifications.
- Added PNG propagation heatmaps for all six built-in presets under `examples/propagation_heatmaps/`, with `tools/render_propagation.py` and `HEATMAPS.md`.
- Added `tools/benchmark_propagation.py`, `BENCHMARKS.md`, and `benchmarks/propagation_benchmark.json`, recording full-call measurements at 0.25 m cells for 1BHK, office floor, and hostel corridor presets.
- Added propagation tests for distance decay, wall attenuation/incidence angle, symmetry, doorway transmission and routed paths, clutter exponent, seeded shadow repeatability, multi-router output, heatmap artifacts, and benchmark record validity.

### Notes
- The generic per-wall crossing surcharge defaults to zero pending calibration; the material thickness/incidence term still applies. The doorway portal penalty is an explicitly documented tunable heuristic, not a measured diffraction coefficient.
- In the recorded Linux run (Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, AMD EPYC 9V74), median time per router at 0.25 m was 0.004409 s for 1BHK, 0.006675 s for office floor, and 0.014589 s for hostel corridor. See `BENCHMARKS.md` for per-router timing spread. These are not Windows laptop results or an RF accuracy validation.
- The HTTP prediction endpoint remains a 501 stub; the new engine is currently a core API, not yet wired into the REST response.

## [0.4.0] - 2026-10-10

### Added
- Added `core/network.py` to derive best-server and association maps, channel-overlap-weighted interference and SINR, MCS/Shannon-style estimated throughput, roaming-overlap flags, coverage classes, WiFi health score, and summary stats from per-router RSSI maps.
- Added 2.4 GHz overlap weights based on 20 MHz centre-frequency separation; 5 GHz distinct channels are treated as non-overlapping and cross-band interference is zero in this MVP.
- Documented the assumed -94 dBm receiver noise floor, channel overlap table, throughput/MCS lookup and caps, coverage thresholds, roaming rule, health score formula, and major simplifications in `NETWORK.md`.
- Added tests for 1/2/3 routers on shared and separate 2.4 GHz channels, shared/separate 5 GHz channels, overlap weights, assignments, throughput caps, roaming overlap, health/stat output, and dead-area accounting.
- Added `tools/render_network_comparison.py`, `examples/network_comparison/2bhk_one_vs_two.png`, machine-readable comparison metrics, and `NETWORK_COMPARISON.md`.

### Notes
- The model's SINR is an interference proxy, not a simulation of real CSMA/CA contention, airtime, retries, hidden nodes, or user load.
- Throughput is a heuristic estimate under an assumed 20 MHz, one-spatial-stream mode, not measured app goodput. In the synthetic 2BHK comparison, both layouts reach the modeled throughput cap; the chart therefore visualizes strongest-server RSSI to show spatial differences.
- The 2BHK comparison measured 100.00% coverage, 0.00 m² dead area, 65.00 Mbps fifth-percentile and median throughput, and a 100.00 health score for both one- and two-router cases under the current preset parameters. The two-router case had a 50.07% roaming-overlap area and a 64.89 dB median SINR proxy, compared with 0.00% and 60.57 dB for one router. This demonstrates that the current assumptions saturate service summaries for this layout; it is not a claim of real-world performance.

## 0.5.0 — Step 5: procedural single-router dataset

- Added `ml/layout_generator.py`, a seeded recursive room-subdivision generator with realistic dimension/thickness ranges, random materials/openings, one router per layout, and 10% per-interior-partition diagonal skew probability.
- Added `ml/make_dataset.py` for `--fast` (2,000 samples at 64×64) and `--full` (20,000 samples at 128×128), sharded compressed NPZ tensors and representative `--estimate-only` time/storage projections.
- Added six input channels (wall-loss diagnostic, router-position indicator, distance in metres, band GHz, TX power dBm, cell size metres) and single-router simulator RSSI dBm targets.
- Added deterministic layout-group 80/10/10 train/validation/test splits, separate hand-made preset OOD router samples, Windows-safe multiprocessing via spawn, manifests, and JSON/Markdown dataset statistics reports.
- Added generator, split integrity, tensor-format and end-to-end smoke tests; recorded actual pilot estimates and a small generated smoke-run statistics report under `benchmarks/`.

## 0.6.0 — Step 6: residual-loss U-Net, evaluation, ONNX and fallback

### Added
- Added `ml/model.py`, a compact PyTorch U-Net that predicts non-negative excess path loss relative to free-space RSSI rather than relearning the distance term. The fixed six-channel order and normalization are embedded in the network so ONNX uses raw dataset channels.
- Added `ml/training_data.py` with backwards-compatible compressed-NPZ reading, antenna-gain recovery, free-space residual targets, and a floor-envelope mask that excludes square canvas padding.
- Extended new dataset shards with `antenna_gain_dbi` metadata and a precomputed `mask` array; older Step 5 datasets without those arrays remain readable.
- Added `ml/train.py` with seeded setup, masked MSE, only flips/quarter-turn rotations, layout-shard-local batch sampling, AdamW, LR scheduling, gradient clipping, early stopping, best/last checkpoints and JSON/Markdown reports.
- Added `ml/evaluate.py` reporting RMSE, MAE, p90 absolute RSSI error and -85 dBm dead-zone F1 on held-out layouts and a separate hand-made-preset OOD set, plus free-space, fitted log-distance and N-crossings × 5 dB baselines and model-vs-physics timing.
- Added `ml/export_onnx.py` to export opset 17, check the ONNX graph and compare ONNX Runtime to PyTorch with 1e-4 absolute/relative tolerance. Added `ml/inference.py` to use ONNX when available and automatically fall back to the physics simulator if the model/runtime is unavailable or incompatible.
- Added `requirements-ml.txt`, `ml/TRAINING.md`, a Google Colab notebook at `notebooks/wifi_twin_step6_train.ipynb`, and a user-run `python -m ml.train --smoke-test` report/diagnostic path. The smoke test now captures full tracebacks in its JSON report when import, training, checkpoint, or ONNX checks fail.

### Notes
- The ML dependencies remain optional; core `requirements.txt` stays NumPy/SciPy-only.
- Dataset labels are generated by the existing assumed propagation simulator and are not measured RF observations. OOD presets are kept separate from training/early stopping.
- The smoke test exercises one optimizer step, temporary checkpoint roundtrip, ONNX export and ONNX Runtime parity on the user's machine. Training, GPU performance, and actual ONNX parity have not been run or claimed in this deliverable; please paste the smoke-test console output and `ml_smoke_report.json` back for review.
- The target masks the rectangular outer floor-plan envelope, not empty rooms individually. P90 uses a 0.01 dB histogram for bounded memory. Timings compare U-Net forward only against a full physics call and exclude feature-construction time.

## 0.7.0 — Step 7: shared backend services and dual HTTP adapters

### Added
- Added `services/service.py`, a framework-free service layer for layout validation, physics/AI prediction, network analysis, material and preset catalogues, persistent layout CRUD, bounded request caching, float16 binary grid serialization, and dependency-free PNG heatmap encoding.
- Replaced the earlier `/api/v1` scaffold in `api/server.py` with a standard-library `ThreadingHTTPServer` exposing `/api/health`, `/api/predict`, `/api/analyze`, `/api/materials`, `/api/presets`, and `/api/layouts` CRUD routes. JSON responses include CORS headers, request body limit enforcement, and per-request timing logs.
- Added `api/fastapi_app.py` with typed Pydantic request models, uniform validation error responses, 10 MiB ASGI body limits, CORS, timing logs, and automatically generated `/docs`, `/redoc`, and `/openapi.json` endpoints. Both adapters call the same service layer.
- Added `/api/predict` responses with base64-encoded little-endian float16 signal/SINR/throughput/interference grids, uint8 coverage/overlap maps, int16 assignment indices, summary metrics, and optional base64 PNG heatmap. Added exact-request LRU caching; persisted-layout mutations invalidate the cache.
- Added persistent layout storage under `data/layouts/` by default (configurable with `WIFITWIN_LAYOUTS_DIR`), stable path-safe layout IDs, create/read/replace/delete operations, and `run_fastapi.bat`, `setup_api.bat`, `requirements-api.txt`, and backend route documentation.
- Added tests for service methods, grid decoding, PNG signature, cache hit behavior, saved-layout CRUD, AI-to-physics fallback, actual stdlib HTTP requests, request body limits, FastAPI TestClient routes, OpenAPI/docs, CORS preflight, and typed validation.

### Notes
- `api.server` does not import FastAPI, Pydantic, Uvicorn, or Pillow. The numerical service and RF engine still require the core NumPy/SciPy packages.
- FastAPI/Starlette/Pydantic/Uvicorn are optional and listed separately in `requirements-api.txt`.
- AI uses a compatible fixed-size ONNX model if present; Step 6's inference adapter automatically falls back to physics if no usable model/runtime is available. Responses identify requested and actual engines and per-router methods.
- Binary grids use `shape`, `dtype`, `order`, `encoding`, and `data` fields; clients decode the base64 bytes rather than treating them as nested JSON arrays. Optional PNGs use a fixed -95 to -35 dBm display range.
- Development CORS defaults to `*`; persistent layouts are unauthenticated local data. Do not expose either development server to the public internet without deployment-specific authentication, TLS and security hardening.


## 0.8.0 — Step 8: vanilla browser floor-plan editor

### Added
- Replaced the `web/` placeholder with a no-build HTML Canvas editor using vanilla ES modules and CSS. Added Select, click-to-chain Wall, rectangle Room, Opening, and Router tools; grid/endpoints/axes snapping; Shift-orthogonal drawing; live wall length; pan/zoom/grid/scale bar; property inspectors; wall material/thickness presets; draggable wall endpoints and openings; router parameters; shift multi-select; move/delete/copy/paste; undo/redo; JSON import/export; browser autosave; six preset layouts; and photo background upload with two-click metric calibration.
- Added `run_editor.bat` so Windows users can launch the editor with Python's standard-library static server and no pip/npm setup. The server is run from repository root so preset JSON fixtures are available to the dropdown.
- Added an in-sandbox Playwright workflow test, five screenshots, and a machine-readable test report under `web/tests/` and `web/screenshots/`. The scripted scenario draws a two-room house (rectangle plus partition), places a router, drags a wall endpoint, checks Ctrl+Z/Ctrl+Y geometry restoration, adds/drags a doorway, loads the 2BHK preset, and exports layout JSON.
- Added `web/QA_CHECKLIST.md` and full editor usage/limitations in `web/README.md`.
- Fixed hit-test priority so an endpoint handle or opening on top of a wall intersection can be dragged instead of being consumed by the wall stroke underneath.

### Validation and limitations
- Playwright smoke test passed with no browser console/page errors. It created 5 walls and 1 router for the scripted two-room shell; loading the 2BHK preset yielded 10 walls and 2 routers. Endpoint drag, undo and redo were verified against the underlying layout coordinates.
- In this sandbox, Chromium's policy blocked navigation to local URLs. To execute browser interactions, the test injected the repository's exact HTML/CSS/JS source into a Playwright page and loaded the real preset JSON fixtures; normal ES-module file loading through the local static server was not driven by Chromium here. A manual checklist is included for browser verification on the target Windows machine.
- Photo scale calibration measures scale and rotation from two points; it does not automatically infer the floor plan's origin. Adjacent identical room edges avoid simple duplicate edges only when their geometry exactly matches; partial-overlap wall merging is not implemented. The editor does not yet overlay live RF prediction heatmaps.

## [0.9.0] - Step 9: live prediction overlay

- Connected the vanilla editor to the shared `POST /api/predict` API, including physics/AI engine selection and editable API base URL.
- Added debounced live updates, abortable stale requests, 0.75 m drag previews and 0.25 m sharp predictions on release.
- Added signal, best-server, SINR, throughput and coverage-class modes, opacity, dynamic legend, −67/−75/−82 dBm contours, weak/dead-zone highlighting and hover metrics probes.
- Added network stats, in-memory A/B snapshots with split-view comparison, and PNG export from the rendered canvas.
- Exposed the strongest-server index as a compact response grid and added a real-API Playwright workflow with screenshots and measured latency report.


## [0.10.0] — Step 10: router-placement optimizer

### Added
- Added `optimizer/engine.py` with legal room-zone candidate generation, minimum surface clearance from walls, greedy coverage seeding, fixed-seed simulated annealing, objective presets (`max_coverage`, `balanced`, `min_cost`), optional minimum-router-count search, TX power/channel selection, anytime progress callbacks, and mandatory physics re-scoring of the top candidate states.
- Added `POST /api/optimize` and SSE `POST /api/optimize/stream` to both HTTP adapters through the shared framework-free service layer. Fixed FastAPI request buffering so the request-size middleware does not synthesize disconnects that prematurely terminate streaming responses.
- Added the editor's Optimize panel with router count / minimum-N controls, target coverage, objective, wall clearance, time budget and seed, streamed progress, before/after summary metrics, per-router explanations, ghost router rendering, and an explicit Apply action.
- Added a six-layout benchmark against seeded random placement, house-centre heuristic, and bounded exhaustive physics grid search. Results include coverage and objective gaps, elapsed time and optimizer-to-exhaustive speed ratios.
- Added `web/tests/playwright_optimizer_smoke.py` and generated screenshots/report covering a 2BHK optimize request, SSE progress, ghost routers, physics verification, explanations, and Apply behavior.

### Validation and caveats
- Added optimizer, surface-clearance and benchmark-artifact tests, plus JSON/SSE endpoint tests for both HTTP adapters. Final `python -m unittest`: **86 tests passed**; `python tools/validate_layouts.py` checked 11 layouts with zero failures; Python compilation and JavaScript syntax checks passed.
- The benchmark's proposal engine reported `physics_fallback`: no trained compatible ONNX model was present in this sandbox. The AI path uses `ml.inference` when a model/runtime is available; physics remains the proposal fallback and always performs final verification.
- The measured six-layout benchmark used at most 48 legal candidate positions per layout, N=2, seed 20261010 plus a deterministic per-layout offset, and a 0.8 s search budget. Measured wall time across the six layouts was 8.212 s. The 2BHK Playwright run completed in 0.6129 s browser-side with 0.535 s reported by the optimizer service and 11 observed progress updates. Exhaustive search is exact only over the bounded candidate pool with baseline radio settings fixed; the optimizer also varies channel/power. All layouts saturated at 100% coverage under the current synthetic -85 dBm threshold, so objective deltas additionally compare p5 throughput and health. Small candidate pools can make exhaustive search faster; the report shows these results without hiding them.

## 0.11.0 — Real-measurement calibration
- Added Windows `netsh` survey logger with an explicit approximate percentage-to-dBm conversion warning, plus phone CSV import.
- Added bounded robust least-squares fitting for path-loss exponent, material loss scale and TX offset; reports before/after RMSE and leave-one-out RMSE.
- Added RBF Gaussian-process/kriging residual model and uncertainty estimate, saved as layout calibration metadata.
- Added `/api/calibrate` to both HTTP adapters and a Survey panel with map-click measurements, CSV import, fit results and next-measurement heuristic.
- Documented signal-reading and model-identifiability limitations in `CALIBRATION.md`.

## Step 12 - Demo-proofing and site reports

- Added a four-page, offline-generated WiFi site report PDF (floor plan, RSSI/throughput heatmaps, simulated metrics, router recommendations, assumptions and qualitative confidence).
- Added PDF export through both HTTP API adapters and the browser editor, configuration validation, rotating logs, structured API failures and stricter survey CSV validation.
- Reads grid-size limits from `config.json` / `WIFITWIN_MAX_GRID_CELLS`; keeps physics as the offline baseline and gracefully uses it when an optional ONNX model is absent.
- Added Windows setup/run scripts, an optional API-only Dockerfile, developer requirements, scoped Ruff/mypy CI checks, automated browser checks and the repeatable Step 12 benchmark.
- Added `ARCHITECTURE.md`, `API.md`, updated README architecture and a measured benchmark summary.
- No pre-trained model binary was available in the preceding project snapshot, so none is fabricated or bundled. See `models/README.md` for the optional model contract.
