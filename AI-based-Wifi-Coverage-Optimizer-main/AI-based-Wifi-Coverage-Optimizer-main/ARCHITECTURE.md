# wifi_twin Architecture

## Runtime architecture

```text
Browser (web/index.html + vanilla JS/CSS)
       | HTTP JSON / PDF download
       v
API adapter (api/server.py: stdlib; api/fastapi_app.py: optional)
       | validated request
       v
WifiTwinService (services/service.py)
       |-- config + rotating logs (core/config.py)
       |-- schema / geometry (core/layout.py, core/validation.py)
       |-- physics propagation (core/propagation.py, core/rasterizer.py)
       |-- optional ONNX model (ml/inference.py) -- absent/unusable -> physics fallback
       |-- network KPIs (core/network.py)
       |-- survey calibration (core/calibration.py)
       |-- PDF site report (core/site_report.py)
       |-- placement optimizer (optimizer/engine.py)
       v
JSON layout files (data/layouts/) + local report files (reports/)
```

## Prediction request lifecycle

1. The API adapter enforces the request size limit and JSON syntax.
2. `WifiTwinService` validates the layout and numerical parameters before expensive work.
3. The physics engine is the deterministic, offline baseline. `engine="ai"` attempts an ONNX model if a compatible artifact and ONNX Runtime are available; inference failures are recorded and fall back to physics.
4. Network analysis derives best-server RSSI, SINR proxy, throughput estimate, coverage classes, overlap, and aggregate metrics.
5. API responses carry compact base64 grids (float16/uint8/int16), dimensions, origin and cell-size metadata. The browser decodes grids and draws the heatmap on canvas.
6. Site reports use the same prediction service and transform those grids into a local PDF with floor plan, heatmaps, metrics, recommendations and assumption/confidence notes.

## Reliability boundaries

- There are no runtime calls to remote services, cloud APIs, or CDNs. Runtime dependencies are installed locally at setup time.
- The physics fallback remains usable when the optional AI model is missing. No pre-trained model is bundled in this source snapshot because no trained artifact was present; see `ml/README.md` before supplying an ONNX model.
- Modelled RSSI is not measured RF data. Coverage/SINR/throughput are assumption-dependent estimates. Calibration residual uncertainty is heuristic, not a calibrated probability.
- `config.json` contains defaults. Environment variables can override host, port, log level/file, model path, CORS origin, and the grid safety cap (`WIFITWIN_MAX_GRID_CELLS`). Logs are written to console and a rotating `logs/wifi_twin.log` file.
- Layout saving is local JSON file storage; use a trusted machine and do not expose the dev API directly to the public internet.

## Main modules

| Module | Responsibility |
|---|---|
| `core/layout.py` | Layout models, geometry and room labels |
| `core/validation.py` | Layout/material validation |
| `core/propagation.py` | Physics RSSI propagation |
| `core/network.py` | Network analysis and KPI aggregation |
| `ml/inference.py` | Optional ONNX inference and physics fallback |
| `core/calibration.py` | Survey fit and spatial residual correction |
| `optimizer/engine.py` | Candidate AP placement and physics verification |
| `services/service.py` | Shared use cases, cache, layout storage, prediction, calibration and reporting |
| `api/server.py` | Minimal standard-library HTTP server |
| `api/fastapi_app.py` | Optional FastAPI adapter |
| `core/site_report.py` | Four-page PDF report generation |
