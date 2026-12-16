# wifi_twin backend (Step 7)

Both HTTP adapters call `services.service.WifiTwinService`. Do not duplicate RF, validation, storage or serialization logic in route handlers.

## Start the no-extra-web-dependency server

```bat
run.bat
```

This runs `python -m api.server`, a `ThreadingHTTPServer` implementation using Python's standard library for HTTP, JSON, CORS headers and timing logs. The numerical engine still requires the core dependencies (`numpy` and `scipy`) from `requirements.txt`; this is not a promise that the RF engine runs in a Python installation that lacks those packages.

## Start FastAPI

```bat
setup_api.bat
run_fastapi.bat
```

Open `http://127.0.0.1:8000/docs` for interactive OpenAPI docs or `http://127.0.0.1:8000/openapi.json` for the schema. FastAPI/Uvicorn are optional in `requirements-api.txt` and are not imported by the stdlib server.

## Routes

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/health` | Health and model availability |
| POST | `/api/predict` | Layout/layout ID + optional router overrides; physics or AI engine; binary float16 heatmaps and metrics |
| POST | `/api/analyze` | Same calculation with compact analysis response and no PNG |
| GET | `/api/materials` | Editable material library |
| GET | `/api/presets` | Preset catalogue |
| GET | `/api/presets/{name}` | Full preset layout |
| GET | `/api/layouts` | List persisted layouts |
| POST | `/api/layouts` | Create a stored layout (201) |
| GET | `/api/layouts/{layout_id}` | Load a stored layout |
| PUT/PATCH | `/api/layouts/{layout_id}` | Replace a layout document (PATCH is whole-document replacement in v1) |
| DELETE | `/api/layouts/{layout_id}` | Delete a stored layout |

The previous `/health` path remains a convenience alias in the stdlib server. All API JSON bodies are limited to 10 MiB. Prediction grids are limited to one million cells. The LRU request cache is in-memory, bounded (16 requests by default), and invalidated when saved layouts change.

### POST `/api/predict` body

```json
{
  "layout": { "schema_version": 1, "units": "m", "walls": [], "routers": [] },
  "engine": "physics",
  "cell_size_m": 0.25,
  "include_png": false
}
```

Replace the empty `walls` and `routers` arrays with a valid layout; the abbreviated object above is only a shape illustration and is not a valid layout. Instead of `layout`, callers can provide `layout_id` for a previously saved layout. Optional `routers` overrides the router array in the supplied layout. `engine` is `physics` or `ai`; AI inference automatically falls back to physics when ONNX/model files are missing or incompatible, and the response reports `engine_used`, `per_router_methods`, and fallback reasons. For `physics`, `cell_size_m` is the requested raster pitch. For `ai`, the selected ONNX model's fixed canvas and the layout dimensions determine the physical cell size; the response reports both the actual `grid.cell_size_m` and `grid.requested_cell_size_m` because exact requested raster pitch and fixed-shape model inference cannot always both be honoured.

### Grid transport

Grid arrays are little-endian, row-major binary bytes encoded as base64, rather than large JSON arrays of decimal numbers. A grid record contains `shape`, `dtype`, `order`, `encoding`, and `data`. Float layers use float16 (`<f2`); categorical maps use `uint8` or `int16`. Client-side Python example:

```python
import base64, numpy as np
record = response["layers"]["best_server_rssi_dbm"]
grid = np.frombuffer(base64.b64decode(record["data"]), dtype="<f2").reshape(record["shape"])
```

Set `include_png: true` to receive `heatmap_png.data`, a base64-encoded PNG using a fixed -95 to -35 dBm colour range. The colour-map is produced with the standard library and NumPy, not Pillow or Matplotlib.

CORS defaults to `*` for local development. Set `WIFITWIN_CORS_ORIGIN` to your frontend origin, `WIFITWIN_HOST` / `WIFITWIN_PORT` to change bind address/port, and `WIFITWIN_LAYOUTS_DIR` to change persistent-layout storage. Do not expose a development server directly to the public internet without authentication, TLS, and a deployment-specific security review.


## Step 10 optimization routes

| Method | Route | Purpose |
|---|---|---|
| POST | `/api/optimize` | Return physics-verified positions, channels, TX powers, before/after metrics and per-router explanation |
| POST | `/api/optimize/stream` | Server-Sent Events: repeated `progress` events followed by `result` or `error` |

The service accepts `layout` or `layout_id`, optional router overrides, `router_count` (or `N`), `find_minimum`, `max_router_count`, `target_coverage_pct`, `allowed_zones`, `min_wall_distance_m`, `objective_preset`, `time_budget_s` (default 10 s), `seed`, and `physics_cell_size_m`. An absent `allowed_zones` value means any detected room; each zone may specify `room_id`, `bounds`, or `polygon`. Wall clearance is measured from the wall's physical surface, including half its thickness.

The search uses greedy coverage seeding and seeded simulated annealing. It calls the ML inference adapter for candidate maps; when no compatible trained ONNX model is available the response clearly reports `proposal_engine_used: "physics_fallback"`. In every case, the top candidates are re-scored with physics and the response carries `physics_verified: true`. The UI shows ghost routers until Apply, so recommendations do not mutate the user's layout until accepted. Progress SSE is implemented by both the stdlib and FastAPI adapters.

See [`../optimizer/README.md`](../optimizer/README.md) and [`../benchmarks/OPTIMIZER_BENCHMARK.md`](../benchmarks/OPTIMIZER_BENCHMARK.md). The recorded benchmark run had no trained ONNX file; its timings are physics-fallback measurements on synthetic layouts, not AI-model performance claims.

## Step 9 editor integration

Prediction grids include float16 RSSI/SINR/throughput layers plus compact best-server and association index layers.
