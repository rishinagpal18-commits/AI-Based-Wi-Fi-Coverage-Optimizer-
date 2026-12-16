# wifi_twin API Reference

Default local API base URL: `http://127.0.0.1:8000`. The default server is Python's standard-library HTTP server; FastAPI/Uvicorn are optional. All routes run locally and require no hosted API key.

All request bodies are UTF-8 JSON. The maximum request body is 10 MiB. Service errors use `{"error":"stable_code","message":"Readable explanation"}` with optional `details`.

## System and read-only routes

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Engine, model-artifact availability, fallback and storage status |
| `GET` | `/api/materials` | Material attenuation library |
| `GET` | `/api/presets` | Available sample floor plans |
| `GET` | `/api/presets/{name}` | Load a preset layout |
| `GET` | `/api/layouts` | List saved layouts |
| `GET` | `/api/layouts/{layout_id}` | Load a saved layout |

## Prediction and optimization

`POST /api/predict`

```json
{
  "layout": { "schema_version": 1, "units": "m", "walls": [], "routers": [] },
  "engine": "physics",
  "cell_size_m": 0.5,
  "include_png": false
}
```

Provide either `layout` or `layout_id`; the example body above omits wall/router details intentionally. `engine` is `physics` or `ai`; `cell_size_m` must be finite and from 0.05 to 2.0 metres; grids are limited to 1,000,000 cells. When `engine="ai"`, a compatible configured ONNX model is attempted, with a physics fallback on missing model/runtime or inference failure. The response contains `grid`, compact `layers`, `metrics`, `elapsed_ms`, `engine_used` and fallback diagnostics where applicable.

`POST /api/analyze` returns metrics without the full grids. `POST /api/optimize` returns router candidates verified by the physics engine. `POST /api/optimize/stream` streams optimizer progress as Server-Sent Events. See `optimizer/README.md` for optimization fields.

## Survey calibration

`POST /api/calibrate` accepts `layout` or `layout_id`, plus a `measurements` array of at least three samples. See `CALIBRATION.md` for the CSV schema and limitations. Set `save: true` to persist the calibrated layout.

## PDF site report

`POST /api/site-report` accepts a layout request plus optional `engine` and `cell_size_m`. Success returns `application/pdf` with download filename `wifi_site_report.pdf`; errors return the standard JSON error shape.

Example with `curl`:

```bash
python -c "import json; p=json.load(open('examples/presets/2bhk.json')); print(json.dumps({'layout':p,'engine':'physics','cell_size_m':0.5}))" > site_report_request.json
curl -sS -X POST http://127.0.0.1:8000/api/site-report \
  -H "Content-Type: application/json" \
  --data-binary @site_report_request.json \
  -o wifi_site_report.pdf
```

Or use the CLI: `python tools/generate_site_report.py --layout examples/presets/2bhk.json --output reports/wifi_site_report.pdf`.

## Layout CRUD

- `POST /api/layouts` creates a saved layout and returns `201`.
- `PUT` or `PATCH /api/layouts/{id}` creates/replaces a chosen ID.
- `DELETE /api/layouts/{id}` removes a saved layout.
- `POST /api/site-report`, `/api/predict`, `/api/analyze`, and `/api/calibrate` do not save a layout unless the individual route's request explicitly asks to save.

## Configuration, security, and offline mode

See `config.json` and `ARCHITECTURE.md`. Runtime does not call third-party services. CORS defaults to `*` for local demo compatibility; restrict it to a trusted origin before any network exposure. The API is intended for local demos, not direct public exposure; saved-layout file operations have no authentication layer.
