# Step 9 — editor-to-prediction latency benchmark

Measurements are from the Playwright integration scenario run in this sandbox against the real local standard-library HTTP server (`api.server`). The browser page used the exact repository HTML, CSS and JavaScript injected into Playwright because sandbox Chromium blocks navigating to local URLs. The API requests themselves used HTTP over localhost.

## Measured results

### Prediction update latency

Latency is measured in the browser from initiating the request until the prediction response is received, parsed, and float16 grids decoded. Six successful updates in the recorded run:

| Update | Grid cell size | Cache | Latency |
|---|---:|---|---:|
| Sharp prediction | 0.25 m | miss | 12.7 ms |
| Sharp prediction | 0.25 m | hit | 4.1 ms |
| Drag preview | 0.75 m | miss | 6.5 ms |
| Sharp release | 0.25 m | miss | 8.0 ms |
| Sharp prediction | 0.25 m | hit | 3.8 ms |
| Sharp prediction | 0.25 m | miss | 9.3 ms |

- Mean of the six observed updates: **7.4 ms**.
- Measured range: **3.8–12.7 ms**.
- One in-flight stale request was aborted and the newer result was accepted.
- These observations include cache hits as shown and apply only to this sandbox run, this 5-wall/2-router test house, 33×46 sharp grid, and local physics engine. Do not treat them as universal or laptop benchmarks.

### Mode-switch rendering latency

Measured from changing the visualization mode to two subsequent animation frames (render settle), not including a new API request:

| Mode | Render settle |
|---|---:|
| Signal (dBm) | 46.0 ms |
| Best-server | 42.6 ms |
| SINR | 30.1 ms |
| Throughput | 52.3 ms |
| Coverage classes | 41.7 ms |

### Export and scene

- Canvas PNG export: **117,992 bytes**.
- House in test: **5 walls, 2 routers**.
- Sharp grid: **33 × 46**, 0.25 m cell size.
- Observed RSSI extrema in that simulated map: **−36.9375 dBm** minimum and **0.95556640625 dBm** maximum; these are simulator output values, not measured radio observations.
- Browser errors recorded: **0**.

## Reproduce

From the repository root, with Playwright and its browser installed:

```bat
python web\tests\playwright_heatmap_integration.py
```

The script writes the full machine-readable report to `web/screenshots/step9_playwright_report.json`. Do not compare timings across machines without recording environment, engine, cache state, grid size and router count.
