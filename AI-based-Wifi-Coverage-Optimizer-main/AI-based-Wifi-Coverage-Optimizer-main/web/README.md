# wifi_twin Floor Plan Studio

A no-build browser editor using vanilla JavaScript ES modules, CSS, and an HTML canvas. No npm install, bundler, or frontend package manager is required.

## Run on Windows

From the repository root, double-click `run_editor.bat`, or run these exact commands in Command Prompt:

```bat
cd C:\path\to\wifi_twin
python -m http.server 8080
```

Open `http://127.0.0.1:8080/web/`. The static server must serve the **repository root**, not just the `web/` folder, so the preset JSON files under `examples/presets/` remain reachable. The Python static server uses only the standard library; the editor does not need pip or npm.

If port 8080 is already occupied, choose another port, for example `python -m http.server 8081`, and use that port in the browser.

## Editor tools

- **Select**: select wall/router/opening; Shift-click to multi-select; drag selected geometry; drag a selected wall endpoint; use Delete/Backspace to delete.
- **Wall**: click to set a start point and continue clicking to chain segments. Escape ends a chain. Wall length updates live.
- **Room**: click-drag to create a rectangle and four walls.
- **Opening**: choose doorway, closed door, or window in the canvas toolbar, then click a wall. Or select a wall and use the inspector buttons. Drag an opening handle along its wall to reposition it.
- **Router**: click the canvas to place a router. Edit name, transmit power, antenna gain, band, channel and coordinates in Properties or the Routers tab.
- **Photo scale**: import an image, enter the known distance between two reference points, and click those two points on the photo.
- Grid step, snap, zoom, pan, fit view, scale bar, JSON import/export, autosave, and all six project presets are included.

Keyboard shortcuts: `V` select, `W` wall, `R` room, `O` opening, `A` router, `Ctrl+Z` undo, `Ctrl+Y` redo, `Ctrl+C` copy, `Ctrl+V` paste, `Delete` remove selection, `Escape` cancel the current chain/tool state, `Space`+drag pan, and mouse wheel zoom.

## Layout storage and background images

Autosave writes the current layout JSON to browser local storage. JSON export is the portable source of truth. If a floor-plan image is uploaded, it is embedded as a data URL in `background_image.path` so the exported layout is self-contained; large images make the JSON file large too. The scale calibration records pixel start/end points and their real-world distance in metres.

## Test

The Playwright smoke test lives at `web/tests/playwright_editor_smoke.py`; run it with `python web/tests/playwright_editor_smoke.py` in an environment with Python Playwright and Chromium installed. It tests rectangle + partition creation, router placement, endpoint drag, undo/redo, opening movement, preset loading and JSON export. The checked-in `web/screenshots/` folder contains the screenshots and `playwright_report.json` from the Step 8 sandbox run.

The sandbox's browser policy blocked navigation to local URLs; the in-sandbox test injected the exact local HTML/CSS/JS source into a Playwright page and loaded the real preset JSON fixtures. On a normal local development machine, the regular module-loading path is tested manually by opening the URL above.

## Live Wi-Fi heatmap (Step 9)

Run the backend and editor in **two Command Prompt windows** from the repository root:

```bat
run.bat
```

Then in a second window:

```bat
run_editor.bat
```

Open `http://127.0.0.1:8080/web/` and select the **WiFi** inspector tab. The API URL is chosen automatically (see `web/js/api-config.js`): when the backend serves the editor itself (`python -m api.server`, then open `http://127.0.0.1:8000/` — or the Render URL) it uses the page's own address; from the separate static server on port 8080 it uses `http://127.0.0.1:8000`. Type another address in the panel to override it; clear the field to go back to the default.

The signal overlay refreshes after edits. Pointer drags use a debounced 0.75 m preview; release triggers a 0.25 m prediction. Previous fetch requests are aborted and sequence-number checks ignore stale responses. View modes include signal, best-server, SINR, throughput and coverage. Opacity, weak-zone highlighting, RSSI contours, hover probes, summary stats, A/B captures, split-view comparison and PNG export are available in the WiFi panel.

Run the Step 9 real-API Playwright workflow with:

```bat
python web\tests\playwright_heatmap_integration.py
```

It needs Python Playwright and Chromium installed. It starts a temporary local stdlib API server, creates a two-room floor plan and two routers, measures update latency, captures screenshots for all modes and A/B compare, and tests PNG export.

## Current MVP limits

- Rooms are labels attached to rectangles, not a fully constrained architectural wall graph. Adjacent room rectangles with a shared identical edge do not need duplicate shared walls, but partial overlapping segments are not automatically merged.
- Router names are editor metadata (`metadata.router_names`) because schema v1 intentionally keeps router objects to the core RF fields.
- Photo calibration establishes physical scale and rotation; it does not infer the floor-plan origin automatically. Position the traced geometry relative to the calibrated photo using pan/zoom and the canvas grid.
- The heatmap shows the simulator's prediction, not measured RF data. SINR is a proxy and does not fully simulate CSMA/CA airtime contention. AI mode automatically reports/falls back to physics when a compatible ONNX model is unavailable.

