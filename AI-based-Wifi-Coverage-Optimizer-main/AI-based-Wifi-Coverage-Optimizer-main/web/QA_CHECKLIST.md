# Manual QA checklist — Floor Plan Studio

Use `run_editor.bat` from the repository root, then open `http://127.0.0.1:8080/web/`.

## First five minutes

- [ ] Page opens with no build/install step and a blank canvas.
- [ ] Choose **Room** and click-drag a rectangle; four walls and a room label appear.
- [ ] Choose **Wall**, click a start point and several endpoints; wall segments chain together until Escape.
- [ ] Check the live metre length while drawing; adjust the grid size and confirm endpoints snap to the grid and existing endpoints/axes.
- [ ] Hold Shift while drawing and confirm the current wall segment becomes horizontal or vertical.
- [ ] Use the 10 cm partition, 23 cm brick and 15 cm RCC presets; inspect the selected wall's material and thickness.

## Openings and selection

- [ ] Select a wall, add a doorway, and confirm the doorway displays as a true gap.
- [ ] Add a closed door and a window; confirm their visual styles differ from a doorway.
- [ ] Select an opening and drag its handle along the wall. Change offset, width, kind and replacement material in the inspector.
- [ ] Shift-click two walls and move them together; repeat with a wall and router.
- [ ] Select a router, change its name, TX power, antenna gain, band and channel; confirm the Routers tab updates.
- [ ] Select a wall/router/opening and press Delete. Verify unrelated items remain.
- [ ] Copy/paste one wall and one router with Ctrl+C/Ctrl+V; confirm the copy is offset and has a new ID.

## Navigation and files

- [ ] Zoom using mouse wheel and +/-; use Fit view to restore the drawing.
- [ ] Hold Space and drag to pan. Toggle Grid and check the metre scale bar.
- [ ] Import a floor-plan photo. Enter a known distance and click two reference points; verify the calibrated image stays under traced geometry.
- [ ] Refresh the browser and verify autosaved layout restoration.
- [ ] Export JSON and open it in a text editor; confirm schema v1, metre units, walls, openings and routers are present.
- [ ] Import that JSON back and confirm the drawing is preserved.
- [ ] Load Studio, 1BHK, 2BHK, 3BHK, Office and Hostel corridor from the preset dropdown.

## History and keyboard

- [ ] Drag a wall endpoint; Ctrl+Z restores its exact previous position and Ctrl+Y reapplies the drag.
- [ ] Undo/redo drawing, opening, router, deletion, and property changes.
- [ ] Verify V/W/R/O/A tool shortcuts, Escape to cancel wall chaining, and Delete/Backspace for deletion.

## Step 8 automated Playwright smoke test

- [x] Draw rectangle (4 walls) + interior partition (5 total).
- [x] Place one router.
- [x] Drag a wall endpoint and assert geometry changes.
- [x] Ctrl+Z restores the original endpoint; Ctrl+Y restores the dragged endpoint.
- [x] Add and drag a doorway.
- [x] Load the real 2BHK preset fixture (10 walls, 2 routers) and export schema-v1 JSON.
- [x] No browser console or page errors were observed in the smoke run.

The automated report is `web/screenshots/playwright_report.json`. The browser policy in the sandbox blocked navigation to local URLs, so the test injected the same local HTML, CSS and JS into Playwright; preset fixture JSONs came from the repository. Run the checklist above in your actual browser before presenting the demo.

## Step 9 — Live Wi-Fi heatmap QA

- [ ] Start `run.bat` and `run_editor.bat` in separate terminals.
- [ ] Open `http://127.0.0.1:8080/web/`, draw a room, partition, and place two routers.
- [ ] Open WiFi panel and confirm prediction status turns ready and the heatmap overlays the canvas.
- [ ] Drag a router and then a wall endpoint: verify low-resolution preview appears during drag and sharper result appears after release.
- [ ] Verify stale requests are cancelled/ignored when moving rapidly or changing an input before the debounce completes.
- [ ] Switch Signal (dBm), Best-server, SINR (dB), Throughput (Mbps), and Coverage classes; check legend changes for each mode.
- [ ] Change opacity to 0% then 100%; turn contours and weak/dead-zone highlighting on/off.
- [ ] Hover across cells and verify RSSI, SINR, throughput and serving router update.
- [ ] Verify coverage, dead area, P5 throughput and health score match the API result.
- [ ] Capture A, move a router or wall, wait for a new prediction, capture B, and enable side-by-side compare; verify A is on the left and B is on the right.
- [ ] Export a heatmap PNG and confirm the downloaded image includes the current overlay and floor plan.
- [ ] Disconnect the API and verify a visible error is shown instead of presenting a new result as current.
- [ ] Set the API URL to a non-default port and confirm the editor uses it.

## Step 10 — router optimizer QA

- [ ] Start the API with `run.bat` and open the editor with `run_editor.bat`.
- [ ] Load 2BHK, open the **Optimize** tab and run a two-router balanced search with a fixed seed.
- [ ] Confirm progress advances during the search and the final status says **PHYSICS VERIFIED**.
- [ ] Confirm ghost routers appear without immediately moving the actual routers.
- [ ] Check each per-router explanation includes position, channel, TX power and physics-verification status.
- [ ] Compare before/after coverage, dead area, P5 throughput and health score.
- [ ] Click **Hide suggestions** and verify the original layout/router positions remain unchanged.
- [ ] Run again and click **Apply verified positions**; confirm ghosts disappear and actual routers move to the verified recommendations.
- [ ] Enable **Find minimum N**, choose a target coverage, and inspect `target_reached` / recommended router count.
- [ ] Try objective presets `max_coverage`, `balanced` and `min_cost`; run with a changed seed and confirm it is recorded in the result.
- [ ] If a compatible ONNX file is available, confirm the eyebrow says **AI PROPOSES · PHYSICS VERIFIES**. Without one, the UI must say **PHYSICS FALLBACK · PHYSICS VERIFIES**.

Automated Step 10 test: `python web\tests\playwright_optimizer_smoke.py`. Captures and machine-readable report are `web/screenshots/step10_optimizer_panel.png`, `step10_ghost_routers.png`, `step10_after_apply.png`, and `step10_optimizer_report.json`. The sandbox blocks direct local-page navigation, so it injects the actual editor sources while all optimizer calls run over HTTP against the local stdlib API.
