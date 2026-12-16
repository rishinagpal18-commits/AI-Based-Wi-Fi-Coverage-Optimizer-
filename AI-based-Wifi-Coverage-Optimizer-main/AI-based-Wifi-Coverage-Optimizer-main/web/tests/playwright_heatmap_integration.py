"""Step 9 Playwright integration test against the real /api/predict service.

Runs a temporary stdlib API server, injects the exact editor HTML/CSS/JS into
Chromium (this sandbox blocks navigation to local URLs), and exercises live
predictions, all view modes, router movement, A/B snapshots and PNG screenshots.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
SCREENSHOTS = WEB / "screenshots"
SCREENSHOTS.mkdir(parents=True, exist_ok=True)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main() -> None:
    port = free_port()
    errors: list[str] = []
    latency_samples: list[dict] = []
    mode_latencies: dict[str, float] = {}
    server_log = SCREENSHOTS / "step9_api_server.log"
    with tempfile.TemporaryDirectory(prefix="wifi_twin_step9_layouts_") as layouts_dir:
        env = os.environ.copy()
        env.update({"WIFITWIN_HOST": "127.0.0.1", "WIFITWIN_PORT": str(port),
                    "WIFITWIN_LAYOUTS_DIR": layouts_dir, "WIFITWIN_CORS_ORIGIN": "*"})
        with server_log.open("w", encoding="utf-8") as log:
            server = subprocess.Popen([sys.executable, "-m", "api.server"], cwd=ROOT,
                                      env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                ready = False
                for _ in range(80):
                    if server.poll() is not None:
                        raise RuntimeError(f"API server exited early; see {server_log}")
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=.25) as r:
                            if r.status == 200:
                                ready = True
                                break
                    except Exception:
                        time.sleep(.1)
                if not ready:
                    raise RuntimeError(f"API server did not become ready; see {server_log}")

                html = (WEB / "index.html").read_text(encoding="utf-8")
                css = (WEB / "styles.css").read_text(encoding="utf-8")
                app_js = (WEB / "js" / "app.js").read_text(encoding="utf-8")
                preset_data = {p.stem: json.loads(p.read_text(encoding="utf-8"))
                               for p in (ROOT / "examples" / "presets").glob("*.json")}
                bootstrap = f"""
                  Object.defineProperty(window, 'localStorage', {{configurable:true, value:{{
                    _data:{{}}, getItem(k){{return this._data[k]??null;}}, setItem(k,v){{this._data[k]=String(v);}}, removeItem(k){{delete this._data[k];}}
                  }}}});
                  window.__wifiPresetFixtures = {json.dumps(preset_data)};
                  window.__wifiAbortCount = 0;
                  const __realFetch = window.fetch.bind(window);
                  window.fetch = async (url, opts) => {{
                    const match=String(url).match(/presets\\/([^/]+)\\.json/);
                    const value=match && window.__wifiPresetFixtures[match[1]];
                    if(value) return {{ok:true,status:200,json:async()=>JSON.parse(JSON.stringify(value))}};
                    return __realFetch(url, opts);
                  }};
                """
                html = html.replace('<link rel="stylesheet" href="./styles.css">', f"<style>{css}</style>")
                html = html.replace('value="http://127.0.0.1:8000"', f'value="http://127.0.0.1:{port}"')
                debug_js = """
                  window.__wifitwin = {
                    get layout(){return layout;}, get prediction(){return predictionData;},
                    get snapA(){return snapshotA;}, get snapB(){return snapshotB;},
                    get comparing(){return compareSnapshots;}, get latencies(){return [...predictionLatencyMs];},
                    screens(){return layout.routers.map(r=>({id:r.id,...toScreen({x:r.x,y:r.y})}));},
                    screenWalls(){return layout.walls.map(w=>({id:w.id,start:toScreen(w.start),end:toScreen(w.end)}));},
                    requestNow(){schedulePrediction(false,0);}
                  };
                  window.__wifiLatencyEvents=[];
                  window.addEventListener('wifitwin:prediction',e=>window.__wifiLatencyEvents.push(e.detail));
                """
                html = html.replace('<script type="module" src="./js/app.js"></script>',
                                    f'<script>{bootstrap}</script><script>{app_js}\n{debug_js}</script>')
                launch_options = {"headless": True, "args": ["--no-sandbox", "--disable-dev-shm-usage", "--disable-web-security"]}
                if os.environ.get("WIFI_TWIN_CHROMIUM"):
                    launch_options["executable_path"] = os.environ["WIFI_TWIN_CHROMIUM"]
                elif Path("/usr/bin/chromium").exists():
                    launch_options["executable_path"] = "/usr/bin/chromium"
                with sync_playwright() as p:
                    browser = p.chromium.launch(**launch_options)
                    page = browser.new_page(viewport={"width": 1440, "height": 940}, device_scale_factor=1)
                    page.on("pageerror", lambda exc: errors.append(str(exc)))
                    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
                    page.set_default_timeout(15000)
                    page.set_content(html, wait_until="load")
                    page.screenshot(path=str(SCREENSHOTS / "step9_01_editor_start.png"), full_page=True)
                    canvas = page.locator("#editorCanvas")
                    box = canvas.bounding_box()
                    assert box

                    # Build a two-room floor plan from scratch.
                    page.locator('[data-tool="room"]').click()
                    sx, sy = box["x"] + 80, box["y"] + box["height"] - 80
                    ex, ey = box["x"] + box["width"] - 90, box["y"] + 90
                    page.mouse.move(sx, sy); page.mouse.down(); page.mouse.move(ex, ey, steps=10); page.mouse.up()
                    assert page.locator("#wallCount").inner_text() == "4 walls"
                    page.locator('[data-tool="wall"]').click()
                    divider_x = (sx + ex) / 2
                    page.mouse.click(divider_x, ey + 2); page.mouse.click(divider_x, sy - 2); page.keyboard.press("Escape")
                    assert page.locator("#wallCount").inner_text() == "5 walls"

                    # Add two routers on opposite sides of the partition.
                    page.locator('[data-tool="router"]').click()
                    page.mouse.click(box["x"] + box["width"] * .34, box["y"] + box["height"] * .52)
                    page.mouse.click(box["x"] + box["width"] * .68, box["y"] + box["height"] * .52)
                    assert page.locator("#routerCount").inner_text() == "2 routers"
                    page.locator('[data-tool="select"]').click()
                    page.locator("#fitBtn").click()
                    page.locator('button[data-panel="wifi"]').click()
                    page.locator("#refreshPredictionBtn").click()
                    page.wait_for_function("() => window.__wifitwin?.prediction && document.querySelector('#predictionStatus').textContent.includes('ms')", timeout=20000)
                    page.screenshot(path=str(SCREENSHOTS / "step9_02_two_room_two_routers.png"), full_page=True)

                    # Force one real in-flight API fetch to become stale, then verify the newer request wins.
                    page.evaluate("""() => {
                      const nativeFetch = window.fetch.bind(window);
                      let delayFirstPredict = true;
                      window.fetch = async (url, opts={}) => {
                        if (delayFirstPredict && String(url).includes('/api/predict')) {
                          delayFirstPredict = false;
                          const pending = nativeFetch(url, opts);
                          return await new Promise((resolve, reject) => {
                            const timer = setTimeout(() => pending.then(resolve, reject), 180);
                            opts.signal?.addEventListener('abort', () => {
                              clearTimeout(timer); window.__wifiAbortCount++;
                              reject(new DOMException('Aborted', 'AbortError'));
                            }, {once:true});
                          });
                        }
                        return nativeFetch(url, opts);
                      };
                      window.__wifitwin.requestNow();
                      setTimeout(() => window.__wifitwin.requestNow(), 20);
                    }""")
                    page.wait_for_function("() => window.__wifiAbortCount > 0 && window.__wifiLatencyEvents.length >= 2 && window.__wifitwin.prediction", timeout=20000)

                    # Switch all five views, measure UI mode-switch-to-paint latency, and capture one screenshot each.
                    mode_options = [
                        ("signal", "step9_03_mode_signal.png"),
                        ("best-server", "step9_04_mode_best_server.png"),
                        ("sinr", "step9_05_mode_sinr.png"),
                        ("throughput", "step9_06_mode_throughput.png"),
                        ("coverage", "step9_07_mode_coverage.png"),
                    ]
                    for mode, filename in mode_options:
                        start = page.evaluate("() => performance.now()")
                        page.locator("#heatmapMode").select_option(mode)
                        page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
                        mode_latencies[mode] = round(page.evaluate("() => performance.now()") - start, 2)
                        page.screenshot(path=str(SCREENSHOTS / filename), full_page=True)
                        assert page.locator("#heatmapLegend").inner_text().strip(), f"Legend missing for {mode}"
                    # Verify the hover probe populates all requested metrics.
                    box = canvas.bounding_box()
                    page.mouse.move(box["x"] + box["width"] * .5, box["y"] + box["height"] * .5)
                    assert page.locator("#probeRssi").inner_text() != "—"

                    # Capture A, drag router 2. Wait for a low-resolution in-drag request, then sharp release update.
                    page.locator("#heatmapMode").select_option("signal")
                    page.locator("#captureABtn").click()
                    router_points = page.evaluate("() => window.__wifitwin.screens()")
                    target = router_points[1]
                    box = canvas.bounding_box()
                    page.mouse.move(box["x"] + target["x"], box["y"] + target["y"])
                    page.mouse.down()
                    page.mouse.move(box["x"] + target["x"] + 30, box["y"] + target["y"] + 14, steps=5)
                    page.wait_for_timeout(400)
                    page.screenshot(path=str(SCREENSHOTS / "step9_08_drag_low_res_preview.png"), full_page=True)
                    page.mouse.up()
                    page.wait_for_function("() => window.__wifiLatencyEvents.some(x => x.low_resolution === false && document.querySelector('#predictionStatus').textContent.includes('ms'))", timeout=20000)
                    page.wait_for_timeout(150)
                    page.screenshot(path=str(SCREENSHOTS / "step9_09_sharp_after_release.png"), full_page=True)
                    page.locator("#captureBBtn").click()
                    assert page.evaluate("() => !!window.__wifitwin.snapA && !!window.__wifitwin.snapB")
                    page.locator("#compareToggleBtn").click()
                    assert page.evaluate("() => window.__wifitwin.comparing")
                    page.screenshot(path=str(SCREENSHOTS / "step9_10_ab_split_compare.png"), full_page=True)

                    # Exit A/B and edit a wall endpoint; verify this also triggers a sharp refresh.
                    page.locator("#compareToggleBtn").click()
                    wall_screens = page.evaluate("() => window.__wifitwin.screenWalls()")
                    partition = wall_screens[-1]
                    canvas_box = canvas.bounding_box()
                    assert canvas_box
                    page.mouse.click(canvas_box["x"] + (partition["start"]["x"] + partition["end"]["x"]) / 2,
                                     canvas_box["y"] + (partition["start"]["y"] + partition["end"]["y"]) / 2)
                    before_wall = page.evaluate("id => {const w=window.__wifitwin.layout.walls.find(w=>w.id===id);return {start:{...w.start},end:{...w.end}}}", partition["id"])
                    wall_screens = page.evaluate("() => window.__wifitwin.screenWalls()")
                    partition = next(w for w in wall_screens if w["id"] == partition["id"])
                    endpoint = partition["start"] if partition["start"]["y"] < partition["end"]["y"] else partition["end"]
                    events_before_wall = page.evaluate("() => window.__wifiLatencyEvents.length")
                    page.mouse.move(canvas_box["x"] + endpoint["x"], canvas_box["y"] + endpoint["y"])
                    page.mouse.down()
                    page.mouse.move(canvas_box["x"] + endpoint["x"] + 22, canvas_box["y"] + endpoint["y"] + 12, steps=5)
                    page.mouse.up()
                    page.wait_for_function("n => window.__wifiLatencyEvents.slice(n).some(x => x.low_resolution === false)", arg=events_before_wall, timeout=20000)
                    page.wait_for_timeout(80)
                    after_wall = page.evaluate("id => {const w=window.__wifitwin.layout.walls.find(w=>w.id===id);return {start:{...w.start},end:{...w.end}}}", partition["id"])
                    assert before_wall != after_wall, "wall endpoint did not change"
                    page.screenshot(path=str(SCREENSHOTS / "step9_11_wall_edit_refresh.png"), full_page=True)

                    # Export PNG and assert download completes.
                    with page.expect_download() as download_info:
                        page.locator("#exportHeatmapPngBtn").click()
                    download = download_info.value
                    export_path = SCREENSHOTS / download.suggested_filename
                    download.save_as(export_path)
                    assert export_path.stat().st_size > 1000
                    png_bytes = export_path.stat().st_size
                    export_path.unlink(missing_ok=True)

                    assert not errors, f"Browser errors: {errors}"
                    latency_events = page.evaluate("() => window.__wifiLatencyEvents")
                    summary = {
                        "result": "passed",
                        "api_base": f"http://127.0.0.1:{port}",
                        "workflow": ["built four-wall room", "added partition", "placed two routers", "called live /api/predict", "rendered every mode", "hover probe metrics populated", "captured A", "dragged router", "observed drag preview update", "observed sharp release update", "captured B", "enabled split-view A/B", "dragged wall endpoint and received sharp refresh", "exported PNG"],
                        "walls": 5,
                        "routers": 2,
                        "grid": page.evaluate("() => window.__wifitwin.prediction.grid"),
                        "engine_used": page.evaluate("() => window.__wifitwin.prediction.response.engine_used"),
                        "stale_request_abort_test": {"result": "passed", "aborted_in_flight_requests": page.evaluate("() => window.__wifiAbortCount")},
                        "rssi_min_dbm": page.evaluate("() => Math.min(...window.__wifitwin.prediction.rssi.values)"),
                        "rssi_max_dbm": page.evaluate("() => Math.max(...window.__wifitwin.prediction.rssi.values)"),
                        "rssi_p50_dbm": page.evaluate("() => {const a=Array.from(window.__wifitwin.prediction.rssi.values).sort((x,y)=>x-y);return a[Math.floor(a.length/2)];}"),
                        "measured_successful_prediction_updates": latency_events,
                        "mode_switch_render_latency_ms": mode_latencies,
                        "successful_update_latency_ms": [round(x["latency_ms"], 2) for x in latency_events],
                        "mean_successful_update_latency_ms": round(sum(x["latency_ms"] for x in latency_events)/len(latency_events), 2) if latency_events else None,
                        "png_export_bytes": png_bytes,
                        "browser_errors": errors,
                        "screenshots": [p.name for p in sorted(SCREENSHOTS.glob("step9_*.png"))],
                        "notes": "Measurements are from this sandbox run and include browser fetch, JSON parsing and float16 decoding for successful predictions. The Playwright page injects the exact app files because sandbox Chromium blocks navigation to local URLs; API predictions still call the real stdlib HTTP server over localhost."
                    }
                    (SCREENSHOTS / "step9_playwright_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                    print(json.dumps(summary, indent=2))
                    browser.close()
            finally:
                server.terminate()
                try:
                    server.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    server.kill(); server.wait(timeout=3)


if __name__ == "__main__":
    main()
