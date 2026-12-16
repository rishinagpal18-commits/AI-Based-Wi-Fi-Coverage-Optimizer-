"""Step 10 UI test: streamed optimizer, ghost routers, explanation cards and Apply.

Uses the repository's exact HTML/CSS/JS, a real local stdlib HTTP API process,
and Playwright Chromium. In the sandbox the page is injected because direct
navigation to local URLs is restricted; API fetches still use real HTTP.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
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
    server_log = SCREENSHOTS / "step10_optimizer_api_server.log"
    with tempfile.TemporaryDirectory(prefix="wifi_twin_step10_layouts_") as layouts_dir:
        env = os.environ.copy()
        env.update({"WIFITWIN_HOST": "127.0.0.1", "WIFITWIN_PORT": str(port),
                    "WIFITWIN_LAYOUTS_DIR": layouts_dir, "WIFITWIN_CORS_ORIGIN": "*"})
        with server_log.open("w", encoding="utf-8") as log:
            server = subprocess.Popen([sys.executable, "-m", "api.server"], cwd=ROOT,
                                      env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                ready = False
                for _ in range(100):
                    if server.poll() is not None:
                        raise RuntimeError(f"API server exited early; see {server_log}")
                    try:
                        import urllib.request
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=.25) as res:
                            if res.status == 200:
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
                  const __realFetch = window.fetch.bind(window);
                  window.fetch = async (url, opts) => {{
                    const match=String(url).match(/presets\\/([^/]+)\\.json/);
                    const value=match && window.__wifiPresetFixtures[match[1]];
                    if(value) return {{ok:true,status:200,json:async()=>JSON.parse(JSON.stringify(value))}};
                    return __realFetch(url, opts);
                  }};
                """
                debug_js = """
                  window.__wifiOptimizerState=()=>({layout, ghosts:optimizerGhosts.map(r=>({...r})), result:optimizerResult,
                    progressPct:document.querySelector('#optimizerProgressPct').textContent,
                    status:document.querySelector('#optimizerStatus').textContent});
                  window.__wifiProgressSamples=[];
                  const __progressObserver = new MutationObserver(()=>window.__wifiProgressSamples.push({
                    pct:document.querySelector('#optimizerProgressPct').textContent,
                    label:document.querySelector('#optimizerProgressLabel').textContent}));
                  __progressObserver.observe(document.querySelector('#optimizerProgressPct'),{childList:true,subtree:true,characterData:true});
                """
                html = html.replace('<link rel="stylesheet" href="./styles.css">', f"<style>{css}</style>")
                html = html.replace('value="http://127.0.0.1:8000"', f'value="http://127.0.0.1:{port}"')
                html = html.replace('<script type="module" src="./js/app.js"></script>',
                                    f"<script>{bootstrap}</script><script>{app_js}\n{debug_js}</script>")
                launch_options = {"headless": True, "args": ["--no-sandbox", "--disable-dev-shm-usage", "--disable-web-security"]}
                if os.environ.get("WIFI_TWIN_CHROMIUM"):
                    launch_options["executable_path"] = os.environ["WIFI_TWIN_CHROMIUM"]
                elif Path("/usr/bin/chromium").exists():
                    launch_options["executable_path"] = "/usr/bin/chromium"
                with sync_playwright() as p:
                    browser = p.chromium.launch(**launch_options)
                    page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
                    page.on("pageerror", lambda exc: errors.append(str(exc)))
                    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
                    page.set_default_timeout(20000)
                    page.set_content(html, wait_until="load")
                    page.locator("#presetSelect").select_option("2bhk")
                    page.wait_for_function("() => document.querySelector('#wallCount').textContent !== '0 walls'")
                    page.locator('button[data-panel="optimizer"]').click()
                    page.locator("#optimizerRouterCount").fill("2")
                    page.locator("#optimizerBudget").fill("0.5")
                    page.locator("#optimizerSeed").fill("20261010")
                    started = time.perf_counter()
                    page.locator("#runOptimizerBtn").click()
                    page.wait_for_function("() => document.querySelector('#optimizerStatus').textContent === 'PHYSICS VERIFIED'", timeout=25000)
                    client_elapsed_s = time.perf_counter() - started
                    state = page.evaluate("() => window.__wifiOptimizerState()")
                    assert state["result"] and state["result"]["physics_verified"]
                    assert len(state["ghosts"]) == 2, f"expected 2 ghost routers, got {len(state['ghosts'])}"
                    assert len(state["result"]["per_router_explanations"]) == 2
                    assert state["result"]["proposal_engine_used"] in ("onnx_unet", "physics_fallback")
                    assert page.locator("#optimizerExplanations .optimizer-router-explanation").count() == 2
                    assert float(state["progressPct"].replace("%", "")) == 100
                    page.screenshot(path=str(SCREENSHOTS / "step10_optimizer_panel.png"), full_page=True)
                    page.screenshot(path=str(SCREENSHOTS / "step10_ghost_routers.png"), full_page=True)

                    old_routers = state["layout"]["routers"]
                    page.locator("#applyOptimizerBtn").click()
                    page.wait_for_function("() => window.__wifiOptimizerState().ghosts.length === 0")
                    applied = page.evaluate("() => window.__wifiOptimizerState()")
                    assert len(applied["layout"]["routers"]) == 2
                    assert not page.locator("#applyOptimizerBtn").is_enabled()
                    page.screenshot(path=str(SCREENSHOTS / "step10_after_apply.png"), full_page=True)
                    assert not errors, f"browser errors: {errors}"
                    result = state["result"]
                    report = {
                        "test": "step10_optimizer_smoke", "status": "passed", "preset": "2bhk",
                        "router_count": 2, "walls": len(state["layout"]["walls"]),
                        "ghost_router_count_before_apply": len(state["ghosts"]),
                        "router_count_after_apply": len(applied["layout"]["routers"]),
                        "ghosts_cleared_after_apply": len(applied["ghosts"]) == 0,
                        "physics_verified": bool(result["physics_verified"]),
                        "proposal_engine_used": result["proposal_engine_used"],
                        "search_budget_s": 0.5, "server_total_elapsed_s": result["total_elapsed_s"],
                        "browser_elapsed_s": round(client_elapsed_s, 4),
                        "evaluations": result["evaluations"],
                        "progress_dom_samples": len(page.evaluate("() => window.__wifiProgressSamples")),
                        "before_metrics": result["before_metrics"], "after_metrics": result["after_metrics"],
                        "per_router_explanations": result["per_router_explanations"],
                        "browser_errors": errors,
                        "note": "Actual API requests ran over HTTP to the local stdlib server. In this sandbox the UI source is injected into Playwright because local page navigation is restricted. Proposal scoring reports physics_fallback when no compatible ONNX model is present."
                    }
                    (SCREENSHOTS / "step10_optimizer_report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
                    browser.close()
                    print(json.dumps(report, indent=2))
            finally:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill(); server.wait(timeout=5)


if __name__ == "__main__":
    main()
