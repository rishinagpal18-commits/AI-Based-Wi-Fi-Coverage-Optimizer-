"""Browser integration for the Step 12 PDF download using a real local API."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main() -> None:
    api_port = free_port()
    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="wifi_twin_step12_layouts_") as layouts_dir, tempfile.TemporaryDirectory(prefix="wifi_twin_step12_dl_") as downloads:
        env = os.environ.copy()
        env.update({"WIFITWIN_HOST": "127.0.0.1", "WIFITWIN_PORT": str(api_port),
                    "WIFITWIN_LAYOUTS_DIR": layouts_dir, "WIFITWIN_CORS_ORIGIN": "*"})
        log_path = Path(downloads) / "api.log"
        with log_path.open("w", encoding="utf-8") as log:
            server = subprocess.Popen([sys.executable, "-m", "api.server"], cwd=ROOT, env=env,
                                      stdout=log, stderr=subprocess.STDOUT)
            try:
                import urllib.request
                ready = False
                for _ in range(100):
                    if server.poll() is not None:
                        raise RuntimeError(f"API exited early; see {log_path}")
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{api_port}/api/health", timeout=0.25) as res:
                            if res.status == 200:
                                ready = True
                                break
                    except Exception:
                        time.sleep(0.1)
                if not ready:
                    raise RuntimeError(f"API did not become ready; see {log_path}")

                html = (WEB / "index.html").read_text(encoding="utf-8")
                css = (WEB / "styles.css").read_text(encoding="utf-8")
                app_js = (WEB / "js" / "app.js").read_text(encoding="utf-8")
                fixtures = {p.stem: json.loads(p.read_text(encoding="utf-8"))
                            for p in (ROOT / "examples" / "presets").glob("*.json")}
                bootstrap = f"""
                  Object.defineProperty(window, 'localStorage', {{configurable:true, value:{{
                    _data:{{}}, getItem(k){{return this._data[k]??null;}}, setItem(k,v){{this._data[k]=String(v);}}, removeItem(k){{delete this._data[k];}}
                  }}}});
                  window.__wifiPresetFixtures = {json.dumps(fixtures)};
                  const __realFetch = window.fetch.bind(window);
                  window.fetch = async (url, opts) => {{
                    const match=String(url).match(/presets\\/([^/]+)\\.json/);
                    const value=match && window.__wifiPresetFixtures[match[1]];
                    if(value) return {{ok:true,status:200,json:async()=>JSON.parse(JSON.stringify(value))}};
                    return __realFetch(url, opts);
                  }};
                """
                html = html.replace('<link rel="stylesheet" href="./styles.css">', f"<style>{css}</style>")
                html = html.replace('value="http://127.0.0.1:8000"', f'value="http://127.0.0.1:{api_port}"')
                html = html.replace('<script type="module" src="./js/app.js"></script>',
                                    f"<script>{bootstrap}</script><script>{app_js}</script>")
                launch_options = {"headless": True, "args": ["--no-sandbox", "--disable-dev-shm-usage", "--disable-web-security"]}
                if os.environ.get("WIFI_TWIN_CHROMIUM"):
                    launch_options["executable_path"] = os.environ["WIFI_TWIN_CHROMIUM"]
                elif Path("/usr/bin/chromium").exists():
                    launch_options["executable_path"] = "/usr/bin/chromium"
                with sync_playwright() as p:
                    browser = p.chromium.launch(**launch_options)
                    context = browser.new_context(accept_downloads=True, viewport={"width": 1440, "height": 920})
                    page = context.new_page()
                    page.on("pageerror", lambda exc: errors.append(str(exc)))
                    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
                    page.set_default_timeout(15000)
                    page.set_content(html, wait_until="load")
                    page.locator("#presetSelect").select_option("2bhk")
                    expect(page.locator("#wallCount")).to_contain_text("walls")
                    page.locator('[data-panel="wifi"]').click()
                    button = page.locator("#exportSiteReportBtn")
                    expect(button).to_be_visible()
                    with page.expect_download(timeout=30000) as download_info:
                        button.click()
                    download = download_info.value
                    destination = Path(downloads) / download.suggested_filename
                    download.save_as(destination)
                    data = destination.read_bytes()
                    assert data.startswith(b"%PDF-"), "Browser download was not a PDF"
                    assert len(data) > 4000, f"PDF unexpectedly small: {len(data)} bytes"
                    assert not errors, "Browser errors: " + " | ".join(errors)
                    print(f"PASS browser PDF download: {download.suggested_filename}, {len(data)} bytes; no browser errors")
                    browser.close()
            finally:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=5)


if __name__ == "__main__":
    main()
