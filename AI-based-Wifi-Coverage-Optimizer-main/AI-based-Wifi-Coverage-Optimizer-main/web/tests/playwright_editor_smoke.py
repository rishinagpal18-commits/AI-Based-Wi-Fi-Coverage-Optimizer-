"""Playwright browser workflow smoke test for the vanilla wifi_twin editor.

Run with: python web/tests/playwright_editor_smoke.py
Requires the optional Python package `playwright` and an installed Chromium.
The sandbox browser policy blocks navigation to local URLs, so this test injects
these exact local HTML/CSS/JS sources into a Playwright page. Preset fetch is
shimmed with the repository's real JSON files; no editor code is rewritten.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
SCREENSHOTS = WEB / "screenshots"
SCREENSHOTS.mkdir(parents=True, exist_ok=True)


def main() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    css = (WEB / "styles.css").read_text(encoding="utf-8")
    app_js = (WEB / "js" / "app.js").read_text(encoding="utf-8")
    preset_data = {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in (ROOT / "examples" / "presets").glob("*.json")
    }
    debug_js = """
      window.__wifiState = () => ({layout, selected:[...selected], undo:undoStack.length, redo:redoStack.length, tool});
      window.__wifiScreenWalls = () => layout.walls.map(w => ({id:w.id,start:toScreen(w.start),end:toScreen(w.end),worldStart:w.start,worldEnd:w.end}));
      window.__wifiScreenOpening = (wid, idx) => { const w=layout.walls.find(x=>x.id===wid),o=w.openings[idx],len=wallLength(w),t=(o.offset_m+o.width_m/2)/len; return toScreen({x:w.start.x+(w.end.x-w.start.x)*t,y:w.start.y+(w.end.y-w.start.y)*t}); };
    """
    bootstrap = """
      Object.defineProperty(window, 'localStorage', {configurable:true, value:{getItem:()=>null,setItem:()=>{},removeItem:()=>{}}});
      window.__wifiPresetFixtures = PRESET_DATA;
      window.fetch = async (url) => { const match=String(url).match(/presets\\/([^/]+)\\.json/); const value=match && window.__wifiPresetFixtures[match[1]]; return value ? {ok:true,status:200,json:async()=>JSON.parse(JSON.stringify(value))} : {ok:false,status:404,json:async()=>({})}; };
    """.replace("PRESET_DATA", json.dumps(preset_data))
    html = html.replace('<link rel="stylesheet" href="./styles.css">', f"<style>{css}</style>")
    html = html.replace(
        '<script type="module" src="./js/app.js"></script>',
        f"<script>{bootstrap}</script><script>{app_js}\n{debug_js}</script>",
    )

    errors: list[str] = []
    with sync_playwright() as p:
        launch_options = {
            "headless": True,
            "args": ["--no-sandbox", "--disable-dev-shm-usage", "--disable-web-security"],
        }
        browser_path = os.environ.get("WIFI_TWIN_CHROMIUM")
        if browser_path:
            launch_options["executable_path"] = browser_path
        elif Path("/usr/bin/chromium").exists():
            launch_options["executable_path"] = "/usr/bin/chromium"
        browser = p.chromium.launch(**launch_options)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        page.set_content(html, wait_until="load")
        page.screenshot(path=str(SCREENSHOTS / "01-editor-start.png"), full_page=True)
        canvas = page.locator("#editorCanvas")
        box = canvas.bounding_box()
        assert box

        # Script a two-room shell: rectangle = four walls, then a partition = fifth wall.
        page.locator('[data-tool="room"]').click()
        sx, sy = box["x"] + 80, box["y"] + box["height"] - 75
        ex, ey = box["x"] + box["width"] - 75, box["y"] + 75
        page.mouse.move(sx, sy)
        page.mouse.down()
        page.mouse.move(ex, ey, steps=12)
        page.mouse.up()
        assert page.locator("#wallCount").inner_text() == "4 walls"

        page.locator('[data-tool="wall"]').click()
        partition_x = (sx + ex) / 2
        page.mouse.click(partition_x, ey + 2)
        page.mouse.click(partition_x, sy - 2)
        page.keyboard.press("Escape")
        assert page.locator("#wallCount").inner_text() == "5 walls"

        page.locator('[data-tool="router"]').click()
        page.mouse.click(box["x"] + (partition_x - box["x"]) * 0.48, box["y"] + box["height"] * 0.48)
        assert page.locator("#routerCount").inner_text() == "1 router"
        page.locator('[data-tool="select"]').click()
        page.locator("#fitBtn").click()
        page.wait_for_timeout(150)
        page.screenshot(path=str(SCREENSHOTS / "02-two-room-house.png"), full_page=True)

        # Select the partition and drag its top endpoint. Check actual geometry, not just UI feedback.
        box = canvas.bounding_box()
        walls = page.evaluate("() => window.__wifiScreenWalls()")
        partition = walls[-1]
        start = partition["start"]
        end = partition["end"]
        start_page = (box["x"] + start["x"], box["y"] + start["y"])
        end_page = (box["x"] + end["x"], box["y"] + end["y"])
        page.mouse.click((start_page[0] + end_page[0]) / 2, (start_page[1] + end_page[1]) / 2)
        before_drag = page.evaluate("() => window.__wifiState()")
        endpoint = start_page if start_page[1] < end_page[1] else end_page
        page.mouse.move(*endpoint, steps=2)
        page.mouse.down()
        page.mouse.move(endpoint[0] + 35, endpoint[1] + 20, steps=8)
        page.mouse.up()
        page.wait_for_timeout(150)
        after_drag = page.evaluate("() => window.__wifiState()")
        before_wall = before_drag["layout"]["walls"][-1]
        after_wall = after_drag["layout"]["walls"][-1]
        assert before_wall["start"] != after_wall["start"] or before_wall["end"] != after_wall["end"], "wall endpoint did not move"
        page.screenshot(path=str(SCREENSHOTS / "03-wall-endpoint-dragged.png"), full_page=True)

        page.keyboard.press("Control+z")
        after_undo = page.evaluate("() => window.__wifiState()")
        undo_wall = after_undo["layout"]["walls"][-1]
        assert undo_wall["start"] == before_wall["start"] and undo_wall["end"] == before_wall["end"], "undo did not restore original endpoint"
        page.screenshot(path=str(SCREENSHOTS / "04-after-undo.png"), full_page=True)
        page.keyboard.press("Control+y")
        after_redo = page.evaluate("() => window.__wifiState()")
        redo_wall = after_redo["layout"]["walls"][-1]
        assert redo_wall["start"] == after_wall["start"] and redo_wall["end"] == after_wall["end"], "redo did not restore moved endpoint"
        page.screenshot(path=str(SCREENSHOTS / "05-after-redo.png"), full_page=True)

        # Verify a wall-attached doorway can be added and dragged along the wall.
        state = page.evaluate("() => window.__wifiState()")
        bottom_wall = min(
            (w for w in state["layout"]["walls"] if abs(w["start"]["y"] - w["end"]["y"]) < 0.01),
            key=lambda w: (w["start"]["y"] + w["end"]["y"]) / 2,
        )
        wall_screen = next(w for w in page.evaluate("() => window.__wifiScreenWalls()") if w["id"] == bottom_wall["id"])
        page.mouse.click(box["x"] + (wall_screen["start"]["x"] + wall_screen["end"]["x"]) / 2,
                         box["y"] + (wall_screen["start"]["y"] + wall_screen["end"]["y"]) / 2)
        page.locator("#addDoorwayBtn").click()
        opening_key = page.evaluate("() => window.__wifiState().selected[0]")
        assert opening_key.startswith("opening:"), f"expected selected opening, got {opening_key}"
        _, opening_wall_id, opening_index = opening_key.split(":")
        before_opening = page.evaluate(f"() => window.__wifiState().layout.walls.find(w=>w.id==='{opening_wall_id}').openings[{opening_index}].offset_m")
        op_screen = page.evaluate(f"() => window.__wifiScreenOpening('{opening_wall_id}',{opening_index})")
        page.mouse.move(box["x"] + op_screen["x"], box["y"] + op_screen["y"], steps=2)
        page.mouse.down()
        page.mouse.move(box["x"] + op_screen["x"] + 28, box["y"] + op_screen["y"], steps=6)
        page.mouse.up()
        after_opening = page.evaluate(f"() => window.__wifiState().layout.walls.find(w=>w.id==='{opening_wall_id}').openings[{opening_index}].offset_m")
        assert abs(after_opening - before_opening) > 0.05, "opening did not drag along its wall"

        # The preset drop-down is live and consumes the real preset JSON data.
        page.locator("#presetSelect").select_option("2bhk")
        page.wait_for_timeout(100)
        preset_state = page.evaluate("() => window.__wifiState()")
        assert len(preset_state["layout"]["walls"]) >= 8 and len(preset_state["layout"]["routers"]) == 2
        with page.expect_download() as download_info:
            page.locator("#exportBtn").click()
        download = download_info.value
        download_path = SCREENSHOTS / download.suggested_filename
        download.save_as(download_path)
        exported = json.loads(download_path.read_text(encoding="utf-8"))
        assert exported["schema_version"] == 1 and len(exported["walls"]) >= 8 and len(exported["routers"]) == 2
        download_path.unlink(missing_ok=True)

        assert not errors, f"Browser errors: {errors}"
        report = {
            "result": "passed",
            "steps": [
                "render editor", "draw rectangular room (4 walls)", "draw partition (5 walls total)",
                "place router", "drag selected wall endpoint", "Ctrl+Z restores the original endpoint",
                "Ctrl+Y restores the dragged endpoint", "add and drag doorway", "load 2BHK preset", "export schema-v1 JSON",
            ],
            "wall_count_after_two_room_script": 5,
            "router_count_after_two_room_script": 1,
            "preset_2bhk_walls": len(preset_state["layout"]["walls"]),
            "preset_2bhk_routers": len(preset_state["layout"]["routers"]),
            "browser_errors": errors,
            "screenshots": [
                "01-editor-start.png", "02-two-room-house.png", "03-wall-endpoint-dragged.png",
                "04-after-undo.png", "05-after-redo.png",
            ],
            "note": "Local browser navigation is blocked by this sandbox's Chromium policy; the exact local HTML, CSS and JS sources are injected into the Playwright page, with the preset JSON loaded from the repository."
        }
        (SCREENSHOTS / "playwright_report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        browser.close()


if __name__ == "__main__":
    main()
