"""Render a dependency-light 2BHK one-AP vs two-AP network comparison PNG.

Uses the real network model at 0.25 m cells. No Matplotlib/Pillow dependency is
required; this script writes an RGB PNG using the stdlib and NumPy.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.layout import Layout, Router, wall_pieces
from core.network import analyze_network
from core.presets import load_preset
from core.propagation import predict_multi_router
from tools.render_propagation import _circle, _line, _png_bytes

OUT_DIR = ROOT / "examples" / "network_comparison"
WIDTH, HEIGHT = 1600, 940
BG = (248, 249, 247)
INK = (25, 31, 39)

# Compact 5 x 7 pixel font for the generated chart labels; scale is integer.
FONT = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01111", "10000", "10000", "10111", "10001", "10001", "01111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "10101", "01010"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "10000", "11110", "00001", "00001", "11110"),
    "6": ("01110", "10000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "00110", "00110"),
    "%": ("11001", "11010", "00100", "01000", "10110", "00110", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def draw_text(canvas: np.ndarray, x: int, y: int, text: str, *, scale: int = 2,
              color: tuple[int, int, int] = INK) -> None:
    cursor = x
    for character in text.upper():
        glyph = FONT.get(character, FONT[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "1":
                    x0, y0 = cursor + gx * scale, y + gy * scale
                    canvas[y0:min(y0 + scale, HEIGHT), x0:min(x0 + scale, WIDTH)] = color
        cursor += 6 * scale


def rssi_color(values: np.ndarray) -> np.ndarray:
    """Fixed -85..-25 dBm signal scale; dead values are shown in charcoal."""
    stops = np.asarray([
        [40, 35, 90], [42, 82, 185], [25, 165, 200],
        [48, 180, 105], [230, 210, 65], [220, 55, 45],
    ], dtype=np.float64)
    scaled = np.clip((values + 85.0) / 60.0, 0.0, 1.0) * (len(stops) - 1)
    low = np.floor(scaled).astype(int)
    high = np.minimum(low + 1, len(stops) - 1)
    frac = (scaled - low)[..., None]
    color = stops[low] * (1.0 - frac) + stops[high] * frac
    color = np.clip(color, 0, 255).astype(np.uint8)
    color[values < -85.0] = (60, 60, 67)
    return color


def make_case(layout: Layout, *, two_routers: bool) -> tuple[Layout, object]:
    base_router = replace(layout.routers[0], band_ghz=2.4, channel=1)
    if two_routers:
        second_source = layout.routers[1]
        second = replace(second_source, band_ghz=2.4, channel=6)
        layout = replace(layout, routers=(base_router, second))
    else:
        layout = replace(layout, routers=(base_router,))
    propagation = predict_multi_router(layout, cell_size_m=0.25)
    return layout, analyze_network(layout, propagation)


def draw_case(canvas: np.ndarray, x_left: int, title: str, layout: Layout, result,
              summary_top: int) -> None:
    panel_width = 752
    draw_text(canvas, x_left + 8, 58, title, scale=3)
    heat_top, heat_bottom = 100, 650
    heat_left, heat_right = x_left + 8, x_left + panel_width - 8
    rows, cols = result.shape
    scale = min((heat_right - heat_left) / cols, (heat_bottom - heat_top) / rows)
    plot_w, plot_h = max(1, int(cols * scale)), max(1, int(rows * scale))
    px = heat_left + ((heat_right - heat_left) - plot_w) // 2
    py = heat_top + ((heat_bottom - heat_top) - plot_h) // 2
    x_idx = np.minimum(cols - 1, np.floor(np.arange(plot_w) * cols / plot_w).astype(int))
    y_idx = np.minimum(rows - 1, np.floor(np.arange(plot_h) * rows / plot_h).astype(int))
    tile = rssi_color(result.best_server_rssi_dbm[np.ix_(y_idx, x_idx)])
    canvas[py:py + plot_h, px:px + plot_w] = np.flipud(tile)

    xmin, ymin = result.origin_x_m, result.origin_y_m
    xmax, ymax = xmin + cols * result.cell_size_m, ymin + rows * result.cell_size_m
    map_scale = min(plot_w / max(xmax - xmin, 1e-9), plot_h / max(ymax - ymin, 1e-9))
    actual_w, actual_h = (xmax - xmin) * map_scale, (ymax - ymin) * map_scale
    plot_x, plot_y = px + (plot_w - actual_w) / 2, py + (plot_h - actual_h) / 2

    def pixel(x: float, y: float) -> tuple[int, int]:
        return (int(round(plot_x + (x - xmin) * map_scale)),
                int(round(plot_y + actual_h - (y - ymin) * map_scale)))

    for wall in wall_pieces(layout):
        p0, p1 = pixel(wall.start.x, wall.start.y), pixel(wall.end.x, wall.end.y)
        color = (22, 26, 32) if wall.kind == "wall" else (205, 235, 240)
        _line(canvas, p0[0], p0[1], p1[0], p1[1], color,
              max(1, int(round(wall.thickness_m * map_scale / 2))))
    for router in layout.routers:
        cx, cy = pixel(router.x, router.y)
        _circle(canvas, cx, cy, 9, (252, 252, 252))
        _circle(canvas, cx, cy, 4, (20, 20, 20))

    summary = result.summary
    lines = [
        f"COVERAGE {summary.coverage_percentage:.1f}%  DEAD {summary.dead_area_m2:.1f}M2",
        f"P5 {summary.p5_throughput_mbps:.1f}MBPS  MED {summary.median_throughput_mbps:.1f}MBPS",
        f"SINR {summary.median_sinr_db:.1f}DB  HEALTH {summary.health_score:.1f}",
        f"ROAM OVERLAP {summary.roaming_overlap_percentage:.1f}%",
    ]
    for line_index, line in enumerate(lines):
        draw_text(canvas, x_left + 8, summary_top + line_index * 31, line, scale=2, color=INK)


def main() -> None:
    source = load_preset("2bhk")
    one_layout, one_result = make_case(source, two_routers=False)
    two_layout, two_result = make_case(source, two_routers=True)
    canvas = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
    draw_text(canvas, 25, 18, "WIFI TWIN | 2BHK NETWORK COMPARISON | RSSI DBM", scale=3)
    _line(canvas, 800, 50, 800, 850, (210, 214, 216), 1)
    draw_case(canvas, 20, "ONE ROUTER", one_layout, one_result, 695)
    draw_case(canvas, 820, "TWO ROUTERS", two_layout, two_result, 695)
    # Throughput scale bar (same 0..65 Mbps scale in both panels).
    for x in range(100, 1500):
        value = -85.0 + (x - 100) / 1400 * 60.0
        canvas[835:858, x] = rssi_color(np.asarray([[value]], dtype=np.float64))[0, 0]
    draw_text(canvas, 40, 864, "-85 DBM", scale=2)
    draw_text(canvas, 1330, 864, "-25 DBM", scale=2)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    image_path = OUT_DIR / "2bhk_one_vs_two.png"
    image_path.write_bytes(_png_bytes(canvas))

    payload = {
        "scenario": "2BHK one router vs two routers",
        "cell_size_m": 0.25,
        "comparison_assumptions": {
            "both_cases_use_2_4_ghz": True,
            "one_router_channel": 1,
            "two_router_channels": [1, 6],
            "transmit_power_and_antenna_gain": "inherited from the preset router records",
            "rssi_scale_dbm": [-85, -25],
        },
        "one_router": one_result.summary.to_dict(),
        "two_routers": two_result.summary.to_dict(),
        "png": "examples/network_comparison/2bhk_one_vs_two.png",
    }
    metrics_path = ROOT / "benchmarks" / "network_comparison_2bhk.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    report = [
        "# 2BHK one-router vs two-router network comparison",
        "",
        "Generated by `python tools/render_network_comparison.py` from the current core model.",
        "Both cases use 2.4 GHz and a 0.25 m grid; the two-router case uses channels 1 and 6. The image colour map shows strongest-server RSSI on a fixed -85..-25 dBm scale.",
        "Metrics are model outputs under assumption-tagged material coefficients, not field measurements.",
        "",
        "| Metric | One router | Two routers |",
        "|---|---:|---:|",
    ]
    metric_keys = [
        ("Coverage", "coverage_percentage", "%"),
        ("Dead area", "dead_area_m2", "m²"),
        ("5th-percentile throughput", "p5_throughput_mbps", "Mbps"),
        ("Median throughput", "median_throughput_mbps", "Mbps"),
        ("Median SINR proxy", "median_sinr_db", "dB"),
        ("Roaming overlap", "roaming_overlap_percentage", "%"),
        ("WiFi health score", "health_score", "/100"),
    ]
    for label, key, unit in metric_keys:
        report.append(f"| {label} | {payload['one_router'][key]:.2f} {unit} | {payload['two_routers'][key]:.2f} {unit} |")
    report.extend(["", "**Caveat:** SINR is an interference proxy, not a CSMA/CA airtime/contention simulator. Throughput is a model estimate.", ""])
    (ROOT / "NETWORK_COMPARISON.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {image_path.relative_to(ROOT)} ({WIDTH}x{HEIGHT})")
    print(f"Wrote {metrics_path.relative_to(ROOT)}")
    print(f"One router: {json.dumps(payload['one_router'], sort_keys=True)}")
    print(f"Two routers: {json.dumps(payload['two_routers'], sort_keys=True)}")


if __name__ == "__main__":
    main()
