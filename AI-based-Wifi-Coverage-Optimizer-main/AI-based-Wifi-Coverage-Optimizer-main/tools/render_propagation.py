"""Render strongest-router RSSI heatmaps for all built-in floor-plan presets.

Uses NumPy and Python's zlib/struct PNG writer; no Matplotlib/Pillow dependency.
"""
from __future__ import annotations

import math
from pathlib import Path
import struct
import sys
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.layout import Layout, wall_pieces
from core.presets import PRESET_NAMES, build_preset
from core.propagation import predict_multi_router

OUT_DIR = ROOT / "examples" / "propagation_heatmaps"
WIDTH, HEIGHT = 900, 640
RSSI_MIN, RSSI_MAX = -80.0, -20.0


def _png_bytes(image: np.ndarray) -> bytes:
    height, width, channels = image.shape
    if channels != 3 or image.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB image")
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw, level=6)) + chunk(b"IEND", b""))


def _heat_color(values: np.ndarray) -> np.ndarray:
    """Blue -> cyan -> green -> yellow -> red ramp, clipped to fixed dBm range."""
    stops = np.array([
        [35, 40, 150], [30, 120, 220], [30, 190, 190],
        [75, 190, 90], [230, 210, 50], [225, 75, 45],
    ], dtype=np.float64)
    scaled = np.clip((values - RSSI_MIN) / (RSSI_MAX - RSSI_MIN), 0.0, 1.0) * (len(stops) - 1)
    low = np.floor(scaled).astype(int)
    high = np.minimum(low + 1, len(stops) - 1)
    fraction = (scaled - low)[..., None]
    return np.clip(stops[low] * (1.0 - fraction) + stops[high] * fraction, 0, 255).astype(np.uint8)


def _line(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int,
          color: tuple[int, int, int], radius: int = 1) -> None:
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    err = dx - dy
    while True:
        xa, xb = max(0, x0 - radius), min(canvas.shape[1], x0 + radius + 1)
        ya, yb = max(0, y0 - radius), min(canvas.shape[0], y0 + radius + 1)
        if xa < xb and ya < yb:
            yy, xx = np.ogrid[ya:yb, xa:xb]
            mask = (xx - x0) ** 2 + (yy - y0) ** 2 <= radius * radius + 1
            canvas[ya:yb, xa:xb][mask] = color
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def _circle(canvas: np.ndarray, cx: int, cy: int, radius: int, color: tuple[int, int, int]) -> None:
    yy, xx = np.ogrid[:canvas.shape[0], :canvas.shape[1]]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
    canvas[mask] = color


def render(layout: Layout, path: Path, *, cell_size_m: float = 0.25) -> tuple[int, int]:
    model = predict_multi_router(layout, cell_size_m=cell_size_m)
    values = model.strongest_rssi_dbm
    rows, cols = values.shape
    canvas = np.full((HEIGHT, WIDTH, 3), (248, 249, 247), dtype=np.uint8)
    left, top, right, bottom = 28, 20, WIDTH - 28, HEIGHT - 76
    avail_w, avail_h = right - left, bottom - top
    scale = min(avail_w / cols, avail_h / rows)
    plot_w, plot_h = max(1, int(cols * scale)), max(1, int(rows * scale))
    x0, y0 = left + (avail_w - plot_w) // 2, top + (avail_h - plot_h) // 2
    x_index = np.minimum(cols - 1, np.floor(np.arange(plot_w) * cols / plot_w).astype(int))
    y_index = np.minimum(rows - 1, np.floor(np.arange(plot_h) * rows / plot_h).astype(int))
    sampled = np.flipud(values[np.ix_(y_index, x_index)])
    canvas[y0:y0 + plot_h, x0:x0 + plot_w] = _heat_color(sampled)

    xs = [p.x for w in layout.walls for p in (w.start, w.end)] + [r.x for r in layout.routers]
    ys = [p.y for w in layout.walls for p in (w.start, w.end)] + [r.y for r in layout.routers]
    xmin = model.origin_x_m
    ymin = model.origin_y_m
    xmax = xmin + cols * cell_size_m
    ymax = ymin + rows * cell_size_m
    map_scale = min(plot_w / max(xmax - xmin, 1e-9), plot_h / max(ymax - ymin, 1e-9))
    actual_w, actual_h = (xmax - xmin) * map_scale, (ymax - ymin) * map_scale
    plot_x = x0 + (plot_w - actual_w) / 2
    plot_y = y0 + (plot_h - actual_h) / 2

    def pixel(x: float, y: float) -> tuple[int, int]:
        return int(round(plot_x + (x - xmin) * map_scale)), int(round(plot_y + actual_h - (y - ymin) * map_scale))

    for piece in wall_pieces(layout):
        color = (30, 33, 38)
        if piece.kind == "window":
            color = (80, 205, 245)
        elif piece.kind == "closed_door":
            color = (245, 245, 245)
        p0 = pixel(piece.start.x, piece.start.y)
        p1 = pixel(piece.end.x, piece.end.y)
        _line(canvas, p0[0], p0[1], p1[0], p1[1], color,
              max(1, int(round(piece.thickness_m * map_scale / 2))))
    router_colors = [(255, 255, 255), (20, 20, 20), (255, 100, 70), (245, 245, 0)]
    for i, item in enumerate(layout.routers):
        cx, cy = pixel(item.x, item.y)
        _circle(canvas, cx, cy, 7, router_colors[i % len(router_colors)])
        _circle(canvas, cx, cy, 3, (10, 10, 10))

    # Fixed color strip for consistent cross-preset visual comparisons.
    legend_left, legend_top, legend_width, legend_height = 180, HEIGHT - 43, WIDTH - 360, 16
    legend_values = np.linspace(RSSI_MIN, RSSI_MAX, legend_width, dtype=np.float64)[None, :]
    canvas[legend_top:legend_top + legend_height, legend_left:legend_left + legend_width] = _heat_color(
        np.repeat(legend_values, legend_height, axis=0))
    # Tick marks at the ends and midpoint; exact tick labels are in HEATMAPS.md.
    for xx in (legend_left, legend_left + legend_width // 2, legend_left + legend_width - 1):
        _line(canvas, xx, legend_top - 3, xx, legend_top + legend_height + 3, (25, 25, 25), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes(canvas))
    return rows, cols


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in PRESET_NAMES:
        json_path = ROOT / "examples" / "presets" / f"{name}.json"
        layout = Layout.from_json(json_path) if json_path.exists() else build_preset(name)
        rows, cols = render(layout, OUT_DIR / f"{name}.png", cell_size_m=0.25)
        print(f"{name}: {rows} rows x {cols} columns -> examples/propagation_heatmaps/{name}.png")


if __name__ == "__main__":
    main()
