"""Render PNG QA previews for every built-in layout without Pillow/matplotlib."""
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
from core.presets import PRESET_NAMES, build_preset, PRESET_DIR

OUT_DIR = ROOT / "examples" / "preset_checks"
WIDTH, HEIGHT, MARGIN = 800, 600, 34


def _line(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], radius: int) -> None:
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    err = dx - dy
    while True:
        xa, xb = max(0, x0 - radius), min(canvas.shape[1], x0 + radius + 1)
        ya, yb = max(0, y0 - radius), min(canvas.shape[0], y0 + radius + 1)
        if xa < xb and ya < yb:
            yy, xx = np.ogrid[ya:yb, xa:xb]
            disk = (xx - x0) ** 2 + (yy - y0) ** 2 <= radius * radius + 1
            tile = canvas[ya:yb, xa:xb]
            tile[disk] = color
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy; x0 += sx
        if e2 < dx:
            err += dx; y0 += sy


def _circle(canvas: np.ndarray, cx: int, cy: int, radius: int, color: tuple[int, int, int]) -> None:
    yy, xx = np.ogrid[:canvas.shape[0], :canvas.shape[1]]
    disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
    canvas[disk] = color


def _png_bytes(image: np.ndarray) -> bytes:
    height, width, channels = image.shape
    if channels != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an uint8 RGB image")
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw, level=9)) + chunk(b"IEND", b""))


def render(layout: Layout, path: Path) -> None:
    canvas = np.full((HEIGHT, WIDTH, 3), (250, 250, 247), dtype=np.uint8)
    xs = [coord for wall in layout.walls for coord in (wall.start.x, wall.end.x)] + [r.x for r in layout.routers]
    ys = [coord for wall in layout.walls for coord in (wall.start.y, wall.end.y)] + [r.y for r in layout.routers]
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    pad = 0.45
    xmin -= pad; xmax += pad; ymin -= pad; ymax += pad
    scale = min((WIDTH - 2 * MARGIN) / max(xmax - xmin, 1e-9), (HEIGHT - 2 * MARGIN) / max(ymax - ymin, 1e-9))
    ox = (WIDTH - (xmax - xmin) * scale) / 2
    oy = (HEIGHT - (ymax - ymin) * scale) / 2

    def pixel(x: float, y: float) -> tuple[int, int]:
        return int(round(ox + (x - xmin) * scale)), int(round(HEIGHT - oy - (y - ymin) * scale))

    # Light metre grid as a visual scale check.
    gx = math.ceil(xmin)
    while gx <= xmax:
        px, _ = pixel(gx, ymin)
        if 0 <= px < WIDTH:
            canvas[:, max(0, px - 1):min(WIDTH, px + 1)] = (239, 239, 235)
        gx += 1
    gy = math.ceil(ymin)
    while gy <= ymax:
        _, py = pixel(xmin, gy)
        if 0 <= py < HEIGHT:
            canvas[max(0, py - 1):min(HEIGHT, py + 1), :] = (239, 239, 235)
        gy += 1

    for piece in wall_pieces(layout):
        color = (55, 62, 69)
        if piece.kind == "window":
            color = (47, 139, 196)
        elif piece.kind == "closed_door":
            color = (161, 105, 65) if piece.material == "wood" else (109, 114, 120)
        x0, y0 = pixel(piece.start.x, piece.start.y)
        x1, y1 = pixel(piece.end.x, piece.end.y)
        radius = max(1, int(round(piece.thickness_m * scale / 2)))
        _line(canvas, x0, y0, x1, y1, color, radius)
    for i, router in enumerate(layout.routers):
        cx, cy = pixel(router.x, router.y)
        _circle(canvas, cx, cy, 8, (14, 165, 132) if i % 2 == 0 else (231, 111, 81))
        _circle(canvas, cx, cy, 3, (255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes(canvas))


def main() -> None:
    PRESET_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in PRESET_NAMES:
        json_path = PRESET_DIR / f"{name}.json"
        layout = build_preset(name)
        layout.to_json(json_path)
        png_path = OUT_DIR / f"{name}.png"
        render(layout, png_path)
        print(f"{name}: {json_path.relative_to(ROOT)} -> {png_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
