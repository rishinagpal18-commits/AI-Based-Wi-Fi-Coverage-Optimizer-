"""Grid rasterization for walls and router placement.

``wall_loss_db`` stores the full per-crossing loss on every cell touched by a
wall piece. It is a barrier lookup layer, not an image whose pixels should be
summed. Use ``trace_wall_loss_db`` for exact path loss: each crossed wall piece
is charged exactly once, using loss[dB/cm] * thickness[cm]. This construction
preserves sub-cell and diagonal barriers at any grid resolution.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .layout import Layout, Point, WallPiece, point_in_polygon, segment_intersection, wall_pieces
from .validation import MATERIALS_PATH


@dataclass(frozen=True, slots=True)
class RasterizedLayout:
    origin_x_m: float
    origin_y_m: float
    cell_size_m: float
    band_ghz: float
    wall_loss_db: np.ndarray
    wall_mask: np.ndarray
    wall_coverage: np.ndarray
    router_valid_mask: np.ndarray
    wall_piece_ids: np.ndarray
    pieces: tuple[WallPiece, ...]

    @property
    def rows(self) -> int:
        return int(self.wall_loss_db.shape[0])

    @property
    def cols(self) -> int:
        return int(self.wall_loss_db.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        return self.wall_loss_db.shape

    def cell_center(self, row: int, col: int) -> Point:
        return Point(self.origin_x_m + (col + 0.5) * self.cell_size_m,
                     self.origin_y_m + (row + 0.5) * self.cell_size_m)

    def world_to_cell(self, x: float, y: float) -> tuple[int, int] | None:
        col = math.floor((x - self.origin_x_m) / self.cell_size_m)
        row = math.floor((y - self.origin_y_m) / self.cell_size_m)
        if 0 <= row < self.rows and 0 <= col < self.cols:
            return int(row), int(col)
        return None

    def is_valid_router_position(self, x: float, y: float) -> bool:
        cell = self.world_to_cell(x, y)
        if cell is None or not self.router_valid_mask[cell]:
            return False
        point = Point(float(x), float(y))
        return not any(point_in_polygon(point, piece.polygon()) for piece in self.pieces)


def _band_key(band_ghz: float) -> str:
    return "2.4" if float(band_ghz) == 2.4 else "5"


def load_material_coefficients(path: str | Path = MATERIALS_PATH) -> dict[str, dict[str, float]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {name: {str(band): float(value) for band, value in entry["loss_db_per_cm"].items()}
            for name, entry in data["materials"].items()}


def _clip_polygon(poly: Sequence[Point], axis: int, bound: float, keep_greater: bool) -> list[Point]:
    if not poly:
        return []
    output: list[Point] = []
    def coord(p: Point) -> float:
        return p.x if axis == 0 else p.y
    previous = poly[-1]
    prev_value = coord(previous)
    prev_inside = prev_value >= bound if keep_greater else prev_value <= bound
    for current in poly:
        cur_value = coord(current)
        cur_inside = cur_value >= bound if keep_greater else cur_value <= bound
        if cur_inside != prev_inside:
            delta = cur_value - prev_value
            t = 0.0 if abs(delta) < 1e-15 else (bound - prev_value) / delta
            output.append(Point(previous.x + t * (current.x - previous.x), previous.y + t * (current.y - previous.y)))
        if cur_inside:
            output.append(current)
        previous, prev_value, prev_inside = current, cur_value, cur_inside
    return output


def _clip_cell(poly: Sequence[Point], xmin: float, ymin: float, xmax: float, ymax: float) -> list[Point]:
    result = list(poly)
    result = _clip_polygon(result, 0, xmin, True)
    result = _clip_polygon(result, 0, xmax, False)
    result = _clip_polygon(result, 1, ymin, True)
    result = _clip_polygon(result, 1, ymax, False)
    return result


def _area(poly: Sequence[Point]) -> float:
    if len(poly) < 3:
        return 0.0
    return abs(sum(poly[i].x * poly[(i + 1) % len(poly)].y - poly[(i + 1) % len(poly)].x * poly[i].y
                   for i in range(len(poly))) / 2.0)


def _bounds_for(layout: Layout, padding_m: float) -> tuple[float, float, float, float]:
    if not layout.walls and not layout.routers:
        raise ValueError("Cannot rasterize a layout with no walls or routers")
    xs = [p.x for wall in layout.walls for p in (wall.start, wall.end)] + [r.x for r in layout.routers]
    ys = [p.y for wall in layout.walls for p in (wall.start, wall.end)] + [r.y for r in layout.routers]
    return min(xs) - padding_m, min(ys) - padding_m, max(xs) + padding_m, max(ys) + padding_m


def rasterize_layout(layout: Layout, *, cell_size_m: float = 0.1,
                     band_ghz: float = 2.4,
                     bounds: tuple[float, float, float, float] | None = None,
                     padding_m: float = 0.25,
                     materials_path: str | Path = MATERIALS_PATH) -> RasterizedLayout:
    """Rasterize finite-thickness wall pieces and a router-validity mask.

    Raster coverage uses polygon/cell clipping, not cell-centre tests, so even a
    wall much thinner than a cell and an oblique wall mark every overlapped cell.
    Bounds are ``(min_x, min_y, max_x, max_y)`` in metres.
    """
    if not math.isfinite(cell_size_m) or cell_size_m <= 0:
        raise ValueError("cell_size_m must be a finite number greater than zero")
    if float(band_ghz) not in (2.4, 5.0):
        raise ValueError("band_ghz must be 2.4 or 5")
    if bounds is None:
        bounds = _bounds_for(layout, padding_m)
    xmin, ymin, xmax, ymax = map(float, bounds)
    if not all(math.isfinite(v) for v in bounds) or xmax <= xmin or ymax <= ymin:
        raise ValueError("bounds must be finite and have positive width and height")
    cols = max(1, int(math.ceil((xmax - xmin) / cell_size_m)))
    rows = max(1, int(math.ceil((ymax - ymin) / cell_size_m)))
    loss_map = np.zeros((rows, cols), dtype=np.float32)
    coverage = np.zeros((rows, cols), dtype=np.float32)
    piece_map = np.zeros((rows, cols), dtype=np.int32)
    router_valid = np.ones((rows, cols), dtype=bool)
    pieces = wall_pieces(layout)
    coeffs = load_material_coefficients(materials_path)
    cell_area = cell_size_m * cell_size_m

    for piece_index, piece in enumerate(pieces, start=1):
        polygon = piece.polygon()
        pxs, pys = [p.x for p in polygon], [p.y for p in polygon]
        c0 = max(0, int(math.floor((min(pxs) - xmin) / cell_size_m)))
        c1 = min(cols - 1, int(math.floor((max(pxs) - xmin) / cell_size_m)))
        r0 = max(0, int(math.floor((min(pys) - ymin) / cell_size_m)))
        r1 = min(rows - 1, int(math.floor((max(pys) - ymin) / cell_size_m)))
        total_loss = coeffs[piece.material][_band_key(band_ghz)] * piece.thickness_m * 100.0
        for row in range(r0, r1 + 1):
            cy0 = ymin + row * cell_size_m
            cy1 = cy0 + cell_size_m
            for col in range(c0, c1 + 1):
                cx0 = xmin + col * cell_size_m
                cx1 = cx0 + cell_size_m
                overlap_area = _area(_clip_cell(polygon, cx0, cy0, cx1, cy1))
                if overlap_area > max(1e-14, cell_area * 1e-12):
                    fraction = min(1.0, overlap_area / cell_area)
                    coverage[row, col] = min(1.0, coverage[row, col] + fraction)
                    loss_map[row, col] += total_loss
                    piece_map[row, col] = piece_index
        # Router placement rejects a point inside the actual wall strip, not merely in a wall pixel.
        for row in range(r0, r1 + 1):
            y = ymin + (row + 0.5) * cell_size_m
            for col in range(c0, c1 + 1):
                if not router_valid[row, col]:
                    continue
                x = xmin + (col + 0.5) * cell_size_m
                if point_in_polygon((x, y), polygon):
                    router_valid[row, col] = False
    wall_mask = coverage > 0
    return RasterizedLayout(xmin, ymin, cell_size_m, float(band_ghz), loss_map, wall_mask, coverage, router_valid, piece_map, pieces)


def trace_wall_loss_db(layout: Layout, start: Point | Sequence[float], end: Point | Sequence[float], *,
                       band_ghz: float = 2.4, materials_path: str | Path = MATERIALS_PATH) -> float:
    """Return exact material loss for wall pieces crossed by the segment.

    One crossing of a piece costs ``dB_per_cm * thickness_m * 100``. Open
    doorways are absent pieces; closed doors/windows use their replacement
    material and physical slab thickness. The result is grid-resolution free.
    """
    if float(band_ghz) not in (2.4, 5.0):
        raise ValueError("band_ghz must be 2.4 or 5")
    a = start if isinstance(start, Point) else Point(float(start[0]), float(start[1]))
    b = end if isinstance(end, Point) else Point(float(end[0]), float(end[1]))
    coefficients = load_material_coefficients(materials_path)
    total = 0.0
    for piece in wall_pieces(layout):
        # Centerline crossings give one penalty for a physical barrier regardless of
        # how many raster cells the finite-thickness strip occupies.
        crossing = segment_intersection(a, b, piece.start, piece.end)
        if crossing is None:
            continue
        total += coefficients[piece.material][_band_key(band_ghz)] * piece.thickness_m * 100.0
    return float(total)


def trace_rasterized_loss_db(raster: RasterizedLayout, start: Point | Sequence[float], end: Point | Sequence[float], *,
                             band_ghz: float = 2.4, materials_path: str | Path = MATERIALS_PATH) -> float:
    """Resolution-independent ray attenuation for a rasterized layout.

    The raster carries the same exact wall-piece geometry as the source layout;
    this helper uses those pieces to deduplicate pixel runs correctly. This avoids
    multiplying attenuation merely because a wall spans more raster cells.
    """
    # Build a minimal wall-only Layout to reuse the authoritative exact crossing routine.
    # Each piece is retained as a solid wall; all original wall material and thicknesses
    # are already represented in the raster's ordered piece collection.
    from .layout import Wall, Router
    seen: list[Wall] = []
    for i, piece in enumerate(raster.pieces):
        seen.append(Wall(piece.id, piece.start, piece.end, piece.thickness_m, piece.material, ()))
    dummy_router = Router("trace-dummy", 0, 0, 0, band_ghz, 1 if band_ghz == 2.4 else 36, 0)
    trace_layout = Layout(1, "m", tuple(seen), (dummy_router,))
    return trace_wall_loss_db(trace_layout, start, end, band_ghz=band_ghz, materials_path=materials_path)
