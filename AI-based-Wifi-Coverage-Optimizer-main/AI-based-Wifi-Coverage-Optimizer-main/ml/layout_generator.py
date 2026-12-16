"""Seeded procedural floor-plan generator for wifi_twin.

Coordinates and thicknesses are metres. The generated geometry is deliberately
synthetic: it captures common room-subdivision patterns, not building-code or
survey-grade floor plans. See ``ml/DATASET.md`` for sampling ranges and limits.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from core.layout import Layout

MATERIAL_NAMES = ("drywall", "brick", "concrete_rcc", "glass", "wood", "metal_door")
BANDS_GHZ = (2.4, 5.0)
CHANNELS_24 = (1, 6, 11)
CHANNELS_5 = (36, 40, 44, 48, 149, 153, 157, 161)


@dataclass(frozen=True, slots=True)
class RoomRect:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(frozen=True, slots=True)
class Partition:
    start: tuple[float, float]
    end: tuple[float, float]
    axis: str


def _point(x: float, y: float) -> dict[str, float]:
    return {"x": round(float(x), 4), "y": round(float(y), 4)}


def _wall(wall_id: str, start: tuple[float, float], end: tuple[float, float],
          thickness_m: float, material: str, openings: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": wall_id,
        "start": _point(*start),
        "end": _point(*end),
        "thickness_m": round(float(thickness_m), 4),
        "material": material,
    }
    if openings:
        result["openings"] = openings
    return result


def _material(rng: np.random.Generator, weights: tuple[float, ...]) -> str:
    names = ("drywall", "brick", "concrete_rcc", "wood")
    return str(rng.choice(names, p=np.asarray(weights, dtype=float)))


def _opening_on_segment(rng: np.random.Generator, length: float, *, outer: bool,
                        force_doorway: bool = False) -> dict[str, Any] | None:
    if length < 2.0:
        return None
    width = float(rng.uniform(0.78, 0.98) if outer else rng.uniform(0.72, 0.98))
    lower = min(0.55, max(0.2, (length - width) * 0.35))
    upper = max(lower, length - width - 0.35)
    offset = float(rng.uniform(lower, upper)) if upper > lower else (length - width) / 2
    kind = "doorway" if force_doorway or rng.random() >= 0.15 else "closed_door"
    opening: dict[str, Any] = {
        "kind": kind,
        "offset_m": round(offset, 4),
        "width_m": round(width, 4),
    }
    if kind == "closed_door":
        opening["material"] = str(rng.choice(("wood", "metal_door"), p=(0.78, 0.22)))
    return opening


def _recursive_subdivide(rect: RoomRect, budget: int, depth: int,
                         rng: np.random.Generator, min_room_side_m: float,
                         rooms: list[RoomRect], cuts: list[Partition]) -> None:
    """Recursively split a rectangular room into smaller leaves."""
    if budget <= 0 or depth >= 4:
        rooms.append(rect)
        return

    axes: list[str] = []
    if rect.width >= 2 * min_room_side_m + 0.4:
        axes.append("vertical")
    if rect.height >= 2 * min_room_side_m + 0.4:
        axes.append("horizontal")
    if not axes or (depth > 0 and rng.random() < 0.18):
        rooms.append(rect)
        return

    if len(axes) == 2:
        # Prefer cutting the longer dimension, but retain variety.
        long_axis = "vertical" if rect.width >= rect.height else "horizontal"
        axis = long_axis if rng.random() < 0.72 else ("horizontal" if long_axis == "vertical" else "vertical")
    else:
        axis = axes[0]

    if axis == "vertical":
        split_x = float(rng.uniform(rect.x0 + min_room_side_m, rect.x1 - min_room_side_m))
        left = RoomRect(rect.x0, rect.y0, split_x, rect.y1)
        right = RoomRect(split_x, rect.y0, rect.x1, rect.y1)
        cuts.append(Partition((split_x, rect.y0), (split_x, rect.y1), axis))
    else:
        split_y = float(rng.uniform(rect.y0 + min_room_side_m, rect.y1 - min_room_side_m))
        left = RoomRect(rect.x0, rect.y0, rect.x1, split_y)
        right = RoomRect(rect.x0, split_y, rect.x1, rect.y1)
        cuts.append(Partition((rect.x0, split_y), (rect.x1, split_y), axis))

    left_budget = (budget - 1) // 2
    right_budget = budget - 1 - left_budget
    _recursive_subdivide(left, left_budget, depth + 1, rng, min_room_side_m, rooms, cuts)
    _recursive_subdivide(right, right_budget, depth + 1, rng, min_room_side_m, rooms, cuts)


def generate_layout(seed: int, *, layout_id: str | None = None,
                    diagonal_probability: float = 0.10) -> Layout:
    """Generate one reproducible layout with exactly one randomly placed router.

    Typical outer dimensions are 8--20 m by 7--18 m. External walls are
    0.18--0.30 m, ordinary interior walls 0.07--0.15 m, and heavier interior
    partitions 0.15--0.22 m. Around ``diagonal_probability`` of interior
    partitions are skewed by up to 0.35 m at one endpoint.
    """
    if not 0.0 <= diagonal_probability <= 1.0:
        raise ValueError("diagonal_probability must be between 0 and 1")
    rng = np.random.default_rng(int(seed))
    width = float(rng.uniform(8.0, 20.0))
    height = float(rng.uniform(7.0, 18.0))
    root = RoomRect(0.0, 0.0, width, height)
    target_rooms = int(rng.integers(2, 9))
    rooms: list[RoomRect] = []
    cuts: list[Partition] = []
    _recursive_subdivide(root, target_rooms - 1, 0, rng, 2.6, rooms, cuts)

    walls: list[dict[str, Any]] = []
    sides = [
        ("south", (0.0, 0.0), (width, 0.0), width),
        ("east", (width, 0.0), (width, height), height),
        ("north", (width, height), (0.0, height), width),
        ("west", (0.0, height), (0.0, 0.0), height),
    ]
    entry_side = int(rng.integers(0, 4))
    for side_index, (name, start, end, length) in enumerate(sides):
        material = str(rng.choice(("brick", "concrete_rcc", "drywall"), p=(0.64, 0.31, 0.05)))
        thickness = float(rng.uniform(0.18, 0.30))
        openings: list[dict[str, Any]] = []
        if side_index == entry_side:
            opening = _opening_on_segment(rng, length, outer=True, force_doorway=True)
            if opening:
                openings.append(opening)
        elif rng.random() < 0.34 and length >= 3.0:
            window_width = float(rng.uniform(0.85, min(1.65, length - 1.1)))
            window_offset = float(rng.uniform(0.45, max(0.46, length - window_width - 0.45)))
            openings.append({"kind": "window", "offset_m": round(window_offset, 4),
                             "width_m": round(window_width, 4), "material": "glass"})
        walls.append(_wall(f"outer-{name}", start, end, thickness, material, openings))

    diagonal_ids: list[str] = []
    internal_ids: list[str] = []
    for index, partition in enumerate(cuts):
        start = partition.start
        end = partition.end
        wall_id = f"partition-{index + 1:02d}"
        if rng.random() < diagonal_probability:
            jitter = float(rng.uniform(-0.35, 0.35))
            if partition.axis == "vertical":
                end = (end[0] + jitter, end[1])
            else:
                end = (end[0], end[1] + jitter)
            diagonal_ids.append(wall_id)
        length = float(np.hypot(end[0] - start[0], end[1] - start[1]))
        material = _material(rng, (0.56, 0.27, 0.05, 0.12))
        if rng.random() < 0.12:
            thickness = float(rng.uniform(0.15, 0.22))
            material = str(rng.choice(("brick", "concrete_rcc"), p=(0.72, 0.28)))
        else:
            thickness = float(rng.uniform(0.07, 0.15))
        opening = _opening_on_segment(rng, length, outer=False)
        walls.append(_wall(wall_id, start, end, thickness, material, [opening] if opening else None))
        internal_ids.append(wall_id)

    # Place the single router safely inside one sampled leaf room rather than on a partition.
    room = rooms[int(rng.integers(0, len(rooms)))]
    inset = 0.48
    rx = float(rng.uniform(room.x0 + inset, room.x1 - inset))
    ry = float(rng.uniform(room.y0 + inset, room.y1 - inset))
    band = float(rng.choice(BANDS_GHZ))
    channel = int(rng.choice(CHANNELS_24 if band == 2.4 else CHANNELS_5))
    router = {
        "id": "router-0",
        "x": round(rx, 4), "y": round(ry, 4),
        "tx_power_dbm": round(float(rng.uniform(14.0, 22.0)), 2),
        "band_ghz": band,
        "channel": channel,
        "antenna_gain_dbi": round(float(rng.uniform(1.0, 4.0)), 2),
    }
    identifier = layout_id or f"generated-{int(seed):010d}"
    payload = {
        "schema_version": 1,
        "units": "m",
        "layout_id": identifier,
        "name": f"Procedural layout {identifier}",
        "walls": walls,
        "routers": [router],
        "metadata": {
            "generator": "wifi_twin.ml.layout_generator",
            "generator_version": 1,
            "seed": int(seed),
            "procedural": True,
            "width_m": round(width, 4),
            "height_m": round(height, 4),
            "room_count": len(rooms),
            "internal_wall_count": len(internal_ids),
            "diagonal_internal_wall_count": len(diagonal_ids),
            "diagonal_probability": float(diagonal_probability),
        },
    }
    return Layout.from_dict(payload, validate=True)


def generate_layout_dict(seed: int, **kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper returning a JSON-ready v1 layout dictionary."""
    return generate_layout(seed, **kwargs).to_dict()
