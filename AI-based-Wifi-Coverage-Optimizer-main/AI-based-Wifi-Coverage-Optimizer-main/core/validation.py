"""Standard-library-only validation for wifi_twin layout JSON schema v1.

The JSON Schema lives at the repository root. This module implements the v1
constraints needed by the API and unit tests without adding a schema package to
the core runtime. It also checks cross-field rules JSON Schema cannot express,
such as whether an opening fits along its wall segment.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MATERIALS_PATH = ROOT / "materials.json"
SCHEMA_PATH = ROOT / "layout.schema.json"

BAND_24_CHANNELS = set(range(1, 15))
BAND_5_CHANNELS = {
    36, 40, 44, 48, 52, 56, 60, 64, 100, 104, 108, 112, 116, 120, 124,
    128, 132, 136, 140, 144, 149, 153, 157, 161, 165,
}
OPENING_KINDS = {"doorway", "closed_door", "window"}
MATERIAL_NAMES = {
    "drywall", "brick", "concrete_rcc", "glass", "wood", "metal_door"
}


def load_material_library() -> dict[str, Any]:
    """Load the editable material library bundled with the repository."""
    with MATERIALS_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_keys(value: dict[str, Any], allowed: set[str], required: set[str], path: str, errors: list[str]) -> None:
    for key in sorted(required - value.keys()):
        errors.append(f"{path}: missing required property '{key}'")
    for key in sorted(value.keys() - allowed):
        errors.append(f"{path}: unexpected property '{key}'")


def _point(value: Any, path: str, errors: list[str]) -> tuple[float, float] | None:
    if not isinstance(value, dict):
        errors.append(f"{path}: expected an object with numeric x and y")
        return None
    _check_keys(value, {"x", "y"}, {"x", "y"}, path, errors)
    x, y = value.get("x"), value.get("y")
    if not _is_number(x):
        errors.append(f"{path}.x: expected a finite number")
    if not _is_number(y):
        errors.append(f"{path}.y: expected a finite number")
    if _is_number(x) and _is_number(y):
        return float(x), float(y)
    return None


def validate_layout(layout: Any) -> list[str]:
    """Return validation errors; an empty list means the layout is valid.

    Validates the documented v1 schema plus semantic constraints for unique IDs,
    finite values, non-zero wall lengths, opening bounds, known materials, and
    band-specific channels. This function intentionally imports no NumPy/SciPy.
    """
    errors: list[str] = []
    if not isinstance(layout, dict):
        return ["$: expected a JSON object"]

    _check_keys(
        layout,
        {"schema_version", "units", "layout_id", "name", "walls", "routers", "room_labels", "background_image", "metadata"},
        {"schema_version", "units", "walls", "routers"},
        "$",
        errors,
    )
    version = layout.get("schema_version")
    if not isinstance(version, int) or isinstance(version, bool) or version != 1:
        errors.append("$.schema_version: expected integer 1")
    if layout.get("units") != "m":
        errors.append("$.units: expected 'm'")
    for field in ("layout_id", "name"):
        if field in layout and (not isinstance(layout[field], str) or not layout[field].strip()):
            errors.append(f"$.{field}: expected a non-empty string")
    if "metadata" in layout and not isinstance(layout["metadata"], dict):
        errors.append("$.metadata: expected an object")

    if not isinstance(layout.get("walls"), list):
        errors.append("$.walls: expected an array")
        walls: list[Any] = []
    else:
        walls = layout["walls"]
        if not walls:
            errors.append("$.walls: expected at least one wall")

    wall_ids: set[str] = set()
    for index, wall in enumerate(walls):
        path = f"$.walls[{index}]"
        if not isinstance(wall, dict):
            errors.append(f"{path}: expected an object")
            continue
        _check_keys(wall, {"id", "start", "end", "thickness_m", "material", "openings"}, {"id", "start", "end", "thickness_m", "material"}, path, errors)
        wall_id = wall.get("id")
        if not isinstance(wall_id, str) or not wall_id.strip():
            errors.append(f"{path}.id: expected a non-empty string")
        elif wall_id in wall_ids:
            errors.append(f"{path}.id: duplicate wall id '{wall_id}'")
        else:
            wall_ids.add(wall_id)

        start = _point(wall.get("start"), f"{path}.start", errors)
        end = _point(wall.get("end"), f"{path}.end", errors)
        wall_length: float | None = None
        if start is not None and end is not None:
            wall_length = math.hypot(end[0] - start[0], end[1] - start[1])
            if wall_length <= 1e-9:
                errors.append(f"{path}: start and end must be different points")

        thickness = wall.get("thickness_m")
        if not _is_number(thickness) or thickness <= 0:
            errors.append(f"{path}.thickness_m: expected a finite number greater than 0")
        material = wall.get("material")
        if not isinstance(material, str) or material not in MATERIAL_NAMES:
            errors.append(f"{path}.material: unknown material {material!r}")

        if "openings" in wall:
            openings = wall["openings"]
            if not isinstance(openings, list):
                errors.append(f"{path}.openings: expected an array")
                continue
            opening_intervals: list[tuple[float, float, int]] = []
            for open_index, opening in enumerate(openings):
                open_path = f"{path}.openings[{open_index}]"
                if not isinstance(opening, dict):
                    errors.append(f"{open_path}: expected an object")
                    continue
                _check_keys(opening, {"kind", "offset_m", "width_m", "material"}, {"kind", "offset_m", "width_m"}, open_path, errors)
                kind = opening.get("kind")
                if not isinstance(kind, str) or kind not in OPENING_KINDS:
                    errors.append(f"{open_path}.kind: expected one of {sorted(OPENING_KINDS)}")
                offset = opening.get("offset_m")
                width = opening.get("width_m")
                if not _is_number(offset) or offset < 0:
                    errors.append(f"{open_path}.offset_m: expected a finite number greater than or equal to 0")
                if not _is_number(width) or width <= 0:
                    errors.append(f"{open_path}.width_m: expected a finite number greater than 0")
                if wall_length is not None and _is_number(offset) and _is_number(width):
                    if offset + width > wall_length + 1e-9:
                        errors.append(f"{open_path}: offset_m + width_m exceeds wall length ({wall_length:.6g} m)")
                if _is_number(offset) and _is_number(width) and offset >= 0 and width > 0:
                    opening_intervals.append((float(offset), float(offset + width), open_index))
                if "material" in opening:
                    if not isinstance(opening["material"], str) or opening["material"] not in MATERIAL_NAMES:
                        errors.append(f"{open_path}.material: unknown material {opening['material']!r}")
                    if kind == "doorway":
                        errors.append(f"{open_path}.material: doorway cannot have a material override")
            opening_intervals.sort()
            for previous, current in zip(opening_intervals, opening_intervals[1:]):
                if current[0] < previous[1] - 1e-9:
                    errors.append(f"{path}.openings[{current[2]}]: opening overlaps opening [{previous[2]}]")

    if not isinstance(layout.get("routers"), list):
        errors.append("$.routers: expected an array")
        routers: list[Any] = []
    else:
        routers = layout["routers"]
        if not routers:
            errors.append("$.routers: expected at least one router")

    router_ids: set[str] = set()
    for index, router in enumerate(routers):
        path = f"$.routers[{index}]"
        if not isinstance(router, dict):
            errors.append(f"{path}: expected an object")
            continue
        required = {"id", "x", "y", "tx_power_dbm", "band_ghz", "channel", "antenna_gain_dbi"}
        _check_keys(router, required, required, path, errors)
        router_id = router.get("id")
        if not isinstance(router_id, str) or not router_id.strip():
            errors.append(f"{path}.id: expected a non-empty string")
        elif router_id in router_ids:
            errors.append(f"{path}.id: duplicate router id '{router_id}'")
        else:
            router_ids.add(router_id)
        for field in ("x", "y", "tx_power_dbm", "antenna_gain_dbi"):
            if not _is_number(router.get(field)):
                errors.append(f"{path}.{field}: expected a finite number")
        tx_power = router.get("tx_power_dbm")
        if _is_number(tx_power) and not -10.0 <= tx_power <= 30.0:
            errors.append(f"{path}.tx_power_dbm: expected a value between -10 and 30 dBm for this simulator")
        antenna_gain = router.get("antenna_gain_dbi")
        if _is_number(antenna_gain) and not -5.0 <= antenna_gain <= 20.0:
            errors.append(f"{path}.antenna_gain_dbi: expected a value between -5 and 20 dBi for this simulator")
        band = router.get("band_ghz")
        channel = router.get("channel")
        if band not in (2.4, 5) or isinstance(band, bool):
            errors.append(f"{path}.band_ghz: expected 2.4 or 5")
        if not isinstance(channel, int) or isinstance(channel, bool):
            errors.append(f"{path}.channel: expected an integer")
        elif band == 2.4 and channel not in BAND_24_CHANNELS:
            errors.append(f"{path}.channel: channel {channel} is not in the v1 2.4 GHz channel set")
        elif band == 5 and channel not in BAND_5_CHANNELS:
            errors.append(f"{path}.channel: channel {channel} is not in the v1 5 GHz channel set")

    if "room_labels" in layout:
        labels = layout["room_labels"]
        if not isinstance(labels, list):
            errors.append("$.room_labels: expected an array")
        else:
            for index, label in enumerate(labels):
                path = f"$.room_labels[{index}]"
                if not isinstance(label, dict):
                    errors.append(f"{path}: expected an object")
                    continue
                _check_keys(label, {"label", "x", "y"}, {"label", "x", "y"}, path, errors)
                if not isinstance(label.get("label"), str) or not label.get("label", "").strip():
                    errors.append(f"{path}.label: expected a non-empty string")
                for field in ("x", "y"):
                    if not _is_number(label.get(field)):
                        errors.append(f"{path}.{field}: expected a finite number")

    if "background_image" in layout:
        image = layout["background_image"]
        path = "$.background_image"
        if not isinstance(image, dict):
            errors.append(f"{path}: expected an object")
        else:
            _check_keys(image, {"path", "scale"}, {"path", "scale"}, path, errors)
            if not isinstance(image.get("path"), str) or not image.get("path", "").strip():
                errors.append(f"{path}.path: expected a non-empty string")
            scale = image.get("scale")
            if not isinstance(scale, dict):
                errors.append(f"{path}.scale: expected an object")
            else:
                _check_keys(scale, {"pixel_start", "pixel_end", "distance_m"}, {"pixel_start", "pixel_end", "distance_m"}, f"{path}.scale", errors)
                for field in ("pixel_start", "pixel_end"):
                    value = scale.get(field)
                    if not isinstance(value, list) or len(value) != 2 or not all(_is_number(n) for n in value):
                        errors.append(f"{path}.scale.{field}: expected a two-number pixel coordinate")
                distance = scale.get("distance_m")
                if not _is_number(distance) or distance <= 0:
                    errors.append(f"{path}.scale.distance_m: expected a finite number greater than 0")
                a, b = scale.get("pixel_start"), scale.get("pixel_end")
                if isinstance(a, list) and isinstance(b, list) and len(a) == len(b) == 2 and all(_is_number(n) for n in a + b):
                    if math.hypot(b[0] - a[0], b[1] - a[1]) <= 0:
                        errors.append(f"{path}.scale: pixel_start and pixel_end must differ")

    return errors
