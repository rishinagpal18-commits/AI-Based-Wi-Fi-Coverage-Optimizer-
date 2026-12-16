"""Built-in representative floor plans for smoke checks and demos."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .layout import Layout, Point, Wall, Opening, Router

ROOT = Path(__file__).resolve().parents[1]
PRESET_DIR = ROOT / "examples" / "presets"
PRESET_NAMES = ("1bhk", "2bhk", "3bhk", "studio", "office_floor", "hostel_corridor")


def _opening(kind: str, offset: float, width: float, material: str | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"kind": kind, "offset_m": offset, "width_m": width}
    if material is not None:
        d["material"] = material
    return d


def _wall(wid: str, a: tuple[float, float], b: tuple[float, float], *, ext: bool = False,
          material: str | None = None, openings: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"id": wid, "start": {"x": a[0], "y": a[1]}, "end": {"x": b[0], "y": b[1]},
            "thickness_m": 0.20 if ext else 0.12, "material": material or ("brick" if ext else "drywall"),
            **({"openings": openings} if openings else {})}


def _outer(width: float, height: float, *, door_x: float = 1.0,
           windows: bool = True) -> list[dict[str, Any]]:
    walls = [
        _wall("outer-south", (0, 0), (width, 0), ext=True,
              openings=[_opening("closed_door", door_x, 0.9, "wood")]),
        _wall("outer-east", (width, 0), (width, height), ext=True,
              openings=[_opening("window", height * 0.35, 1.4)] if windows else None),
        _wall("outer-north", (width, height), (0, height), ext=True,
              openings=[_opening("window", width * 0.45, 1.6)] if windows else None),
        _wall("outer-west", (0, height), (0, 0), ext=True),
    ]
    return walls


def _router(rid: str, x: float, y: float, *, band: float = 5, channel: int = 36) -> dict[str, Any]:
    return {"id": rid, "x": x, "y": y, "tx_power_dbm": 18, "band_ghz": band, "channel": channel, "antenna_gain_dbi": 3}


def _layout(layout_id: str, name: str, walls: list[dict[str, Any]], routers: list[dict[str, Any]], notes: str) -> Layout:
    raw = {"schema_version": 1, "units": "m", "layout_id": layout_id, "name": name, "walls": walls,
           "routers": routers, "metadata": {"preset": True, "notes": notes, "synthetic_demo_data": True}}
    return Layout.from_dict(raw).with_auto_room_labels()


def build_preset(name: str) -> Layout:
    """Create one of the six presets. Names are the stable machine identifiers."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key == "1bhk":
        walls = _outer(9, 7, door_x=1.0)
        walls += [
            _wall("partition-main", (5, 0), (5, 7), openings=[_opening("doorway", 3.1, 0.9)]),
            _wall("partition-bed-living", (0, 3.4), (5, 3.4), openings=[_opening("doorway", 3.2, 0.85)]),
            _wall("partition-kitchen", (2.7, 3.4), (2.7, 7), openings=[_opening("closed_door", 1.2, 0.8)]),
            _wall("partition-bath-x", (5, 2.1), (9, 2.1), openings=[_opening("closed_door", 0.6, 0.75)]),
            _wall("partition-bath-y", (7, 0), (7, 2.1)),
        ]
        return _layout("preset-1bhk", "1BHK apartment", walls, [_router("router-main", 4.0, 3.8, band=2.4, channel=6)],
                       "Compact one-bedroom apartment with living area, kitchen, bathroom and exterior openings.")
    if key == "2bhk":
        walls = _outer(10, 8, door_x=1.0)
        walls += [
            _wall("partition-central", (5, 0), (5, 8), openings=[_opening("doorway", 3.4, 0.9)]),
            _wall("left-horizontal", (0, 4), (5, 4), openings=[_opening("doorway", 3.2, 0.85)]),
            _wall("right-horizontal", (5, 4), (10, 4), openings=[_opening("doorway", 3.4, 0.9)]),
            _wall("bathroom-vertical", (7.4, 0), (7.4, 2.3)),
            _wall("bathroom-horizontal", (5, 2.3), (7.4, 2.3), openings=[_opening("closed_door", 0.5, 0.75)]),
            _wall("utility-horizontal", (7.4, 2.3), (10, 2.3)),
        ]
        return _layout("preset-2bhk", "2BHK apartment", walls,
                       [_router("router-living", 4.0, 3.0, band=5, channel=36), _router("router-bedroom", 7.8, 5.8, band=2.4, channel=11)],
                       "Two-bedroom apartment with central hall, wet area and two access points.")
    if key == "3bhk":
        walls = _outer(12, 9, door_x=1.2)
        walls += [
            _wall("partition-west", (4, 0), (4, 9), openings=[_opening("doorway", 3.9, 0.9)]),
            _wall("partition-east", (8, 0), (8, 9), openings=[_opening("doorway", 3.8, 0.9)]),
            _wall("horizontal-west", (0, 4.5), (4, 4.5), openings=[_opening("doorway", 2.5, 0.85)]),
            _wall("horizontal-middle", (4, 4.5), (8, 4.5), openings=[_opening("doorway", 2.5, 0.85)]),
            _wall("horizontal-east", (8, 4.5), (12, 4.5), openings=[_opening("doorway", 2.5, 0.85)]),
            _wall("bath-a-x", (8, 2), (12, 2), openings=[_opening("closed_door", 0.6, 0.75)]),
            _wall("bath-a-y", (10, 0), (10, 2)),
        ]
        return _layout("preset-3bhk", "3BHK apartment", walls,
                       [_router("router-west", 2.0, 3.0, band=5, channel=36), _router("router-centre", 6.0, 5.0, band=5, channel=44), _router("router-east", 10.0, 6.0, band=2.4, channel=1)],
                       "Three-bedroom floor plan with three RF zones and a bathroom/utility area.")
    if key == "studio":
        walls = _outer(7, 5, door_x=1.0)
        walls += [
            _wall("sleep-zone-divider", (3.4, 0), (3.4, 5), openings=[_opening("doorway", 2.0, 1.0)]),
            _wall("bathroom-south", (4.2, 1.9), (6.5, 1.9), openings=[_opening("closed_door", 0.4, 0.75)]),
            _wall("bathroom-west", (4.2, 0), (4.2, 1.9)),
            _wall("bathroom-north", (4.2, 1.9), (6.5, 1.9)),
            _wall("bathroom-east", (6.5, 0), (6.5, 1.9)),
        ]
        # Use only one copy of the bathroom south wall (above); its perimeter shares the floor edge.
        walls = [w for w in walls if w["id"] != "bathroom-south"] + [
            _wall("bathroom-south", (4.2, 0), (6.5, 0), openings=[_opening("closed_door", 0.4, 0.75)])]
        return _layout("preset-studio", "Studio apartment", walls, [_router("router-main", 3.3, 3.0, band=2.4, channel=1)],
                       "Small studio with sleep-zone divider and compact bathroom.")
    if key == "office_floor":
        walls = _outer(18, 12, door_x=1.2)
        walls += [
            _wall("office-zone-west", (6, 0), (6, 12), openings=[_opening("doorway", 5.2, 1.0)]),
            _wall("office-zone-east", (12, 0), (12, 12), openings=[_opening("doorway", 5.0, 1.0)]),
            _wall("meeting-west-south", (1, 7.5), (5, 7.5), openings=[_opening("closed_door", 1.4, 0.9, "glass")]),
            _wall("meeting-west-east", (5, 7.5), (5, 11)),
            _wall("meeting-west-north", (5, 11), (1, 11)),
            _wall("meeting-west-west", (1, 11), (1, 7.5)),
            _wall("meeting-east-south", (13, 7.5), (17, 7.5), openings=[_opening("closed_door", 1.4, 0.9)]),
            _wall("meeting-east-east", (17, 7.5), (17, 11)),
            _wall("meeting-east-north", (17, 11), (13, 11)),
            _wall("meeting-east-west", (13, 11), (13, 7.5)),
            _wall("store-south", (6, 3), (9, 3), openings=[_opening("closed_door", 1.0, 0.75)]),
            _wall("store-east", (9, 0), (9, 3)),
        ]
        # Zone divider walls include their full span; they meet outer walls at endpoints.
        return _layout("preset-office-floor", "Office floor", walls,
                       [_router("ap-west", 3.2, 4.0), _router("ap-centre", 9.0, 6.0, band=5, channel=44), _router("ap-east", 15.0, 4.0, band=2.4, channel=6)],
                       "Open office with meeting rooms, a store/utility room, and three access points.")
    if key == "hostel_corridor":
        walls = _outer(20, 8, door_x=0.8, windows=False)
        # The long, open centre corridor has room rows on either side.
        walls += [_wall("corridor-south", (0, 2), (20, 2), openings=[
                          _opening("doorway", 3.1, 0.9), _opening("doorway", 7.1, 0.9),
                          _opening("doorway", 11.1, 0.9), _opening("doorway", 15.1, 0.9)]),
                  _wall("corridor-north", (20, 6), (0, 6), openings=[
                          _opening("doorway", 3.1, 0.9), _opening("doorway", 7.1, 0.9),
                          _opening("doorway", 11.1, 0.9), _opening("doorway", 15.1, 0.9)])]
        # Each room divider is a short wall from the outside boundary to the corridor wall.
        for x in (4, 8, 12, 16):
            walls.append(_wall(f"south-room-divider-{x}", (x, 0), (x, 2)))
            walls.append(_wall(f"north-room-divider-{x}", (x, 6), (x, 8)))
        return _layout("preset-hostel-corridor", "Hostel corridor", walls,
                       [_router("ap-west", 3.0, 4.0, band=5, channel=36), _router("ap-east", 17.0, 4.0, band=5, channel=44)],
                       "Long corridor with repeated rooms on both sides and two access points.")
    raise KeyError(f"Unknown preset {name!r}; choose one of {', '.join(PRESET_NAMES)}")


def save_presets(directory: str | Path = PRESET_DIR) -> list[Path]:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name in PRESET_NAMES:
        layout = build_preset(name)
        path = target / f"{name}.json"
        layout.to_json(path)
        paths.append(path)
    return paths


def load_preset(name: str) -> Layout:
    """Load a named preset from generated JSON, generating it if absent."""
    path = PRESET_DIR / f"{name.strip().lower().replace('-', '_').replace(' ', '_')}.json"
    if path.exists():
        return Layout.from_json(path)
    return build_preset(name)
