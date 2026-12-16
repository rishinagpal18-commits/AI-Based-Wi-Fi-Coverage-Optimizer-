"""Typed floor-plan models, geometry helpers, opening splitting, and room detection.

All coordinates and dimensions are in metres. This module is part of the small
NumPy/SciPy-only core; JSON parsing and the geometry helpers use the standard
library only.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from .validation import validate_layout

EPS = 1e-9
WINDOW_THICKNESS_M = 0.02
CLOSED_DOOR_THICKNESS_M = 0.04


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float

    def as_tuple(self) -> tuple[float, float]:
        return (float(self.x), float(self.y))

    def to_dict(self) -> dict[str, float]:
        return {"x": float(self.x), "y": float(self.y)}


@dataclass(frozen=True, slots=True)
class Opening:
    kind: str
    offset_m: float
    width_m: float
    material: str | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Opening":
        return cls(str(value["kind"]), float(value["offset_m"]), float(value["width_m"]), value.get("material"))

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"kind": self.kind, "offset_m": self.offset_m, "width_m": self.width_m}
        if self.material is not None:
            result["material"] = self.material
        return result


@dataclass(frozen=True, slots=True)
class Wall:
    id: str
    start: Point
    end: Point
    thickness_m: float
    material: str
    openings: tuple[Opening, ...] = ()

    @property
    def length_m(self) -> float:
        return math.hypot(self.end.x - self.start.x, self.end.y - self.start.y)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Wall":
        return cls(
            id=value["id"],
            start=Point(float(value["start"]["x"]), float(value["start"]["y"])),
            end=Point(float(value["end"]["x"]), float(value["end"]["y"])),
            thickness_m=float(value["thickness_m"]),
            material=value["material"],
            openings=tuple(Opening.from_dict(o) for o in value.get("openings", [])),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "id": self.id, "start": self.start.to_dict(), "end": self.end.to_dict(),
            "thickness_m": self.thickness_m, "material": self.material,
        }
        if self.openings:
            result["openings"] = [opening.to_dict() for opening in self.openings]
        return result


@dataclass(frozen=True, slots=True)
class Router:
    id: str
    x: float
    y: float
    tx_power_dbm: float
    band_ghz: float
    channel: int
    antenna_gain_dbi: float

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Router":
        return cls(value["id"], float(value["x"]), float(value["y"]), float(value["tx_power_dbm"]),
                   float(value["band_ghz"]), int(value["channel"]), float(value["antenna_gain_dbi"]))

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "x": self.x, "y": self.y, "tx_power_dbm": self.tx_power_dbm,
                "band_ghz": self.band_ghz, "channel": self.channel, "antenna_gain_dbi": self.antenna_gain_dbi}


@dataclass(frozen=True, slots=True)
class RoomLabel:
    label: str
    x: float
    y: float

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RoomLabel":
        return cls(value["label"], float(value["x"]), float(value["y"]))

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "x": self.x, "y": self.y}


@dataclass(frozen=True, slots=True)
class BackgroundImage:
    path: str
    pixel_start: tuple[float, float]
    pixel_end: tuple[float, float]
    distance_m: float

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "BackgroundImage":
        scale = value["scale"]
        return cls(value["path"], tuple(map(float, scale["pixel_start"])), tuple(map(float, scale["pixel_end"])), float(scale["distance_m"]))

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "scale": {"pixel_start": list(self.pixel_start),
                "pixel_end": list(self.pixel_end), "distance_m": self.distance_m}}


@dataclass(frozen=True, slots=True)
class WallPiece:
    """One solid segment after removing doorways and replacing doors/windows."""
    id: str
    source_wall_id: str
    start: Point
    end: Point
    thickness_m: float
    material: str
    kind: str = "wall"  # wall, closed_door, or window

    @property
    def length_m(self) -> float:
        return math.hypot(self.end.x - self.start.x, self.end.y - self.start.y)

    def polygon(self) -> tuple[Point, Point, Point, Point]:
        """Return the rectangular strip around this piece's centreline."""
        dx, dy = self.end.x - self.start.x, self.end.y - self.start.y
        length = math.hypot(dx, dy)
        if length <= EPS:
            return (self.start, self.start, self.end, self.end)
        nx, ny = -dy / length * self.thickness_m / 2, dx / length * self.thickness_m / 2
        return (Point(self.start.x + nx, self.start.y + ny), Point(self.end.x + nx, self.end.y + ny),
                Point(self.end.x - nx, self.end.y - ny), Point(self.start.x - nx, self.start.y - ny))


@dataclass(frozen=True, slots=True)
class DetectedRoom:
    id: str
    polygon: tuple[Point, ...]
    area_m2: float
    centroid: Point
    label: str

    def room_label(self) -> RoomLabel:
        return RoomLabel(self.label, self.centroid.x, self.centroid.y)


@dataclass(frozen=True, slots=True)
class Layout:
    schema_version: int
    units: str
    walls: tuple[Wall, ...]
    routers: tuple[Router, ...]
    layout_id: str | None = None
    name: str | None = None
    room_labels: tuple[RoomLabel, ...] = ()
    background_image: BackgroundImage | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any], *, validate: bool = True) -> "Layout":
        if validate:
            errors = validate_layout(value)
            if errors:
                raise ValueError("Invalid wifi_twin layout:\n- " + "\n- ".join(errors))
        background = value.get("background_image")
        return cls(
            schema_version=int(value.get("schema_version", 1)), units=value.get("units", "m"),
            walls=tuple(Wall.from_dict(w) for w in value.get("walls", [])),
            routers=tuple(Router.from_dict(r) for r in value.get("routers", [])),
            layout_id=value.get("layout_id"), name=value.get("name"),
            room_labels=tuple(RoomLabel.from_dict(r) for r in value.get("room_labels", [])),
            background_image=BackgroundImage.from_dict(background) if background else None,
            metadata=dict(value.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, source: str | Path, *, validate: bool = True) -> "Layout":
        """Load from a filesystem path, or from a JSON string."""
        if isinstance(source, Path):
            raw = json.loads(source.read_text(encoding="utf-8"))
        elif isinstance(source, str) and source.lstrip().startswith("{"):
            raw = json.loads(source)
        else:
            raw = json.loads(Path(source).read_text(encoding="utf-8"))
        return cls.from_dict(raw, validate=validate)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "schema_version": self.schema_version, "units": self.units,
            "walls": [wall.to_dict() for wall in self.walls],
            "routers": [router.to_dict() for router in self.routers],
        }
        if self.layout_id is not None:
            result["layout_id"] = self.layout_id
        if self.name is not None:
            result["name"] = self.name
        if self.room_labels:
            result["room_labels"] = [label.to_dict() for label in self.room_labels]
        if self.background_image is not None:
            result["background_image"] = self.background_image.to_dict()
        if self.metadata:
            result["metadata"] = self.metadata
        return result

    def to_json(self, path: str | Path | None = None, *, indent: int = 2) -> str:
        payload = json.dumps(self.to_dict(), indent=indent, ensure_ascii=False) + "\n"
        if path is not None:
            Path(path).write_text(payload, encoding="utf-8")
        return payload

    def validate(self) -> list[str]:
        return validate_layout(self.to_dict())

    def with_auto_room_labels(self) -> "Layout":
        rooms = detect_rooms(self)
        return replace(self, room_labels=tuple(room.room_label() for room in rooms))


def _xy(value: Point | Sequence[float]) -> tuple[float, float]:
    if isinstance(value, Point):
        return value.x, value.y
    if len(value) != 2:
        raise ValueError("A point must have two coordinates")
    return float(value[0]), float(value[1])


def _cross(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _point_on_segment(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float], eps: float = EPS) -> bool:
    px, py = p; ax, ay = a; bx, by = b
    if abs(_cross(px - ax, py - ay, bx - ax, by - ay)) > eps:
        return False
    return min(ax, bx) - eps <= px <= max(ax, bx) + eps and min(ay, by) - eps <= py <= max(ay, by) + eps


def segment_intersection(a: Point | Sequence[float], b: Point | Sequence[float],
                         c: Point | Sequence[float], d: Point | Sequence[float], *, eps: float = EPS) -> Point | None:
    """Return one intersection point of closed segments, or ``None``.

    For collinear overlaps, returns the first shared endpoint in a,b,c,d order.
    """
    ax, ay = _xy(a); bx, by = _xy(b); cx, cy = _xy(c); dx, dy = _xy(d)
    r_x, r_y = bx - ax, by - ay
    s_x, s_y = dx - cx, dy - cy
    denom = _cross(r_x, r_y, s_x, s_y)
    qpx, qpy = cx - ax, cy - ay
    if abs(denom) <= eps:
        if abs(_cross(qpx, qpy, r_x, r_y)) > eps:
            return None
        for p in ((ax, ay), (bx, by), (cx, cy), (dx, dy)):
            if _point_on_segment(p, (ax, ay), (bx, by), eps) and _point_on_segment(p, (cx, cy), (dx, dy), eps):
                return Point(float(p[0]), float(p[1]))
        return None
    t = _cross(qpx, qpy, s_x, s_y) / denom
    u = _cross(qpx, qpy, r_x, r_y) / denom
    if -eps <= t <= 1 + eps and -eps <= u <= 1 + eps:
        return Point(ax + t * r_x, ay + t * r_y)
    return None


def point_in_polygon(point: Point | Sequence[float], polygon: Sequence[Point | Sequence[float]], *, include_boundary: bool = True) -> bool:
    """Ray-casting point-in-polygon test; boundary points are inside by default."""
    x, y = _xy(point)
    vertices = [_xy(p) for p in polygon]
    if len(vertices) < 3:
        return False
    inside = False
    for index, (xi, yi) in enumerate(vertices):
        xj, yj = vertices[index - 1]
        if _point_on_segment((x, y), (xj, yj), (xi, yi)):
            return include_boundary
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
    return inside


def split_wall_at_openings(wall: Wall) -> tuple[WallPiece, ...]:
    """Split a wall into solid segments, doorway gaps, closed doors, and windows.

    A doorway produces no WallPiece. Closed doors default to wood and a 4 cm
    slab; windows default to glass and a 2 cm slab. An explicit opening material
    overrides the defaults. Solid pieces preserve the source wall thickness.
    """
    length = wall.length_m
    if length <= EPS:
        return ()
    dx, dy = (wall.end.x - wall.start.x) / length, (wall.end.y - wall.start.y) / length

    def at(offset: float) -> Point:
        return Point(wall.start.x + dx * offset, wall.start.y + dy * offset)

    openings = sorted(wall.openings, key=lambda o: o.offset_m)
    # Reject overlaps here too, even if a caller constructed dataclasses directly.
    for previous, current in zip(openings, openings[1:]):
        if current.offset_m < previous.offset_m + previous.width_m - EPS:
            raise ValueError(f"Wall {wall.id!r} has overlapping openings")
    pieces: list[WallPiece] = []
    cursor = 0.0
    serial = 0
    for opening in openings:
        start_offset = max(0.0, min(length, opening.offset_m))
        end_offset = max(0.0, min(length, opening.offset_m + opening.width_m))
        if start_offset > cursor + EPS:
            pieces.append(WallPiece(f"{wall.id}:segment{serial}", wall.id, at(cursor), at(start_offset), wall.thickness_m, wall.material, "wall"))
            serial += 1
        kind = opening.kind
        if kind != "doorway" and end_offset > start_offset + EPS:
            if kind == "window":
                material = opening.material or "glass"
                thickness = WINDOW_THICKNESS_M
            elif kind == "closed_door":
                material = opening.material or "wood"
                thickness = CLOSED_DOOR_THICKNESS_M
            else:
                material = wall.material
                thickness = wall.thickness_m
            pieces.append(WallPiece(f"{wall.id}:{kind}{serial}", wall.id, at(start_offset), at(end_offset), thickness, material, kind))
            serial += 1
        cursor = max(cursor, end_offset)
    if cursor < length - EPS:
        pieces.append(WallPiece(f"{wall.id}:segment{serial}", wall.id, at(cursor), at(length), wall.thickness_m, wall.material, "wall"))
    return tuple(piece for piece in pieces if piece.length_m > EPS)


def wall_pieces(layout: Layout) -> tuple[WallPiece, ...]:
    return tuple(piece for wall in layout.walls for piece in split_wall_at_openings(wall))


def _polygon_area_centroid(poly: Sequence[Point]) -> tuple[float, Point]:
    twice_area = 0.0
    cx_sum = cy_sum = 0.0
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        cross = p.x * q.y - q.x * p.y
        twice_area += cross
        cx_sum += (p.x + q.x) * cross
        cy_sum += (p.y + q.y) * cross
    if abs(twice_area) <= EPS:
        return 0.0, Point(sum(p.x for p in poly) / len(poly), sum(p.y for p in poly) / len(poly))
    area = twice_area / 2.0
    centroid = Point(cx_sum / (3.0 * twice_area), cy_sum / (3.0 * twice_area))
    return area, centroid


def detect_rooms(layout: Layout, *, min_area_m2: float = 0.25) -> list[DetectedRoom]:
    """Detect bounded polygonal faces in the wall graph and assign generic labels.

    Wall centre-lines are used as room-boundary topology even where they contain
    door/window openings; RF transmission still respects those openings through
    ``split_wall_at_openings``. This intentional distinction keeps adjacent rooms
    detectable without treating a doorway as a topological hole.
    """
    walls = [w for w in layout.walls if w.length_m > EPS]
    if len(walls) < 3:
        return []
    node_lists: list[list[tuple[float, float]]] = [[w.start.as_tuple(), w.end.as_tuple()] for w in walls]
    for i, wi in enumerate(walls):
        ai, bi = wi.start.as_tuple(), wi.end.as_tuple()
        for j in range(i + 1, len(walls)):
            wj = walls[j]
            aj, bj = wj.start.as_tuple(), wj.end.as_tuple()
            point = segment_intersection(ai, bi, aj, bj)
            if point is not None:
                xy = point.as_tuple()
                node_lists[i].append(xy); node_lists[j].append(xy)
            # For collinear/endpoint junctions, record endpoints lying on the other segment.
            for endpoint in (aj, bj):
                if _point_on_segment(endpoint, ai, bi): node_lists[i].append(endpoint)
            for endpoint in (ai, bi):
                if _point_on_segment(endpoint, aj, bj): node_lists[j].append(endpoint)

    vertices: dict[tuple[int, int], tuple[float, float]] = {}
    edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for wall, points in zip(walls, node_lists):
        ax, ay = wall.start.as_tuple(); bx, by = wall.end.as_tuple()
        dx, dy = bx - ax, by - ay
        length2 = dx * dx + dy * dy
        unique: dict[tuple[int, int], tuple[float, float]] = {}
        for x, y in points:
            t = ((x - ax) * dx + (y - ay) * dy) / length2
            if -EPS <= t <= 1 + EPS and _point_on_segment((x, y), (ax, ay), (bx, by)):
                key = (round(x * 1e8), round(y * 1e8))
                unique[key] = (x, y); vertices[key] = (x, y)
        ordered = sorted(unique.items(), key=lambda item: ((item[1][0] - ax) * dx + (item[1][1] - ay) * dy) / length2)
        for (ka, _), (kb, _) in zip(ordered, ordered[1:]):
            if ka != kb:
                edges.add((ka, kb) if ka < kb else (kb, ka))
    adjacency: dict[tuple[int, int], list[tuple[int, int]]] = {key: [] for key in vertices}
    for a, b in edges:
        adjacency[a].append(b); adjacency[b].append(a)
    for origin, neighbors in adjacency.items():
        ox, oy = vertices[origin]
        neighbors.sort(key=lambda n: math.atan2(vertices[n][1] - oy, vertices[n][0] - ox))

    visited: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    faces: list[tuple[tuple[Point, ...], float, Point]] = []
    for a, b in [(u, v) for edge in edges for u, v in (edge, edge[::-1])]:
        if (a, b) in visited:
            continue
        cur_a, cur_b = a, b
        polygon_keys: list[tuple[int, int]] = []
        max_steps = max(4, len(edges) * 2 + 2)
        for _ in range(max_steps):
            if (cur_a, cur_b) in visited:
                break
            visited.add((cur_a, cur_b)); polygon_keys.append(cur_a)
            neighbors = adjacency[cur_b]
            try:
                reverse_index = neighbors.index(cur_a)
            except ValueError:
                break
            # Predecessor in CCW angular order keeps the traversed face on the left.
            next_vertex = neighbors[(reverse_index - 1) % len(neighbors)]
            cur_a, cur_b = cur_b, next_vertex
            if (cur_a, cur_b) == (a, b):
                break
        if len(polygon_keys) < 3 or (cur_a, cur_b) != (a, b):
            continue
        points = tuple(Point(*vertices[k]) for k in polygon_keys)
        signed_area, centroid = _polygon_area_centroid(points)
        if signed_area > min_area_m2:
            # Exclude duplicate polygons by their rounded vertex set.
            faces.append((points, signed_area, centroid))
    dedup: dict[tuple[tuple[int, int], ...], tuple[tuple[Point, ...], float, Point]] = {}
    for polygon, area, centroid in faces:
        key = tuple(sorted((round(p.x * 1e7), round(p.y * 1e7)) for p in polygon))
        dedup[key] = (polygon, area, centroid)
    ordered_faces = sorted(dedup.values(), key=lambda item: (round(item[2].y, 6), round(item[2].x, 6)))
    rooms: list[DetectedRoom] = []
    for index, (polygon, area, centroid) in enumerate(ordered_faces, start=1):
        if not point_in_polygon(centroid, polygon):
            centroid = _interior_point(polygon)
        rooms.append(DetectedRoom(f"room_{index}", polygon, area, centroid, f"Room {index}"))
    return rooms


def _interior_point(polygon: Sequence[Point]) -> Point:
    """Find an interior point by scanning horizontal spans, used for concave faces."""
    min_y, max_y = min(p.y for p in polygon), max(p.y for p in polygon)
    min_x, max_x = min(p.x for p in polygon), max(p.x for p in polygon)
    for row in range(1, 30):
        y = min_y + (max_y - min_y) * row / 30
        crossings: list[float] = []
        for i, point in enumerate(polygon):
            prev = polygon[i - 1]
            if (point.y > y) != (prev.y > y):
                crossings.append(point.x + (prev.x - point.x) * (y - point.y) / (prev.y - point.y))
        crossings.sort()
        if len(crossings) >= 2:
            x = (crossings[0] + crossings[-1]) / 2
            candidate = Point(x, y)
            if point_in_polygon(candidate, polygon, include_boundary=False):
                return candidate
    return Point((min_x + max_x) / 2, (min_y + max_y) / 2)


def load_layout(path: str | Path) -> Layout:
    return Layout.from_json(Path(path))


def save_layout(layout: Layout, path: str | Path) -> None:
    layout.to_json(path)
