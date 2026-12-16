from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from core.layout import (
    Layout, Point, Wall, Opening, detect_rooms, point_in_polygon,
    segment_intersection, split_wall_at_openings,
)
from core.presets import PRESET_NAMES, build_preset

ROOT = Path(__file__).resolve().parents[1]


def simple_layout(walls: list[dict], *, router: tuple[float, float] = (1, 1)) -> Layout:
    return Layout.from_dict({
        "schema_version": 1, "units": "m", "walls": walls,
        "routers": [{"id": "r1", "x": router[0], "y": router[1], "tx_power_dbm": 18,
                     "band_ghz": 2.4, "channel": 6, "antenna_gain_dbi": 2}],
    })


class GeometryTests(unittest.TestCase):
    def test_segment_intersection_works_for_diagonal_segments(self):
        point = segment_intersection((0, 0), (4, 4), (0, 4), (4, 0))
        self.assertIsNotNone(point)
        self.assertAlmostEqual(point.x, 2.0)
        self.assertAlmostEqual(point.y, 2.0)

    def test_segment_intersection_returns_none_when_disjoint(self):
        self.assertIsNone(segment_intersection((0, 0), (1, 0), (2, -1), (2, 1)))

    def test_point_in_polygon_and_boundary(self):
        polygon = [(0, 0), (4, 0), (4, 3), (0, 3)]
        self.assertTrue(point_in_polygon((2, 1), polygon))
        self.assertFalse(point_in_polygon((5, 1), polygon))
        self.assertTrue(point_in_polygon((0, 1), polygon))
        self.assertFalse(point_in_polygon((0, 1), polygon, include_boundary=False))

    def test_json_import_export_round_trip(self):
        original = build_preset("1bhk")
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "layout.json"
            original.to_json(target)
            imported = Layout.from_json(target)
        self.assertEqual(imported.to_dict(), original.to_dict())
        self.assertEqual(imported.validate(), [])

    def test_invalid_layout_raises_helpful_error(self):
        with self.assertRaisesRegex(ValueError, "Invalid wifi_twin layout"):
            Layout.from_dict({"schema_version": 1, "units": "m", "walls": [], "routers": []})

    def test_overlapping_openings_are_rejected_during_json_import(self):
        layout_data = {
            "schema_version": 1, "units": "m",
            "walls": [{"id": "w", "start": {"x": 0, "y": 0}, "end": {"x": 5, "y": 0},
                       "thickness_m": 0.1, "material": "brick", "openings": [
                           {"kind": "doorway", "offset_m": 1, "width_m": 2},
                           {"kind": "window", "offset_m": 2.5, "width_m": 1},
                       ]}],
            "routers": [{"id": "r", "x": 1, "y": 1, "tx_power_dbm": 18, "band_ghz": 2.4,
                         "channel": 6, "antenna_gain_dbi": 2}],
        }
        with self.assertRaisesRegex(ValueError, "overlaps opening"):
            Layout.from_dict(layout_data)


class OpeningSplitTests(unittest.TestCase):
    def setUp(self):
        self.wall = Wall(
            id="partition", start=Point(2, 0), end=Point(2, 5), thickness_m=0.12, material="brick",
            openings=(Opening("doorway", 1.0, 1.0), Opening("window", 2.5, 1.0),
                      Opening("closed_door", 4.0, 0.8)),
        )

    def test_doorway_is_a_true_gap(self):
        pieces = split_wall_at_openings(self.wall)
        self.assertFalse(any(piece.kind == "doorway" for piece in pieces))
        # Nothing is emitted over the doorway's centreline interval [1, 2].
        for piece in pieces:
            self.assertFalse(abs(piece.start.y - 1.5) < 1e-8 and abs(piece.end.y - 1.5) < 1e-8)
        self.assertTrue(any(abs(piece.start.y - 1.0) < 1e-8 or abs(piece.end.y - 1.0) < 1e-8 for piece in pieces))

    def test_window_is_thin_glass_and_closed_door_has_replacement_material(self):
        pieces = split_wall_at_openings(self.wall)
        window = next(piece for piece in pieces if piece.kind == "window")
        door = next(piece for piece in pieces if piece.kind == "closed_door")
        self.assertEqual(window.material, "glass")
        self.assertAlmostEqual(window.thickness_m, 0.02)
        self.assertEqual(door.material, "wood")
        self.assertAlmostEqual(door.thickness_m, 0.04)

    def test_overlapping_openings_are_rejected(self):
        invalid = Wall("w", Point(0, 0), Point(5, 0), 0.1, "brick",
                       (Opening("doorway", 1, 2), Opening("window", 2.5, 1)))
        with self.assertRaisesRegex(ValueError, "overlapping openings"):
            split_wall_at_openings(invalid)


class RoomDetectionTests(unittest.TestCase):
    def test_detects_two_rooms_from_partitioned_rectangle(self):
        walls = [
            {"id": "south", "start": {"x": 0, "y": 0}, "end": {"x": 4, "y": 0}, "thickness_m": 0.1, "material": "brick"},
            {"id": "east", "start": {"x": 4, "y": 0}, "end": {"x": 4, "y": 3}, "thickness_m": 0.1, "material": "brick"},
            {"id": "north", "start": {"x": 4, "y": 3}, "end": {"x": 0, "y": 3}, "thickness_m": 0.1, "material": "brick"},
            {"id": "west", "start": {"x": 0, "y": 3}, "end": {"x": 0, "y": 0}, "thickness_m": 0.1, "material": "brick"},
            {"id": "partition", "start": {"x": 2, "y": 0}, "end": {"x": 2, "y": 3}, "thickness_m": 0.1, "material": "drywall"},
        ]
        layout = simple_layout(walls)
        rooms = detect_rooms(layout)
        self.assertEqual(len(rooms), 2)
        self.assertAlmostEqual(sum(room.area_m2 for room in rooms), 12.0)
        labelled = layout.with_auto_room_labels()
        self.assertEqual(len(labelled.room_labels), 2)
        self.assertTrue(all(label.label.startswith("Room ") for label in labelled.room_labels))


if __name__ == "__main__":
    unittest.main()
