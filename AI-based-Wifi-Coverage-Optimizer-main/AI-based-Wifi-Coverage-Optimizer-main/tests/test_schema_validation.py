import json
import unittest
from pathlib import Path

from core.validation import SCHEMA_PATH, validate_layout, load_material_library

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


class LayoutSchemaValidationTests(unittest.TestCase):
    def test_schema_file_is_json_schema_2020_12(self):
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
        self.assertIn("wall", schema["$defs"])
        self.assertIn("router", schema["$defs"])
        self.assertIn("opening", schema["$defs"])

    def test_all_five_example_layouts_validate(self):
        paths = sorted(EXAMPLES.glob("*.json"))
        self.assertEqual(len(paths), 5, "expected exactly five example layout JSON files")
        for path in paths:
            with self.subTest(layout=path.name):
                layout = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(validate_layout(layout), [])

    def test_rejects_opening_that_extends_past_wall(self):
        layout = json.loads((EXAMPLES / "studio_apartment.json").read_text(encoding="utf-8"))
        layout["walls"][0]["openings"][0]["offset_m"] = 7.5
        layout["walls"][0]["openings"][0]["width_m"] = 2.0
        self.assertTrue(any("exceeds wall length" in error for error in validate_layout(layout)))

    def test_rejects_unknown_material(self):
        layout = json.loads((EXAMPLES / "studio_apartment.json").read_text(encoding="utf-8"))
        layout["walls"][0]["material"] = "unobtainium"
        self.assertTrue(any("unknown material" in error for error in validate_layout(layout)))

    def test_rejects_channel_outside_band_channel_set(self):
        layout = json.loads((EXAMPLES / "studio_apartment.json").read_text(encoding="utf-8"))
        layout["routers"][0]["band_ghz"] = 5
        layout["routers"][0]["channel"] = 6
        self.assertTrue(any("not in the v1 5 GHz channel set" in error for error in validate_layout(layout)))

    def test_rejects_unreasonable_router_power_and_gain(self):
        layout = json.loads((EXAMPLES / "studio_apartment.json").read_text(encoding="utf-8"))
        layout["routers"][0]["tx_power_dbm"] = 10000
        self.assertTrue(any("tx_power_dbm" in error and "between -10 and 30" in error
                            for error in validate_layout(layout)))

        layout = json.loads((EXAMPLES / "studio_apartment.json").read_text(encoding="utf-8"))
        layout["routers"][0]["antenna_gain_dbi"] = 1000
        self.assertTrue(any("antenna_gain_dbi" in error and "between -5 and 20" in error
                            for error in validate_layout(layout)))

    def test_malformed_material_type_is_rejected_without_crashing(self):
        layout = json.loads((EXAMPLES / "studio_apartment.json").read_text(encoding="utf-8"))
        layout["walls"][0]["material"] = ["brick"]
        errors = validate_layout(layout)
        self.assertTrue(any("unknown material" in error for error in errors))

    def test_boolean_is_not_accepted_as_schema_version_one(self):
        layout = json.loads((EXAMPLES / "studio_apartment.json").read_text(encoding="utf-8"))
        layout["schema_version"] = True
        self.assertTrue(any("schema_version" in error for error in validate_layout(layout)))

    def test_material_entries_are_explicitly_tagged(self):
        library = load_material_library()
        self.assertEqual(set(library["materials"]), {"drywall", "brick", "concrete_rcc", "glass", "wood", "metal_door"})
        for material, entry in library["materials"].items():
            with self.subTest(material=material):
                self.assertIn(entry["source"]["type"], {"source", "assumption"})
                self.assertIn("2.4", entry["loss_db_per_cm"])
                self.assertIn("5", entry["loss_db_per_cm"])


if __name__ == "__main__":
    unittest.main()
