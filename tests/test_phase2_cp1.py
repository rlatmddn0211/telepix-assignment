"""CP1 isolation, unit checks, unloaded pad projection, and CAD geometry controls."""

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np

from telepix.build import MODEL
from telepix.phase2 import scene
from telepix.phase2.compare import (
    band_limits,
    clearance,
    inspect_part,
    reference,
    verify_geometry,
)
from telepix.phase2.views import EDGE, SCALE, project


class Bench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = reference()

    def test_reference_home_and_fk(self):
        self.assertEqual(self.ref["kinematics"]["poses"], 18)
        jaw = self.ref["jaws"]
        self.assertAlmostEqual(jaw["inner_mm"], 85.121, delta=0.1)
        self.assertAlmostEqual(jaw["outer_mm"], 101.140, delta=0.1)
        self.assertAlmostEqual(jaw["pad_center_in_tcp_mm"][2], -14.210, delta=0.1)
        self.assertEqual(len(jaw["corners_mm"]), 4)
        self.assertAlmostEqual(np.linalg.det(jaw["axes_world"]), 1.0)

    def test_right_pad_obstacle_and_empty_control(self):
        self.assertGreater(clearance((-41.5, 41.5), self.ref["jaws"]["inner_mm"])["right_mm"], 0)
        hit, clear = self.ref["probe"]
        self.assertTrue(hit["blocked"])
        self.assertLess(hit["min_contact_mm"], 0)
        self.assertFalse(clear["blocked"])

    def test_fresh_tree_and_independent_assets(self):
        original = scene.hash_file(MODEL)
        tree = scene.base_tree()
        self.assertTrue(Path(tree.find("compiler").get("meshdir")).is_absolute())
        ET.SubElement(tree.find("worldbody"), "body", name="not_persistent")
        self.assertIsNone(scene.base_tree().find(".//body[@name='not_persistent']"))
        self.assertEqual(scene.hash_file(MODEL), original)

    def test_triangle_projection_clips_to_pad_band(self):
        # There are no vertices inside this band, although two edges cross it.
        xyz = np.array([[-60.0, -40.0, 0.0], [60.0, -40.0, 0.0], [0.0, 40.0, 0.0]])
        faces = np.array([[0, 1, 2]])
        low, high = band_limits(xyz, faces, self.ref["jaws"])
        np.testing.assert_allclose([low, high], [-38.25, 38.25], atol=0.001)

    def test_missing_unit_wrong_hash_and_wrong_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "parts.json"
            path = Path(tmp) / "solar_pcb.obj"
            path.write_text("corrupt")
            with patch.object(scene, "MANIFEST", manifest), patch.object(scene, "MESHES", path.parent):
                manifest.write_text(json.dumps({"solar_pcb": {}}))
                with self.assertRaisesRegex(ValueError, "metres"):
                    scene.part_spec("solar_pcb")
                manifest.write_text(json.dumps({"solar_pcb": {"obj_unit": "m", "obj_sha256": "wrong"}}))
                with self.assertRaisesRegex(ValueError, "hash"):
                    scene.part_spec("solar_pcb")
        extents = np.array([83.0, 100.0, 1.6])
        for wrong in (extents * 0.001, extents * 1000, extents[[1, 0, 2]]):
            with self.assertRaises(AssertionError):
                verify_geometry("solar_pcb", np.array([-wrong / 2, wrong / 2]), {"size_mm": wrong})


@unittest.skipUnless(scene.MESHES.exists(), "Run tools/phase2_cad.py first")
class LoadedCAD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = {}
        cls.jaw = reference()["jaws"]
        # Replacing the part should not alter the original robot or retain old meshes.
        cls.before = scene.hash_file(MODEL)
        for part in (*scene.PARTS, scene.REFERENCE):
            report, surface, (m, d) = inspect_part(part, cls.jaw)
            cls.records[part] = (report, surface, (m.nq, m.nv, m.nu, d.ncon))

    def test_all_candidates_and_reference(self):
        widths = (83.0, 5.4, 105.6, 72.8, 99.8, 83.0)
        for name, expected in zip((*scene.PARTS, scene.REFERENCE), widths, strict=True):
            report, _, state = self.records[name]
            self.assertEqual(state, (14, 14, 7, 0))
            self.assertAlmostEqual(report["size_mm"][0], expected, delta=0.01)
            self.assertAlmostEqual(report["unloaded_reopened"]["inner_mm"], 85.121, delta=0.1)
            self.assertEqual(report["grasp"], "unknown")
            self.assertEqual(report["seat"], "unknown")
            self.assertEqual(report["release"], "unknown")
        frame = self.records["frame_y"][0]
        np.testing.assert_allclose(frame["size_mm"], [83.0, 99.5, 11.5], atol=0.01)

    def test_enter_offset_and_rotation_controls(self):
        panel = self.records["solar_pcb"][0]
        for row in panel["offsets"]:
            dx = row["offset_mm"]
            self.assertAlmostEqual(row["left_mm"], 1.061 + dx, delta=0.001)
            self.assertAlmostEqual(row["right_mm"], 1.061 - dx, delta=0.001)
            self.assertEqual(row["status"], "blocked" if abs(dx) > 1.061 else "clear")
        self.assertEqual(panel["yaw_degrees"]["90"]["status"], "blocked")
        self.assertAlmostEqual(np.ptp(panel["yaw_degrees"]["90"]["limits_mm"]), 100.0, delta=0.01)

    def test_repeatable_after_other_assets(self):
        repeat, _, _ = inspect_part("solar_pcb", self.jaw)
        self.assertEqual(repeat["centered"], self.records["solar_pcb"][0]["centered"])
        self.assertEqual(self.before, scene.hash_file(MODEL))

    def test_equal_screen_scale(self):
        for _, surface, _ in self.records.values():
            image = project(surface, self.jaw, (0, 1))
            self.assertEqual(image.size, (EDGE, EDGE))
            # The left and right pads should always be separated by the same pixels.
            self.assertEqual(SCALE * 10, 40)
            # Two adjacent reference grid lines at y = 70 mm, outside the parts.
            for x in (60, 50):
                px = EDGE // 2 + x * SCALE
                self.assertLess(image.getpixel((px, 50))[0], image.getpixel((px + 4, 50))[0])


if __name__ == "__main__":
    unittest.main()
