"""Offline source, geometry, units and assembly datum checks for Phase 2."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from tools import phase2_cad as cad


def compiled_points(spec):
    filename = cad.ROOT / spec["obj"]
    xml = f"""
    <mujoco>
      <asset><mesh name="cad" file="{filename}"/></asset>
      <worldbody>
        <body><geom type="mesh" mesh="cad" mass="0" contype="0" conaffinity="0"/></body>
      </worldbody>
    </mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    points = model.mesh_vert @ data.geom_xmat[0].reshape(3, 3).T + data.geom_xpos[0]
    return 1000 * points, model.mesh_face.copy()


@unittest.skipUnless(cad.CACHE.exists(), "Run tools/phase2_cad.py first")
class CadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = json.loads(cad.MANIFEST.read_text())
        cls.spec["inhibit_clamp"] = json.loads(cad.MANIFEST.with_name("inhibit_clamp.json").read_text())
        cls.geometry = {name: compiled_points(item) for name, item in cls.spec.items()}

    def test_cache_and_hashes(self):
        self.assertEqual(set(cad.PARTS), set(self.spec))
        for name, spec in self.spec.items():
            with self.subTest(part=name):
                self.assertEqual(cad.sha256(cad.source(name, offline=True)), spec["sha256"])
                self.assertEqual(cad.sha256(cad.ROOT / spec["obj"]), spec["obj_sha256"])
                self.assertEqual(spec["obj_unit"], "m")
                self.assertIn(cad.REVISION, spec["url"])
                self.assertAlmostEqual(np.linalg.det(spec["rotation"]), 1.0)

    def test_mujoco_units_orientation_and_closed_shells(self):
        for name, (points, triangles) in self.geometry.items():
            with self.subTest(part=name):
                spec = self.spec[name]
                cad.check_mesh(name, points, cad.PARTS[name][3])
                self.assertEqual(len(triangles), spec["faces"])
                edges = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
                _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
                self.assertTrue((counts == 2).all())
                a, b, c = points[triangles].transpose(1, 0, 2)
                volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
                self.assertAlmostEqual(volume / spec["volume_mm3"], 1.0, delta=0.005)

    def test_panel_to_y_frame_alignment(self):
        panel = self.spec["solar_pcb"]["visual_holes_xy_mm"]
        wall = self.spec["frame_y"]["axial_r08_xy_mm"]
        self.assertEqual(len(panel), 8)
        np.testing.assert_allclose(np.add(wall, [0.0, 0.25]), panel)
        for name, holes, radius, z in [("solar_pcb", panel, 1.05, 0.8), ("frame_y", wall, 0.8, 5.75)]:
            points = self.geometry[name][0]
            top = points[np.isclose(points[:, 2], z), :2]
            for xy in holes:
                distances = np.linalg.norm(top - xy, axis=1)
                self.assertGreater(np.sum(np.isclose(distances, radius, atol=1e-4)), 24)

    def test_pin_flange_and_clamp_datum(self):
        pin = self.geometry["inhibit_pin"][0]
        radii = np.linalg.norm(pin[:, :2], axis=1)
        self.assertTrue(np.all(pin[radii > 2.6, 2] > 8.29))
        self.assertAlmostEqual(max(radii[pin[:, 2] < 8.29]), 2.25, places=4)
        clamp = self.geometry["inhibit_clamp"][0]
        for z in (0.0, -4.8):
            ring = clamp[np.isclose(clamp[:, 2], z, atol=0.0001)]
            self.assertGreater(np.sum(np.isclose(np.linalg.norm(ring[:, :2], axis=1), 2.375)), 24)

    def test_wrong_scale_and_axis_fail(self):
        points = self.geometry["solar_pcb"][0]
        for wrong in (points * 0.001, points * 1000, points[:, [1, 0, 2]]):
            with self.assertRaisesRegex(ValueError, "dimensions or axes"):
                cad.check_mesh("solar_pcb", wrong, cad.PARTS["solar_pcb"][3])

    def test_bad_source_is_rejected_before_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp)
            with patch.object(cad, "CACHE", here), patch.object(cad, "STUDY", here):
                with self.assertRaises(FileNotFoundError):
                    cad.source("solar_pcb", offline=True)
                (here / "Solar.dxf").write_bytes(b"invalid")
                with self.assertRaisesRegex(ValueError, "Source mismatch"):
                    cad.source("solar_pcb", offline=True)
