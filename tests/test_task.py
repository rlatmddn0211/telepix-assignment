"""CP2 scene and socket controls. Run with python -m unittest discover -s tests -v."""

import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from telepix.build import HOME
from telepix.robot import step
from telepix.task import PLACEMENTS, SOCKET, _scene, make_model, reset_task


def fixture_model():
    """Use the same worktop and object physics without any robot or controller."""
    scene = _scene()
    root = ET.Element("mujoco")
    root.extend((scene.find("compiler"), scene.find("option")))
    assets = ET.SubElement(root, "asset")
    assets.extend(scene.findall("asset/material"))
    assets.append(scene.find("asset/mesh[@name='socket_wall']"))
    world = ET.SubElement(root, "worldbody")
    world.append(scene.find("worldbody/geom[@name='worktop']"))
    for name in ("socket", "peg"):
        world.append(scene.find(f"worldbody/body[@name='{name}']"))
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class TaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()
        cls.fixture = fixture_model()

    def test_initial_placements(self):
        grid = {(x, y) for x in (.54, .6, .66) for y in (-.19, -.14, -.09)}
        self.assertEqual(len(PLACEMENTS), 10)
        self.assertEqual(PLACEMENTS[0], (.6, -.14))
        self.assertEqual(set(PLACEMENTS[:9]), grid)
        self.assertEqual(PLACEMENTS[-1], (.57, -.115))
        for xy in PLACEMENTS:
            data = reset_task(self.model, xy)
            self.assertEqual(data.time, 0)
            self.assertEqual(data.ncon, 0)
            np.testing.assert_array_equal(data.qvel, 0)
            np.testing.assert_allclose(data.qpos[:6], HOME)
            np.testing.assert_allclose(data.joint("peg_free").qpos, [*xy, .0001, 1, 0, 0, 0])
            np.testing.assert_allclose(data.body("peg").xpos, [*xy, .0001])
            np.testing.assert_allclose(data.body("socket").xpos, SOCKET)

    def test_repeatable_settling(self):
        states = []
        for _ in range(2):
            data = reset_task(self.model)
            for _ in range(300):
                step(self.model, data, HOME, 0.)
            mj.mj_forward(self.model, data)
            self.assertLess(abs(data.body("peg").xpos[2]), .0001)
            self.assertFalse(data.warning.number.any())
            self.assertGreater(data.ncon, 0)
            for contact in data.contact:
                self.assertEqual({self.model.geom(i).name for i in contact.geom}, {"stem", "worktop"})
            states.append(data.qpos.copy())
        np.testing.assert_allclose(*states, atol=1e-12, rtol=0)

    def test_rigid_body_and_camera_frames(self):
        m = self.model
        self.assertEqual(m.joint("peg_free").type[0], mj.mjtJoint.mjJNT_FREE)
        self.assertAlmostEqual(m.body("peg").mass[0], .100)
        np.testing.assert_allclose(m.body("peg").ipos, [0, 0, .0392])
        np.testing.assert_allclose(m.geom("stem").size[:2], [.014, .012])
        np.testing.assert_allclose(m.geom("handle").size[:2], [.023, .022])
        self.assertEqual(m.body("socket").jntnum[0], 0)
        self.assertEqual(m.body("socket").geomnum[0], 24)
        self.assertEqual(m.cam("external").bodyid[0], 0)
        self.assertEqual(m.cam("wrist").bodyid[0], m.body("link_6").id)

    def _drop(self, dx):
        m = self.fixture
        data = mj.MjData(m)
        x, y, z = SOCKET
        data.joint("peg_free").qpos[:3] = (x + dx, y, z + .002)
        mj.mj_step(m, data, nstep=round(1 / m.opt.timestep))
        mj.mj_forward(m, data)
        self.assertFalse(data.warning.number.any())
        self.assertGreater(data.ncon, 0)
        contacts = set()
        for i, contact in enumerate(data.contact):
            force = np.zeros(6)
            mj.mj_contactForce(m, data, i, force)
            names = [m.geom(g).name for g in contact.geom]
            if force[0] > 0 and any(name.startswith("socket_") for name in names):
                contacts.update(names)
        return z - data.body("peg").xpos[2], contacts

    def test_centered_drop_seats_on_shoulder(self):
        depth, contacts = self._drop(0)
        self.assertAlmostEqual(depth, .024, delta=.0001)
        self.assertIn("handle", contacts)
        self.assertNotIn("stem", contacts)

    def test_offset_drop_stops_on_rim(self):
        depth, contacts = self._drop(.020)
        self.assertAlmostEqual(depth, 0, delta=.0001)
        self.assertIn("stem", contacts)
        self.assertNotIn("handle", contacts)
