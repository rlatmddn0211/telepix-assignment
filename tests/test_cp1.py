"""Extra CP1 regression tests. Run with python -m unittest discover -s tests -v."""

import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from telepix.build import HOME, URDF
from telepix.kinematics_check import check_kinematics
from telepix.robot import load_model, measure_jaws, reset, step
from telepix.validate import check_contacts


class CP1Tests(unittest.TestCase):
    def setUp(self):
        # Each test loads fresh memory. Fault injection never changes an XML file.
        self.m = load_model()

    def test_joint_and_actuator_order_used_by_step(self):
        for i in range(6):
            name = f"joint_{i + 1}"
            self.assertEqual(self.m.joint(name).qposadr[0], i)
            self.assertEqual(self.m.joint(name).dofadr[0], i)
            self.assertEqual(self.m.actuator(name).id, i)
        self.assertEqual(self.m.actuator("fingers_actuator").id, 6)
        np.testing.assert_array_equal(self.m.actuator_ctrlrange[6], [0, 255])
        np.testing.assert_allclose(reset(self.m).qpos[:6], HOME)

    def test_mass_center_and_inertia_in_link_coordinates(self):
        links = ET.parse(URDF).findall("link[inertial]")
        self.assertEqual(len(links), 7)
        for link in links:
            body = self.m.body(link.get("name"))
            spec = link.find("inertial")
            self.assertAlmostEqual(body.mass[0], float(spec.find("mass").get("value")))
            com = np.fromstring(spec.find("origin").get("xyz"), sep=" ")
            np.testing.assert_allclose(body.ipos, com, atol=1e-9)
            tensor = spec.find("inertia")
            ref = np.array([[float(tensor.get("i" + "".join(sorted((i, j)))))
                             for j in "xyz"] for i in "xyz"])
            axes = np.empty(9)
            mj.mju_quat2Mat(axes, body.iquat)
            axes = axes.reshape(3, 3)
            actual = axes @ np.diag(body.inertia) @ axes.T
            self.assertLess(np.linalg.norm(actual - ref) / np.linalg.norm(ref), 1e-5)

    def test_gravity_hold_away_from_home(self):
        for pose in ([-18, 20, 105, 180, -55, -18], [12, 20, 105, 180, -55, 12]):
            d = reset(self.m)
            ref = np.deg2rad(pose)
            d.qpos[:6] = ref  # Initial condition only.
            mj.mj_forward(self.m, d)
            for _ in range(round(2 / self.m.opt.timestep)):
                step(self.m, d, ref, 0)
                self.assertEqual(d.ncon, 0)
                self.assertLess(np.max(abs(d.qpos[:6] - ref)), np.deg2rad(0.05))
            self.assertFalse(d.warning.number.any())
            self.assertAlmostEqual(d.time, 2.0)

    def test_opening_sweep_and_return(self):
        d = reset(self.m)
        widths = []
        for target in (0, 0.25, 0.4745, 0.75, 1, 0.75, 0.4745, 0.25, 0):
            for _ in range(round(1.5 / self.m.opt.timestep)):
                step(self.m, d, HOME, target)
            mj.mj_forward(self.m, d)
            widths.append(1000 * measure_jaws(self.m, d)[0])
        self.assertTrue(np.all(np.diff(widths[:5]) < 0))
        np.testing.assert_allclose(widths, widths[::-1], atol=0.1)
        self.assertFalse(d.warning.number.any())

    def test_detect_tcp_offset(self):
        self.m.site("tcp").pos[0] += 0.005
        with self.assertRaisesRegex(AssertionError, "tcp FK mismatch"):
            check_kinematics(self.m, URDF)

    def test_detect_joint_sign(self):
        self.m.joint("joint_2").axis[:] *= -1
        with self.assertRaisesRegex(AssertionError, "flange FK mismatch"):
            check_kinematics(self.m, URDF)

    def test_detect_wrong_torque(self):
        self.m.actuator("joint_3").forcerange[:] = [-250, 250]
        with self.assertRaisesRegex(AssertionError, "torque range"):
            check_kinematics(self.m, URDF)

    def test_detect_missing_table_contacts(self):
        table = self.m.geom("worktop")
        table.contype[0] = 0
        table.conaffinity[0] = 0
        with self.assertRaisesRegex(AssertionError, "Missing worktop collision"):
            check_contacts(self.m)
