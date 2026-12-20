"""CP2 planner and servo tests. No integrator runs for invalid or colliding poses."""

import unittest

import mujoco as mj
import numpy as np

from telepix.build import HOME
from telepix.control import PERIOD, interpolate
from telepix.ik import PlanError, check_collisions, check_path, plan
from telepix.robot import load_model, reset, step
from telepix.task import CENTER, make_model, reset_task


class PlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()

    def test_interpolation_timing(self):
        q0 = HOME
        q1 = HOME + 0.001 * np.arange(6)
        batch = list(interpolate(q0, q1, 0.25, 0.5))
        self.assertEqual(len(batch), 50)
        for i, (q, closure, rate) in enumerate(batch):
            np.testing.assert_allclose(q, q0 + i * (q1 - q0) / 50)
            self.assertAlmostEqual(closure, 0.25 + i * 0.005)
            np.testing.assert_allclose(rate, 20 * (q1 - q0))
        np.testing.assert_allclose(q + rate * 0.001, q1)

    def test_complete_path_and_early_retreat(self):
        xy = (0.54, -0.19)
        m = self.model
        d = reset_task(m, xy)
        before = d.qpos.copy()
        paths = plan(m, d, xy)
        np.testing.assert_array_equal(d.qpos, before)
        self.assertEqual(d.time, 0)
        goals = {
            "approach": (40, *xy, 0.14416),
            "descend": (24, *xy, 0.04216),
            "lift": (24, *xy, 0.14416),
            "transfer": (48, 0.6, 0.14, 0.14416),
            "align": (20, 0.6, 0.14, 0.08016),
            "insert": (33, 0.6, 0.14, 0.04716),
            "retreat": (22, 0.6, 0.14, 0.14416),
        }
        self.assertEqual(list(paths), list(goals))
        previous = HOME
        for phase, (n, *goal) in goals.items():
            q = paths[phase]
            self.assertEqual(q.shape, (n + 1, 6))
            np.testing.assert_array_equal(q[0], previous)
            self.assertLess(abs(q[:, 3] - np.pi).max(), 0.01)
            self.assertLess(abs(np.diff(q, axis=0)).max() / PERIOD, 0.6)
            self.assertLess(abs(np.diff(q, n=2, axis=0)).max() / PERIOD**2, 1.2)
            previous = q[-1]
            d.qpos[:6] = previous
            mj.mj_fwdPosition(m, d)
            np.testing.assert_allclose(d.site("tcp").xpos, goal, atol=1e-6)
            np.testing.assert_allclose(d.site("tcp").xmat.reshape(3, 3),
                                       np.diag([1, -1, -1]), atol=1e-5)
        # Releasing at waypoint 29 skips the final approach to full depth.
        early = np.vstack((paths["insert"][29], paths["retreat"][2:]))
        check_path(m, d, early, "retreat")
        np.testing.assert_array_equal(d.qpos[:6], previous)

    def test_unloaded_approach_tracking(self):
        m = load_model()
        d = reset(m)
        path = plan(m, d, CENTER)["approach"]
        for a, b in zip(path[:-1], path[1:]):
            for args in interpolate(a, b, 0, 0):
                step(m, d, *args)
                self.assertEqual(d.ncon, 0)
        mj.mj_forward(m, d)
        np.testing.assert_allclose(d.site("tcp").xpos, [*CENTER, 0.14416], atol=1e-3)
        self.assertAlmostEqual(d.time, 2.0)
        self.assertFalse(d.warning.number.any())

    def test_unreachable_and_nonfinite_targets(self):
        d = reset_task(self.model)
        for xy in [(3.0, 2.0), (np.nan, 0.0)]:
            with self.assertRaises(PlanError) as caught:
                plan(self.model, d, xy)
            self.assertEqual(caught.exception.code, "ik_failed")

    def test_no_silent_clipping(self):
        d = reset_task(self.model)
        for delta, label in ((-2 * np.pi, "discontinuity"), (0.1, "rad/s"),
                             (0.01, "rad/s^2"), (np.pi - 0.01, "margin")):
            q = HOME.copy()
            q[3] += delta
            with self.assertRaises(PlanError) as caught:
                check_path(self.model, d, [HOME, q])
            self.assertEqual(caught.exception.code, "path_limit")
            self.assertIn(label, str(caught.exception))

    def test_retiming_shares_one_budget(self):
        m = self.model
        d = reset_task(m)
        # Stress cases beyond the nominal pickup region, solved without rollouts.
        phases = plan(m, d, (0.54, -0.36))
        self.assertGreater(len(phases["approach"]), 41)
        self.assertGreater(len(phases["transfer"]), 49)
        self.assertLessEqual(sum(len(p) - 1 for p in phases.values()), 211 + 18)
        for path in phases.values():
            self.assertLessEqual(abs(np.diff(path, axis=0)).max() / PERIOD, 0.6)
            self.assertLessEqual(abs(np.diff(path, n=2, axis=0)).max() / PERIOD**2, 1.2)
        with self.assertRaisesRegex(PlanError, "15 s budget") as caught:
            plan(m, d, (0.54, -0.45))
        self.assertEqual(caught.exception.code, "path_limit")
        self.assertEqual(d.time, 0)

    def test_collision_between_clear_endpoints(self):
        m = load_model()
        d = reset(m)
        end = np.deg2rad([-55, 50.8, 88.3, 152.3, -48.8, -58.4])
        for q in (HOME, end):
            d.qpos[:6] = q
            mj.mj_fwdPosition(m, d)
            self.assertEqual(d.ncon, 0)
        # Isolate the collision check from the speed test on this long segment.
        with self.assertRaises(PlanError) as caught:
            check_collisions(m, d, [HOME, end], "probe")
        self.assertEqual(caught.exception.code, "collision")
        self.assertIn("worktop", str(caught.exception))
