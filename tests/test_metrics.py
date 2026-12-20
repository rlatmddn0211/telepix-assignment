"""CP2 threshold and event-order tests, independent of the expert trajectory."""

import json
import unittest

import mujoco as mj
import numpy as np

from telepix.build import HOME
from telepix.metrics import Metrics
from telepix.robot import measure_jaws, step
from telepix.task import SOCKET, make_model, reset_task


def feed(m, phase, count=1, *, z=.047, slip=0., **readings):
    """Synthetic 1 ms evidence for the judge, without touching simulation state."""
    relative = np.array([slip, 0., .042])
    for field, value in readings.items():
        setattr(m, field, value)
    for _ in range(count):
        if m.failure or m.success:
            break
        m._judge(phase, relative, z)


class JudgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()

    def grasp(self):
        m = Metrics(self.model)
        feed(m, "grasp", 100, gap=.046, left=5., right=5.)
        self.assertTrue(m.grip_ok)
        return m

    def hold(self):
        m = self.grasp()
        feed(m, "lift", lift=.100)
        feed(m, "hold", 1000)
        self.assertTrue(m.held)
        return m

    def release(self):
        m = self.hold()
        feed(m, "insert", depth=.023, radial=.003)
        feed(m, "release", left=0., right=0., gap=.055)
        self.assertTrue(m.inserted and m.released)
        self.assertIsNone(m.failure)
        return m

    def test_grip_force_and_gap_must_pass_together_for_last_100_ms(self):
        for bad in (dict(left=4.99), dict(right=4.99), dict(gap=.0439), dict(gap=.0471)):
            with self.subTest(bad=bad):
                m = self.grasp()
                feed(m, "grasp", **bad)
                feed(m, "grasp", 99, gap=.046, left=5., right=5.)
                self.assertFalse(m.grip_ok)
                feed(m, "lift")
                self.assertEqual(m.failure, "grasp_failed")

    def test_hold_is_consecutive_and_uses_peg_height(self):
        for bad in (dict(lift=.0999), dict(left=0.), dict(right=0.)):
            with self.subTest(bad=bad):
                m = self.grasp()
                feed(m, "lift", lift=.101)
                feed(m, "hold", 999)
                feed(m, "hold", **bad)
                feed(m, "hold", 999, lift=.100, left=5., right=5.)
                self.assertFalse(m.held)
                feed(m, "hold")
                self.assertTrue(m.held)

    def test_transport_contact_loss_and_slip(self):
        m = self.hold()
        feed(m, "transfer", 49, left=0.)
        self.assertIsNone(m.failure)
        feed(m, "transfer")
        self.assertEqual(m.failure, "drop")
        m = self.hold()
        feed(m, "align", slip=.001)
        self.assertIsNone(m.failure)
        feed(m, "insert", slip=.00101)
        self.assertEqual(m.failure, "slip")

    def test_drop_into_socket_cannot_pass(self):
        for case in (dict(depth=.0149), dict(depth=.024, left=0.), dict(depth=.024, radial=.0031)):
            with self.subTest(case=case):
                m = self.hold()
                feed(m, "insert", **case)
                self.assertFalse(m.inserted)
                feed(m, "release", gap=.080, left=0., right=0., radial=0., depth=.024, support=True)
                self.assertEqual(m.failure, "release_failed")
        m = self.hold()
        feed(m, "insert", depth=.015)
        self.assertTrue(m.inserted)
        feed(m, "release", gap=.080)
        self.assertEqual(m.failure, "release_failed")

    def test_still_in_hand_and_insufficient_retreat(self):
        for bad in (dict(gap=.0549), dict(gap=.08, _touching=True)):
            m = self.hold()
            feed(m, "insert", depth=.024)
            feed(m, "release", **bad)
            self.assertFalse(m.released)
            feed(m, "retreat", z=.100)
            self.assertEqual(m.failure, "release_failed")
        m = self.release()
        feed(m, "verify", 500, z=.0769, support=True)
        self.assertFalse(m.success)

    def test_air_rim_partial_and_tilted_seating(self):
        for case in (dict(depth=-.010), dict(depth=0., radial=.020), dict(depth=.0229),
                     dict(depth=.0251), dict(radial=.0031), dict(tilt=3.01)):
            with self.subTest(case=case):
                m = self.release()
                feed(m, "verify", 500, z=.077, support=True, **case)
                self.assertFalse(m.success)
                self.assertEqual(m.stable_ms, 0)

    def test_stability_resets_and_requires_last_100_ms_of_support(self):
        m = self.release()
        feed(m, "retreat", z=.077)
        feed(m, "verify", 499, z=.077, depth=.025, tilt=3., support=True)
        self.assertFalse(m.success)
        feed(m, "verify", z=.077, radial=.004)
        feed(m, "verify", 400, z=.077, radial=.003)
        self.assertFalse(m.success)
        feed(m, "verify", z=.077, support=False)
        feed(m, "verify", 99, z=.077, support=True)
        self.assertEqual(m.stable_ms, 500)
        self.assertFalse(m.success)
        feed(m, "verify", z=.077)
        self.assertTrue(m.success)
        json.dumps(m.summary(), allow_nan=False)

    def test_real_support_requires_handle_normal_on_socket_top(self):
        for offset, supported in ((0., True), (.020, False)):
            m = Metrics(self.model)
            d = reset_task(self.model)
            d.joint("peg_free").qpos[:3] = (SOCKET[0] + offset, SOCKET[1], SOCKET[2] + .002)
            mj.mj_forward(self.model, d)
            for _ in range(500):
                step(self.model, d, HOME, 0.)
            mj.mj_forward(self.model, d)
            m._contacts(d, "verify")
            self.assertIsNone(m.failure)
            self.assertGreater(m.socket_force, 0.)
            self.assertEqual(m.support, supported)

    def test_tick_time_teleportation_and_external_forces(self):
        for event, expected in (("timeout", "timeout"), ("duplicate", "unstable"),
                                ("jump", "unstable"), ("force", "unstable")):
            with self.subTest(event=event):
                m = Metrics(self.model)
                d = reset_task(self.model)
                step(self.model, d, HOME, 0.)
                mj.mj_forward(self.model, d)
                m.update(d, "settle")
                self.assertIsNone(m.failure)
                self.assertAlmostEqual(m.gap, measure_jaws(self.model, d)[0])
                if event != "duplicate":
                    step(self.model, d, HOME, 0.)
                if event == "timeout":
                    d.time = 15.001
                elif event == "jump":
                    d.joint("peg_free").qpos[2] += .01
                elif event == "force":
                    d.xfrc_applied[self.model.body("peg").id, 2] = 1.
                mj.mj_forward(self.model, d)
                m.update(d, "settle")
                self.assertEqual(m.failure, expected)
                self.assertFalse(m.success)
