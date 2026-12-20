"""Physics and negative controls for the two CP2 finalists. No ACT or network."""

import unittest
from dataclasses import replace

import mujoco as mj
import numpy as np

from telepix.build import MODEL
from telepix.control import PlanError
from telepix.phase2.bench import OFFSETS, PIN, SOLAR, TARGET, make_bench
from telepix.phase2.scene import hash_file
from telepix.phase2.trial import Monitor, alignment, commands, run
from telepix.robot import reset


class Feasibility(unittest.TestCase):
    def test_batch_and_frame_registration(self):
        self.assertEqual(len(set(OFFSETS)), 10)
        before = hash_file(MODEL)
        for c in (SOLAR, PIN):
            m = make_bench(c, OFFSETS[1], meshes=False)
            self.assertEqual((m.nq, m.nv, m.nu, m.neq), (21, 20, 7, 3))
            self.assertEqual(m.joint("part_free").type[0], mj.mjtJoint.mjJNT_FREE)
            d = reset(m)
            np.testing.assert_allclose(d.body("part").xpos[:2] * 1000, [590, -130])
            np.testing.assert_allclose(d.body("stand").xpos[:2] * 1000, [600, -120])
            np.testing.assert_allclose(d.body("fixture").xpos[:2] * 1000, TARGET)
            self.assertFalse(d.ncon)
        self.assertEqual(hash_file(MODEL), before)

    def test_command_limits_on_wider_xy_grid(self):
        # Kinematics only. This is not a physics or learned-policy trial.
        for c in (SOLAR, PIN):
            m = make_bench(c, meshes=False)
            for dx in (-30, 30):
                for dy in (-30, 30):
                    path = list(commands(m, c, (dx, dy)))
                    self.assertEqual(path[-1][:2], ("verify", True))
                    self.assertTrue(np.isfinite(path[-1][2][1]).all())

    def test_pose_uses_every_hole_and_bore(self):
        p = np.r_[TARGET, SOLAR.goal]
        self.assertAlmostEqual(alignment(p, np.eye(3), SOLAR), 0.0)
        self.assertAlmostEqual(alignment(p + [0, 0.25, 0], np.eye(3), SOLAR), 0.25)
        r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        self.assertGreater(alignment(p, r, SOLAR), 80)
        self.assertEqual(alignment(p, r, PIN), 0)
        self.assertGreater(alignment(p, np.diag([-1, -1, 1]), SOLAR), 100)
        rp = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        self.assertAlmostEqual(alignment(p, rp, PIN), 8.3)

    def test_injected_force_and_jump_rejected(self):
        m = make_bench(SOLAR, meshes=False)
        d = reset(m)
        mon = Monitor(m, SOLAR)
        mon.update(d, "settle")
        d.qfrc_applied[0] = 0.01
        with self.assertRaises(PlanError):
            mon.update(d, "settle")
        d.qfrc_applied[0] = 0.0
        d.joint("part_free").qpos[0] += 0.002
        mj.mj_forward(m, d)
        with self.assertRaisesRegex(PlanError, "discontinuity"):
            mon.update(d, "settle")

    def test_wrong_support_or_duration_fails(self):
        m = make_bench(SOLAR, meshes=False)
        mon = Monitor(m, SOLAR)
        for n in (0, 999):
            mon.stable = n
            with self.assertRaisesRegex(PlanError, "support"):
                mon.boundary(reset(m), "verify")
        mon.stable = 1000
        with self.assertRaisesRegex(PlanError, "nominal center"):
            mon.boundary(reset(m), "verify")

    def test_open_hand_is_not_a_grasp(self):
        r, _ = run(replace(SOLAR, grip=0.0), meshes=False)
        self.assertFalse(r["success"])
        self.assertEqual(r["failure"], "no_grasp")

    def test_early_collision_not_skipped(self):
        r, _ = run(SOLAR, meshes=False, aim_error=(1.5, 0.0))
        self.assertEqual((r["failure"], r["last_stage"]), ("collision", "descend"))

    def test_actually_seated_and_strict_alignment_are_separate(self):
        r, _ = run(SOLAR, meshes=False, aim_error=(0.0, 0.1), rail_height=-3)
        self.assertTrue(r["staged"])
        self.assertEqual(r["failure"], "alignment")
        self.assertGreater(r["final_error_mm"], 0.05)

    def test_unassisted_solar_rollout(self):
        r, frames = run(SOLAR, meshes=False, rail_height=-3)
        self.assertTrue(r["success"], r["detail"])
        self.assertEqual((r["hold_ms"], r["stable_ms"], r["strict_ms"]), (1000, 1000, 1000))
        self.assertTrue(r["supported"])
        self.assertLessEqual(r["max_verify_error_mm"], SOLAR.tolerance)
        self.assertGreater(r["peak_lift_mm"], 50.0)
        self.assertAlmostEqual(frames[-1][1], r["duration_s"])
        self.assertGreater(frames[-1][4], 80)
        self.assertLess(r["max_penetration_mm"], 0.2)

    def test_pin_transport_and_contact_gates(self):
        r, _ = run(PIN, meshes=False)
        self.assertEqual(r["hold_ms"], 1000)
        if r["success"]:
            self.assertTrue(r["supported"])
            self.assertLessEqual(r["max_verify_error_mm"], PIN.tolerance)
            self.assertLessEqual(r["max_penetration_mm"], 0.2)
        else:
            self.assertEqual(r["last_stage"], "seat")
            self.assertIn(r["failure"], ("collision", "penetration", "slip"))


if __name__ == "__main__":
    unittest.main()
