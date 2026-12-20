"""CP2 integration tests spanning the solver, servo, metrics and saved actions."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from telepix.build import HOME
from telepix.control import PERIOD, MAX_ACCEL, MAX_SPEED
from telepix.expert import STAGES, run_episode
from telepix.replay_cp2 import replay
from telepix.task import make_model, PLACEMENTS
from telepix.validate_cp2 import evaluate, save_trial


class AssemblyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()
        cls.good = run_episode(cls.model, PLACEMENTS[-1])
        cls.open = run_episode(cls.model, grip=0.0)

    def test_complete_motion_and_early_release(self):
        r = self.good.report
        self.assertTrue(r["success"], r["detail"])
        self.assertEqual(tuple(s["stage"] for s in r["stages"]), STAGES)
        self.assertLessEqual(r["duration_s"], 15)
        m = r["metrics"]
        self.assertGreaterEqual(m["peak_lift_mm"], 100)
        self.assertEqual(m["held_ms"], 1000)
        self.assertLessEqual(m["max_slip_mm"], 1)
        self.assertGreaterEqual(m["release_depth_mm"], 23)
        self.assertGreaterEqual(m["retreat_mm"], 30)
        self.assertGreaterEqual(m["stable_ms"], 500)
        self.assertGreaterEqual(m["support_ms"], 100)
        self.assertAlmostEqual(m["socket_force_N"], 0.1 * 9.81, delta=.03)
        self.assertAlmostEqual(m["depth_mm"], 24, delta=1)
        self.assertLessEqual(m["radial_mm"], 3)
        self.assertLessEqual(m["tilt_deg"], 3)
        frames = self.good.frames
        released = next(i for i, frame in enumerate(frames) if frame.stage == "release")
        self.assertLess(frames[released - 1].depth, .023)
        self.assertGreaterEqual(frames[released].depth, .023)
        targets = np.vstack([HOME] + [f.action[:6] for f in frames[:-1]])
        velocity = np.diff(targets, axis=0) / PERIOD
        self.assertLessEqual(abs(velocity).max(), MAX_SPEED)
        self.assertLessEqual(abs(np.diff(velocity, axis=0) / PERIOD).max(), MAX_ACCEL)

    def test_no_grasp_is_not_a_success(self):
        r = self.open.report
        self.assertFalse(r["success"])
        self.assertEqual((r["last_stage"], r["failure"]), ("grasp", "grasp_failed"))
        self.assertLess(r["metrics"]["peak_lift_mm"], 1.0)
        self.assertEqual(r["metrics"]["held_ms"], 0)

    def test_saved_actions_reproduce_live_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_trial(Path(tmp), "trial", self.good)
            row = replay(self.model, Path(tmp) / "trial.json")
            self.assertEqual(row["states"], row["actions"] + 1)
            self.assertEqual(row["actions"], round(self.good.report["duration_s"] / PERIOD))
            self.assertLessEqual(row["max_abs_qpos_error"], 1e-8)

    def test_failed_attempts_remain_in_denominator(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "telepix.validate_cp2.run_episode", side_effect=[self.open, self.good]
        ) as attempt, patch("builtins.print"):
            summary = evaluate(self.model, [1, 10], Path(tmp))
            self.assertEqual([c.args[1] for c in attempt.call_args_list], [PLACEMENTS[0], PLACEMENTS[-1]])
            self.assertEqual((summary["attempts"], summary["successes"]), (2, 1))
            self.assertEqual(summary["rate"], 0.5)
            self.assertEqual(summary["cases"][0]["failure"], "grasp_failed")
            self.assertTrue((Path(tmp) / "case_01.npz").is_file())
            with self.assertRaises(ValueError):
                evaluate(self.model, [1, 1], Path(tmp))
