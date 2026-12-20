"""Stateful command bounds, post-forward timing and CP4 physical event handling."""

from dataclasses import replace
import json
from pathlib import Path
import unittest

import numpy as np

from telepix.build import HOME
from telepix.control import MAX_ACCEL, MAX_SPEED, PERIOD
from telepix.cp4_control import CP4Judge, Controller, MotionLimiter
from telepix.events import EventJudge, _Sample
from telepix.task import make_model, reset_task


OPEN = np.r_[HOME, 0.]
CP2 = Path(__file__).resolve().parents[1] / "results/cp2"


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()

    def controller(self, **kwargs):
        c = Controller(self.model, reset_task(self.model), **kwargs)
        c.warmup()
        return c

    def test_velocity_is_continuous_across_four_action_blocks_and_reversal(self):
        limiter = MotionLimiter(self.model)
        sent = [OPEN]
        for direction in [1.] * 12 + [-1.] * 24:
            sent.append(limiter.apply(OPEN + [direction, 0., 0., 0., 0., 0., 0.]))
        v = np.diff(sent, axis=0)[:, 0] / PERIOD
        np.testing.assert_allclose(v[:10], np.arange(1, 11) * .06)
        self.assertAlmostEqual(v[11], .60)
        self.assertAlmostEqual(v[12], .54)
        self.assertAlmostEqual(v[-1], -.60)
        self.assertLessEqual(abs(np.diff(v)).max() / PERIOD, MAX_ACCEL + 1e-10)
        self.assertLessEqual(abs(v).max(), MAX_SPEED + 1e-10)
        self.assertEqual(limiter.summary()["max_consecutive"], 36)

    def test_all_axes_brake_before_both_limits(self):
        limiter = MotionLimiter(self.model)
        for sign, bound in ((1., limiter.upper), (-1., limiter.lower)):
            for _ in range(500):
                target = limiter.applied.copy()
                target[:6] += sign
                current = limiter.apply(target)
                self.assertTrue((current[:6] >= limiter.lower).all())
                self.assertTrue((current[:6] <= limiter.upper).all())
            np.testing.assert_allclose(current[:6], bound, atol=1e-10, rtol=0)
            np.testing.assert_allclose(limiter.velocity, 0., atol=1e-10)
        stats = limiter.summary()
        self.assertLessEqual(stats["peak_speed_rad_s"], MAX_SPEED + 1e-10)
        self.assertLessEqual(stats["peak_accel_rad_s2"], MAX_ACCEL + 1e-10)

    def test_closure_range_slew_and_counter_reset(self):
        limiter = MotionLimiter(self.model)
        goals = [limiter.apply(np.r_[HOME, x])[6] for x in ([2.] * 15 + [-1.] * 15)]
        self.assertEqual((min(goals), max(goals)), (0., 1.))
        self.assertLessEqual(abs(np.diff(goals)).max(), .08 + 1e-12)
        limiter.apply(OPEN)
        limiter.apply(np.r_[HOME, .5])
        stats = limiter.summary()
        self.assertEqual(stats["axis_limited"], [0]*6 + [31])
        self.assertEqual(stats["max_consecutive"], 30)
        self.assertEqual(stats["fraction"], 31/32)

    def test_small_inversion_merged_and_infeasible_interval_rejected(self):
        limiter = MotionLimiter(self.model)
        limiter.applied[0] = limiter.upper[0]
        limiter.velocity[0] = .06 + 1e-14
        limiter.apply(limiter.applied.copy())
        self.assertAlmostEqual(limiter.velocity[0], 0.)
        c = self.controller()
        c.limiter.applied[0] = c.limiter.upper[0]
        c.limiter.velocity[0] = .2
        self.assertIsNone(c.advance(c.applied))
        self.assertEqual(c.stop_reason, "control_failed")
        self.assertEqual(c.ticks, 300)

    def test_bad_requests_fail_before_integration(self):
        for value in (np.r_[HOME, np.nan], np.r_[HOME, np.inf], OPEN[:6],
                      OPEN.reshape(1, 7), OPEN + [0, 0, 0, -np.pi, 0, 0, 0]):
            with self.subTest(request=value):
                c = self.controller()
                self.assertIsNone(c.advance(value))
                self.assertTrue(c.done)
                result = c.finish()
                self.assertEqual(result["failure"], "control_failed")
                self.assertEqual(result["elapsed_ms"], 300)
                self.assertTrue(result["invalid_request"])
                self.assertEqual(result["limiter"]["commands"], 0)
                json.dumps(result, allow_nan=False)

    def test_warmup_first_goal_and_clean_restart(self):
        observed = []
        c = Controller(self.model, reset_task(self.model),
                       on_tick=lambda d, j: observed.append((round(1000*d.time), j._ticks)))
        with self.assertRaises(RuntimeError):
            c.advance(OPEN)
        c.warmup()
        self.assertEqual(c.judge.events_ms, {"settled": 300})
        with self.assertRaises(RuntimeError):
            c.warmup()
        request = OPEN + [.1, 0, 0, 0, 0, 0, 1]
        goal = c.advance(request)
        self.assertEqual(observed, [(i, i) for i in range(1, 351)])
        self.assertAlmostEqual(goal[0], .003)
        self.assertAlmostEqual(goal[6], .08)
        goal[:] = 0.
        self.assertAlmostEqual(c.applied[0], .003)
        c.abort("inference_failed", "model exception")
        self.assertEqual(c.finish()["failure"], "inference_failed")
        fresh = self.controller()
        np.testing.assert_array_equal(fresh.applied, OPEN)
        np.testing.assert_array_equal(fresh.limiter.velocity, 0.)
        self.assertEqual(fresh.limiter.commands, 0)

    def test_timeout_allows_last_two_commands(self):
        c = self.controller()
        for _ in range(73 * 4):
            c.advance(OPEN)
        self.assertEqual(c.ticks, 14900)
        c.advance(OPEN)
        self.assertFalse(c.done)
        c.advance(OPEN)
        self.assertTrue(c.done)
        self.assertEqual(c.ticks, 15000)
        self.assertEqual(c.stop_reason, "timeout")
        self.assertEqual(c.finish()["limiter"]["commands"], 294)
        with self.assertRaises(RuntimeError):
            c.advance(OPEN)

    def test_immediate_failure_during_interval(self):
        def corrupt_next_tick(data, judge):
            if judge._ticks == 306:
                data.qfrc_applied[0] = 1.

        c = self.controller(on_tick=corrupt_next_tick)
        c.advance(OPEN)
        self.assertEqual(c.stop_reason, "unstable")
        self.assertEqual(c.ticks, 307)
        self.assertEqual(c.finish()["elapsed_ms"], 307)

    def test_cp2_replay_stops_on_first_success_and_open_control_fails(self):
        for folder in (CP2, CP2 / "open_gripper"):
            with self.subTest(folder=folder):
                expected = json.loads((folder / "case_01.json").read_text())
                with np.load(folder / "case_01.npz", allow_pickle=False) as trace:
                    goals = trace["action"][6:].astype(np.float32)
                c = self.controller()
                for a in goals:
                    if c.done:
                        break
                    np.testing.assert_array_equal(c.advance(a), a)
                result = c.finish()
                self.assertEqual(result["success"], expected["success"])
                self.assertEqual(result["failure"], expected["failure"])
                self.assertEqual(result["limiter"]["limited"], 0)
                if result["success"]:
                    self.assertEqual(c.ticks, result["events_ms"]["seated"])
                    self.assertLess(c.ticks, expected["duration_s"] * 1000)
                    self.assertNotEqual(c.ticks % 50, 0)
                    self.assertEqual(result["stable_ms"], 500)
                    with self.assertRaises(RuntimeError):
                        c.advance(OPEN)
                else:
                    self.assertEqual(c.ticks, 4700)

    def test_partial_release_regrasp_withdrawal_then_drop(self):
        # Synthetic sensor readings expose the old latch with no physical state edits.
        table = _Sample(0., .042, np.array([0., 0., .042]), .28, 0., .085, 0., 0., True, False, False)
        grip = replace(table, gap=.046, left=5., right=5., touching=True)
        high = replace(grip, on_table=False, tip_z=.100, tcp_z=.142)
        deep = replace(high, tip_z=.005, tcp_z=.047, radial=0.)
        rebound = replace(deep, left=0., tip_z=.0052)
        withdraw = replace(deep, tip_z=.016, tcp_z=.058)
        opened = replace(withdraw, gap=.055, left=0., right=0., touching=False)
        seated = replace(opened, tip_z=.004, tcp_z=.09, support=True)
        samples = [(table, 300), (grip, 100), (high, 1000), (deep, 1), (rebound, 1),
                   (deep, 1), (withdraw, 1), (opened, 1), (seated, 500)]
        for cls in (EventJudge, CP4Judge):
            judge = cls(self.model)
            for sample, count in samples:
                for _ in range(count):
                    if judge.failure:
                        break
                    judge._ticks += 1
                    judge._assess(sample)
            if cls is EventJudge:
                self.assertTrue(judge.success, "Frozen CP3 behavior changed")
            else:
                self.assertFalse(judge.success)
                self.assertEqual(judge.failure, "release_failed")
