"""Regression tests for Recovery A stage order and physical gates."""
import unittest

import numpy as np

from telepix.control import PlanError, STEPS
from telepix.phase2.cp5_a_plan import (
    HIGH, OPEN_MM, QUERY_STEPS, StagedExpert, check_center, check_clearance, coarse_goal,
)
from telepix.phase2.cp5_sources import PARENTS
from telepix.phase2.replay import restore


class StagedContracts(unittest.TestCase):
    def test_coarse_only_outside_four_mm(self):
        tcp = np.array([2., 3.])
        for offset in ((0., 0.), (-4., 4.), (4., 4.), (-.01, 1.)):
            self.assertIsNone(coarse_goal(tcp, tcp+offset))
        for offset in ((4.01, 0.), (1., 5.), (-8., -5.), (36., -20.)):
            goal = coarse_goal(tcp, tcp+offset)
            scale = 1.5 / np.max(np.abs(offset))
            np.testing.assert_allclose(tcp + offset - goal, np.multiply(offset, scale))
        with self.assertRaises(PlanError):
            coarse_goal(tcp, [0., np.nan])

    def test_every_tick_meets_height_and_gap(self):
        rows = np.zeros((STEPS, 17))
        rows[:, 1] = OPEN_MM
        rows[:, 11] = HIGH
        check_clearance(rows)
        for col, value in ((1, OPEN_MM - .1), (11, HIGH - .4), (11, HIGH + .4)):
            bad = rows.copy()
            bad[34, col] = value
            with self.assertRaises(PlanError):
                check_clearance(bad)

    def test_single_tick_misalignment_prevents_descent(self):
        rows = np.zeros((STEPS, 17))
        rows[:, 9:11] = (.2, -.2)
        self.assertEqual(check_center(rows), .2)
        for col, value in ((9, .201), (10, -.201), (10, np.nan)):
            bad = rows.copy()
            bad[10, col] = value
            with self.assertRaises(PlanError):
                check_center(bad)


@unittest.skipUnless((PARENTS/"raw").exists(), "requires local ACT evaluation")
class StagedRollouts(unittest.TestCase):
    def test_query_boundaries_and_complete_paths(self):
        for pid, ms, coarse in (("train_20_01", 3100, True), ("train_19_00", 3300, False)):
            with self.subTest(pid=pid):
                sim = restore(PARENTS, "act_" + pid, ms)
                expert = StagedExpert(sim)
                with self.assertRaises(PlanError):
                    expert.clearance()
                with self.assertRaises(PlanError):
                    expert.center()
                self.assertEqual(sim.ms, ms)
                result = expert.run()
                self.assertTrue(result["success"])
                self.assertEqual(result["limiter"]["limited"], expert.before)
                self.assertLessEqual(result["elapsed_ms"], 18000)
                self.assertGreaterEqual(result["strict_ms"], 1000)
                self.assertLessEqual(result["max_verify_error_mm"], .05)
                phases = [stage for stage, _ in expert.commands]
                self.assertEqual("coarse" in phases, coarse)
                self.assertEqual(expert.metrics["used_coarse"], coarse)
                order = ["brake", "clear", *(["coarse"] if coarse else []), "fine",
                         "descend", "close", "grasp", "lift", "hold", "transfer", "verify"]
                indices = [phases.index(s) for s in order]
                self.assertEqual(indices, sorted(indices))
                for label in ("coarse", "fine", "descend"):
                    if label == "coarse" and not coarse:
                        continue
                    i = phases.index(label)
                    self.assertEqual(i % QUERY_STEPS, 0)
                    if label != "descend":
                        self.assertGreaterEqual(phases.count(label), QUERY_STEPS)
                        self.assertEqual(phases.count(label) % QUERY_STEPS, 0)
                self.assertEqual(expert.metrics["align_start_ms"],
                                 ms + STEPS * phases.index(order[2]))
                self.assertLessEqual(expert.metrics["max_descend_xy_mm"], .2)
                self.assertLessEqual(expert.metrics["max_align_z_error_mm"], .3)

