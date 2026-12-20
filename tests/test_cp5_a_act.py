"""ACT comparison totals use complete paired windows and actual board positions."""
import unittest

import numpy as np

from telepix.phase2.cp5_a_plan import HIGH
from telepix.phase2.cp5_observe import signed
from tools.cp5_a_act import DURATION, outcome, pairs, single


def trial(variant, dy, final_y, actual_z=HIGH, *, complete=True, limit_delta=None):
    y = {"minus": -dy, "center": 0., "plus": dy}[variant]
    t = np.zeros((DURATION, 17))
    t[:, 11], t[:, 14], t[:, 13] = HIGH, 46.8, y
    start = t[0].copy()
    t[:, 10] = np.linspace(0, final_y, DURATION)
    t[:, 11] = np.linspace(HIGH, actual_z, DURATION)
    end = t[-1]
    goal = outcome(start, end[9:12], end[12:15])
    applied = goal if limit_delta is None else outcome(
        start, np.array([0, limit_delta, actual_z]), end[12:15])
    move = outcome(start, end[9:12], end[12:15], t)
    return dict(placement_id="p", variant=variant, radius_mm=dy, y_label=signed(y),
                measured=move, teacher=move, requested=goal, applied=applied,
                complete=complete, failure=None, limited=0)


class AlignmentDiagnostics(unittest.TestCase):
    def test_center_hold_and_early_descent(self):
        a = trial("center", 0, .05)
        self.assertEqual(single([a])["measured"]["direction_n"], 0)
        self.assertEqual(single([a])["measured"]["held_y"], 1)
        b = trial("center", 0, .25, HIGH - 1)
        self.assertEqual(single([b])["measured"]["below_while_misaligned"], 1)
        self.assertEqual(single([b])["measured"]["held_y"], 0)

    def test_match_and_limited_command(self):
        a = trial("minus", 1, -.8)
        b = trial("plus", 1, .2, limit_delta=-.1)
        result = pairs([a, b])
        self.assertEqual(result["requested"]["both_reduced_y"], 1)
        self.assertEqual(result["applied"]["both_reduced_y"], 0)
        self.assertEqual(result["lost_after_limiter"], ["p"])
        self.assertEqual(result["measured"]["median_y_difference_mm"], 1.)
        with self.assertRaises(ValueError):
            pairs([a, a, b])

    def test_overshoot_separate_from_direction(self):
        a = trial("minus", 1, -2.5)
        b = trial("plus", 1, .5)
        result = pairs([a, b])["measured"]
        self.assertEqual(result["both_same_direction_y"], 1)
        self.assertEqual(result["both_reduced_y"], 0)

    def test_missing_or_truncated_half(self):
        a = trial("minus", 2, -1)
        b = trial("plus", 2, 1, complete=False)
        self.assertEqual(pairs([a, b])["complete"], 0)
        self.assertEqual(pairs([a])["complete"], 0)
        self.assertEqual(single([a, b])["complete"], 1)
        self.assertEqual(single([b])["complete"], 0)

