"""Solar assembly event boundaries and replay with no phase labels or ACT."""

from dataclasses import replace
import json
import unittest

import mujoco as mj
import numpy as np

from telepix.build import HOME
from telepix.control import interpolate
from telepix.phase2.bench import SOLAR, SOURCE, TARGET, make_bench
from telepix.phase2.judge import EVENTS, TELEMETRY, SolarJudge, _Reading
from telepix.phase2.trial import commands
from telepix.robot import reset, step


START = _Reading(np.r_[SOURCE, SOLAR.pickup], np.r_[SOURCE, 52.], np.zeros(3),
                 85., 0., 0., True, False, 0., 0., 240.)
GRASP = replace(START, left=1., right=1., gap=83., touching=True)
HIGH = replace(GRASP, part=GRASP.part + [0, 0, 50.], stand=False)
SEAT = replace(HIGH, part=np.r_[TARGET, SOLAR.goal], tcp=np.r_[TARGET, 52.],
               support=.25, error=.05)
OPEN = replace(SEAT, touching=False, left=0., right=0., gap=85.)
AWAY = replace(OPEN, tcp=OPEN.tcp + [0, 0, 30.])


def feed(judge, sample, count=1):
    """Inject measurements to test exact thresholds separately from dynamics."""
    for _ in range(count):
        if judge.failure:
            return
        judge._ticks += 1
        judge._assess(sample)


class SolarEvents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_bench(SOLAR, meshes=False, rail_height=-3)

    def warm(self):
        judge = SolarJudge(self.model)
        feed(judge, START, 300)
        self.assertEqual(judge.events_ms, {"settled": 300})
        return judge

    def held(self):
        judge = self.warm()
        feed(judge, GRASP, 100)
        feed(judge, HIGH, 1000)
        self.assertIn("hold", judge.events_ms)
        return judge

    def opened(self):
        judge = self.held()
        feed(judge, SEAT)
        feed(judge, OPEN)
        self.assertIn("release", judge.events_ms)
        return judge

    def test_no_grasp_without_100_consecutive_ms(self):
        for pad in ("left", "right"):
            judge = self.warm()
            feed(judge, GRASP, 99)
            feed(judge, replace(GRASP, **{pad: 0.}))
            feed(judge, GRASP, 99)
            feed(judge, HIGH)
            self.assertEqual(judge.failure, "no_grasp")
            self.assertEqual(judge.finish()["first_missing_event"], "grasp")
        self.assertEqual(self.warm().finish()["failure"], "no_grasp")

    def test_lift_duration_and_slip_boundaries(self):
        judge = self.warm()
        feed(judge, GRASP, 100)
        feed(judge, HIGH, 999)
        feed(judge, replace(HIGH, part=HIGH.part - [0, 0, .001]))
        feed(judge, HIGH, 999)
        self.assertNotIn("hold", judge.events_ms)
        feed(judge, replace(HIGH, relative=np.array([1., 0., 0.]), tilt=3.))
        self.assertIn("hold", judge.events_ms)
        feed(judge, replace(HIGH, relative=np.array([1.001, 0., 0.])))
        self.assertEqual(judge.failure, "slip")
        for sample in (replace(HIGH, right=0.), replace(HIGH, tilt=3.01)):
            judge = self.held()
            feed(judge, sample)
            self.assertEqual(judge.failure, "slip")

    def test_requires_seating_and_a_single_grasp(self):
        judge = self.held()
        feed(judge, replace(SEAT, support=0.))
        feed(judge, OPEN)
        self.assertEqual(judge.failure, "slip")
        judge = self.held()
        feed(judge, SEAT)
        feed(judge, replace(SEAT, left=0.))
        feed(judge, SEAT)
        self.assertEqual(judge.failure, "release")
        judge = self.held()
        feed(judge, GRASP)
        self.assertEqual(judge.failure, "drop")

    def test_gap_alone_cannot_prove_release(self):
        judge = self.held()
        feed(judge, SEAT)
        # Even while grasped the distance between pads is over 80 mm.
        feed(judge, replace(SEAT, left=0.), 100)
        self.assertNotIn("release", judge.events_ms)
        feed(judge, OPEN)
        feed(judge, replace(AWAY, tcp=AWAY.tcp - [0, 0, .001]), 1000)
        self.assertNotIn("retreat", judge.events_ms)
        feed(judge, AWAY)
        self.assertIn("retreat", judge.events_ms)
        feed(judge, replace(AWAY, touching=True))
        self.assertEqual(judge.failure, "release")

    def test_final_second_distinguishes_support_and_precision(self):
        for change in (dict(support=0.), dict(error=.501), dict(tilt=.501),
                       dict(part=AWAY.part + [0, 0, .101])):
            judge = self.opened()
            feed(judge, AWAY, 999)
            self.assertFalse(judge.success)
            feed(judge, replace(AWAY, **change))
            feed(judge, AWAY, 999)
            self.assertFalse(judge.success)
            feed(judge, AWAY)
            self.assertTrue(judge.success)
        for error, code in ((.05, None), (.0501, "alignment"), (.5, "alignment"),
                            (.5001, "unstable_seat")):
            judge = self.opened()
            feed(judge, replace(AWAY, error=error), 1000)
            report = judge.finish()
            self.assertEqual(report["failure"], code)
            self.assertEqual(report["staged"], error <= .5)
            self.assertEqual(report["max_verify_error_mm"], error)

    def test_continue_checking_last_command_after_success(self):
        judge = self.opened()
        feed(judge, AWAY, 1000)
        self.assertTrue(judge.success)
        first = judge.events_ms["strict"]
        feed(judge, AWAY, 12)
        self.assertEqual(judge.events_ms["strict"], first)
        feed(judge, replace(AWAY, support=0.))
        self.assertFalse(judge.success)
        self.assertEqual(judge.failure, "unstable_seat")

    def test_invalid_physics_and_terminal_reason(self):
        for fault, code in (("clock", "unstable"), ("external", "unstable"),
                            ("teleport", "jump"), ("limit", "joint_limit")):
            judge = SolarJudge(self.model)
            data = reset(self.model)
            step(self.model, data, HOME, 0.)
            if fault == "clock":
                data.time += .001
            elif fault == "external":
                data.qfrc_applied[0] = 1.
            elif fault == "teleport":
                data.joint("part_free").qpos[1] += .001
            else:
                data.qpos[0] = 10.
            mj.mj_forward(self.model, data)
            judge.update(data)
            self.assertEqual(judge.finish()["failure"], code)
            judge.update(data)
            self.assertEqual(judge.summary()["elapsed_ms"], 1)

    def physical(self, error):
        data = reset(self.model)
        judge = SolarJudge(self.model)
        for _, _, cmd in commands(self.model, SOLAR, (0, 0), error):
            for args in interpolate(*cmd):
                step(self.model, data, *args)
                mj.mj_forward(self.model, data)
                judge.update(data)
                if judge.failure:
                    break
            if judge.failure or judge.success:
                break
        report = judge.finish()
        json.dumps(report, allow_nan=False)
        row = dict(zip(TELEMETRY, judge.telemetry(), strict=True))
        self.assertEqual(len(row), len(TELEMETRY))
        self.assertTrue(np.isfinite(list(row.values())).all())
        self.assertEqual(row["ms"], report["elapsed_ms"])
        offsets = np.array([[row[f"hole_{i}_{a}_mm"] for a in "xy"] for i in range(8)])
        self.assertAlmostEqual(np.linalg.norm(offsets, axis=1).max(), row["error_mm"])
        return report

    def test_unlabelled_trajectory_and_partial_tick(self):
        report = self.physical((0., 0.))
        self.assertTrue(report["success"], report)
        self.assertIsNone(report["first_missing_event"])
        self.assertEqual(report["elapsed_ms"] % 50, 0)
        checkpoints = [report["events_ms"][event] for event in EVENTS]
        self.assertEqual(checkpoints, sorted(checkpoints))
        report = self.physical((1.5, 0.))
        self.assertEqual((report["failure"], report["elapsed_ms"]), ("collision", 3337))


if __name__ == "__main__":
    unittest.main()
