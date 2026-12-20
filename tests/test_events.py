"""Independent event boundaries and physical replays of frozen CP2 commands."""

from dataclasses import replace
import json
from pathlib import Path
import unittest

import mujoco as mj
import numpy as np

from telepix.build import HOME
from telepix.control import interpolate
from telepix.events import EventJudge, _Sample
from telepix.robot import step
from telepix.task import make_model, reset_task


ORIGINALS = Path(__file__).resolve().parents[1] / "results" / "cp2"
TABLE = _Sample(0., .042, np.array([0., 0., .042]), .28, 0., .085, 0., 0., True, False, False)
GRIP = replace(TABLE, gap=.044, left=5., right=5., touching=True)
LIFT = replace(GRIP, on_table=False, tip_z=.100, tcp_z=.142)
DEEP = replace(LIFT, tip_z=.005, tcp_z=.047, radial=.003)
OPEN = replace(DEEP, left=0., right=0., touching=False, gap=.055)
END = replace(OPEN, tip_z=.004, tcp_z=.077, tilt=3., support=True)


def feed(judge, sample, ticks=1):
    """Feed synthetic physical samples without running a planner or control policy."""
    for _ in range(ticks):
        if judge.failure:
            break
        judge._ticks += 1
        judge._assess(sample)


class EventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model()

    def replay(self, folder):
        trial = json.loads((folder / "case_01.json").read_text())
        with np.load(folder / "case_01.npz", allow_pickle=False) as trace:
            actions = trace["action"]
        data = reset_task(self.model, trial["xy_m"])
        judge = EventJudge(self.model)
        prev = np.r_[HOME, 0.]
        for action in actions:
            for args in interpolate(prev[:6], action[:6], prev[6], action[6]):
                step(self.model, data, *args)
                mj.mj_forward(self.model, data)
                judge.update(data)
            prev = action
        report = judge.finish()
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["success"], trial["success"])
        self.assertEqual(report["failure"], trial["failure"])
        self.assertEqual(report["elapsed_ms"], round(1000 * trial["duration_s"]))
        return report["events_ms"]

    def test_original_commands_without_stage_labels(self):
        events = self.replay(ORIGINALS)
        self.assertEqual(list(events), ["settled", "grasp", "liftoff", "lift", "hold",
                                        "insert", "depth23", "release", "retreat", "seated"])
        self.assertEqual(sorted(events.values()), list(events.values()))
        self.assertGreaterEqual(events["hold"] - events["lift"], 999)
        self.assertGreaterEqual(events["seated"] - events["retreat"], 499)

    def test_original_open_gripper_control(self):
        self.assertEqual(self.replay(ORIGINALS / "open_gripper"), {"settled": 300})

    def warm(self):
        judge = EventJudge(self.model)
        feed(judge, TABLE, 300)
        self.assertEqual(judge.events_ms, {"settled": 300})
        return judge

    def held(self):
        judge = self.warm()
        feed(judge, GRIP, 100)
        feed(judge, LIFT, 1000)
        self.assertIn("hold", judge.events_ms)
        return judge

    def released(self):
        judge = self.held()
        feed(judge, DEEP)
        feed(judge, OPEN)
        self.assertIn("release", judge.events_ms)
        return judge

    def test_both_pad_forces_and_gap_for_100_consecutive_ticks_before_liftoff(self):
        for bad in (dict(left=4.99), dict(right=4.99), dict(gap=.0439), dict(gap=.0471)):
            with self.subTest(bad=bad):
                judge = self.warm()
                feed(judge, GRIP, 100)
                feed(judge, replace(GRIP, **bad))
                feed(judge, GRIP, 99)
                feed(judge, LIFT)
                self.assertEqual(judge.failure, "grasp_failed")

    def test_continuous_hold_and_last_valid_grasp_reference(self):
        judge = self.warm()
        feed(judge, replace(GRIP, relative=GRIP.relative + .002), 100)
        feed(judge, GRIP)
        feed(judge, LIFT, 999)
        feed(judge, replace(LIFT, tip_z=.0999))
        feed(judge, LIFT, 999)
        self.assertNotIn("hold", judge.events_ms)
        feed(judge, LIFT)
        self.assertIn("hold", judge.events_ms)
        feed(judge, replace(LIFT, relative=LIFT.relative + [.001, 0., 0.]))
        self.assertIsNone(judge.failure)
        feed(judge, replace(LIFT, relative=LIFT.relative + [.00101, 0., 0.]))
        self.assertEqual(judge.failure, "slip")

    def test_return_to_table_and_loss_of_bilateral_contact(self):
        judge = self.held()
        feed(judge, TABLE)
        self.assertEqual(judge.failure, "drop")
        judge = self.held()
        feed(judge, replace(LIFT, left=0.), 49)
        self.assertIsNone(judge.failure)
        feed(judge, replace(LIFT, left=0.))
        self.assertEqual(judge.failure, "drop")

    def test_opening_early_or_off_axis_cannot_pass(self):
        for bad in (dict(tip_z=.013), dict(tip_z=.0051), dict(radial=.0031), dict(right=0.)):
            with self.subTest(bad=bad):
                judge = self.held()
                feed(judge, replace(DEEP, **bad))
                feed(judge, OPEN)
                feed(judge, END, 500)
                self.assertEqual(judge.failure, "release_failed")
                self.assertFalse(judge.success)
        judge = self.held()
        feed(judge, DEEP)
        feed(judge, replace(DEEP, tip_z=.030))
        feed(judge, OPEN)
        self.assertEqual(judge.failure, "release_failed")

    def test_stability_and_actual_shoulder_support(self):
        for bad in (dict(tcp_z=.0769), dict(tip_z=.0051), dict(tip_z=.0029),
                    dict(radial=.0031), dict(tilt=3.01)):
            with self.subTest(bad=bad):
                judge = self.released()
                feed(judge, END, 499)
                feed(judge, replace(END, **bad))
                feed(judge, END, 499)
                self.assertFalse(judge.success)
                feed(judge, END)
                self.assertTrue(judge.success)
        judge = self.released()
        feed(judge, replace(END, support=False), 401)
        feed(judge, END, 99)
        self.assertFalse(judge.success)
        feed(judge, END)
        self.assertTrue(judge.success)
        feed(judge, replace(END, touching=True))
        self.assertFalse(judge.success)
        self.assertEqual(judge.failure, "release_failed")

    def test_still_held_is_not_a_release(self):
        for bad in (dict(touching=True), dict(gap=.0549)):
            judge = self.held()
            feed(judge, DEEP)
            feed(judge, replace(OPEN, **bad), 500)
            self.assertNotIn("release", judge.events_ms)
            self.assertEqual(judge.finish()["failure"], "release_failed")

    def test_invalid_tick_or_joint_state(self):
        for event, failure in (("timeout", "timeout"), ("gap", "unstable"),
                               ("force", "unstable"), ("joint", "path_limit"),
                               ("speed", "path_limit"), ("teleport", "unstable")):
            with self.subTest(event=event):
                judge = EventJudge(self.model)
                data = reset_task(self.model)
                for k in range(2):
                    step(self.model, data, HOME, 0.)
                    if k == 1:
                        if event == "timeout":
                            data.time = 15.001
                        elif event == "gap":
                            data.time += .001
                        elif event == "joint":
                            data.qpos[0] = 7.
                        elif event == "speed":
                            data.qvel[0] = 4.
                        elif event == "teleport":
                            data.joint("peg_free").qpos[2] += .02
                        else:
                            data.qfrc_applied[0] = 1.
                    mj.mj_forward(self.model, data)
                    judge.update(data)
                self.assertEqual(judge.failure, failure)
