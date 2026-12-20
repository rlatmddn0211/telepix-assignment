"""Regression checks for CP5 observation-only frozen linear diagnostics."""

import unittest

import numpy as np

from telepix.phase2 import cp5_observe as obs


class ObserveTest(unittest.TestCase):
    def test_groups_are_deterministic_balanced_and_stratified(self):
        ids = [f"p{i:02d}" for i in range(50)]
        rows = [("A_x", (pid, role, ms), "plus" if i < 7 else "minus")
                for i, pid in enumerate(ids) for role, ms in [("policy", 2100), ("expert", 2900)]]
        folds = obs.split_groups(ids, [rows])
        self.assertEqual(obs.split_groups(reversed(ids), [rows[::-1]]), folds)
        self.assertEqual({folds[k] for k in ids[:7]}, set(range(5)))
        self.assertTrue(all(list(folds.values()).count(k) == 10 for k in range(5)))

    def test_same_position_duplicate_frames_have_one_vote(self):
        np.testing.assert_array_equal(obs.weights(["a", "a", "b", "b"], [1, 1, 0, 1]),
                                      [.5, .5, 1., 1.])

    def test_no_standardization_on_held_out_data(self):
        x = np.arange(42, dtype=float).reshape(6, 7)
        train = np.arange(6) < 4
        before = obs.similarities([x, x[:, :2]], train)
        x[~train] += 1e6
        after = obs.similarities([x, x[:, :2]], train)
        np.testing.assert_array_equal(before[:4, :4], after[:4, :4])

    def test_linear_probe_and_thresholds(self):
        rows = [("B", (str(i), "policy", 300), obs.LABELS["B"][i % 2]) for i in range(10)]
        ix = {key: i for i, (_, key, _) in enumerate(rows)}
        fold = {str(i): i % 5 for i in range(10)}
        rgb = np.eye(2)[np.arange(10) % 2]
        state = np.ones((10, 7))
        data = obs.assess(rows, fold, ix, (state, rgb, rgb), screening=False)
        self.assertEqual(data["B"]["state"]["macro_recall"], .5)
        self.assertTrue(data["B"]["passed"])
        self.assertFalse(data["A_x"]["passed"])
        self.assertFalse(obs.assess(rows, fold, ix, (state, rgb, rgb), screening=True)["B"]["passed"])
        exact = dict(complete=True, macro_recall=.8, min_recall=.7)
        self.assertEqual(obs.reasons(10, {"a": 5}, exact), [])
        self.assertIn("insufficient_recovery_parents", obs.reasons(9, {"a": 5}, exact))
        self.assertIn("missing_class_in_fold", obs.reasons(10, {"a": 4}, exact))
        self.assertIn("min_class_recall", obs.reasons(10, {"a": 5}, dict(exact, min_recall=.699)))
        self.assertIn("macro_recall", obs.reasons(10, {"a": 5}, dict(exact, macro_recall=.799)))

    def test_labels_match_current_observation_and_close_controls(self):
        actor, expert = np.zeros((500, 18)), np.zeros((500, 18))
        actor[299, [1, 9, 10, 11]] = [84.5, -3., 4., 16.]
        expert[[199, 249, 299, 349], 11] = [64, 17, 5, 5]
        expert[[199, 249, 299, 349], 1] = [85, 85, 85, 84.5]
        normal = dict(telemetry=expert, ms=np.arange(200, 450, 50),
                      phase=np.array(["descend", "descend", "close", "close"]))
        rows = obs.matched_controls("A", dict(telemetry=actor), normal, 300)
        self.assertIn(("A_x", "policy", 300, "plus"), rows)
        self.assertIn(("A_y", "policy", 300, "minus"), rows)
        self.assertIn(("A_jaw", "policy", 300, "reopen"), rows)
        self.assertIn(("A_x", "expert", 250, "nominal"), rows)
        self.assertIn(("A_jaw", "expert", 350, "close"), rows)
        actor[300:] = -100
        self.assertEqual(rows, obs.matched_controls("A", dict(telemetry=actor), normal, 300))

    def test_refuses_wrong_parent_prevention_violation_or_rgb_divergence(self):
        window = dict(ms=2100, eligible=True, role="prevention")
        parent = dict(placement_id="p", kind="A", parent_id="act_p", parent_sha256="hash",
                      xy_um=[0, 0], group="both", windows=[window])
        row = dict(parent, success=True, native_replay=True, branch_ms=2100, strict_ms=1000,
                   limited_before=15, limited_after=15, first_rgb_max_delta={"external": 0, "wrist": 1},
                   role="prevention", window=window)
        seen = set()
        obs.verify_row(row, {"p": parent}, seen)
        self.assertRaises(ValueError, obs.verify_row, row, {"p": parent}, seen)
        for change in [dict(role="recovery"), dict(parent_sha256="altered"), dict(limited_after=16),
                       dict(first_rgb_max_delta={"external": 0, "wrist": 2})]:
            self.assertRaises(ValueError, obs.verify_row, dict(row, **change), {"p": parent}, set())

