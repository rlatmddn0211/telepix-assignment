"""CPU checks for ACT same-time prediction alignment and episode boundaries."""

from importlib.util import find_spec
from math import exp
from types import SimpleNamespace
import unittest

if find_spec("torch") is None:
    raise unittest.SkipTest("Use .venv-act for ACT tests")

import numpy as np
import torch

from telepix.act_smoke import CAMERAS, CHUNK, STATE
from telepix.cp4_policy import ACTRunner, PolicyError


RGB = {c: np.zeros((240, 320, 3), np.uint8) for c in ("external", "wrist")}
MEASURED = np.zeros(7)
MEAN = np.array([1., -1., 2., 0., 0., 0., .01], np.float32)
SCALE = np.array([.25]*6 + [.002], np.float32)
INFO = dict(fps=20, chunk=CHUNK, floor=1e-6, stats={
    STATE: dict(mean=[0.]*7, std=[1.]*7),
    "action": dict(mean=MEAN.tolist(), std=SCALE.tolist()),
})


class Predictor(torch.nn.Module):
    """Return a deterministic, distinct forecast at each query."""

    def __init__(self):
        super().__init__()
        self.param = torch.nn.Parameter(torch.zeros(1))
        features = {k: None for k in CAMERAS}
        features[STATE] = SimpleNamespace(shape=(7,))
        self.config = SimpleNamespace(input_features=features)
        self.chunks = np.random.default_rng(42).normal(size=(2*CHUNK+1, CHUNK, 7)).astype("f4")

    def reset(self):
        self.index = 0

    def predict_action_chunk(self, batch):
        self.index += 1
        return torch.from_numpy(self.chunks[self.index-1:self.index])

    def physical(self):
        return (self.chunks * SCALE + MEAN).astype("f8")


class TemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_default_keeps_raw_predictions_at_both_query_rates(self):
        for execute in (1, 4):
            runner = ACTRunner(Predictor(), INFO, execute)
            raw = runner.policy.physical()
            for t in range(10):
                i, k = divmod(t, execute)
                command = runner.step(MEASURED, RGB if k == 0 else None)
                np.testing.assert_array_equal(command, raw[i, k])
                np.testing.assert_array_equal(runner.last_chunk, raw[i])

    def test_pair_only_uses_last_two_queries_and_keeps_arm_unchanged(self):
        runner = ACTRunner(Predictor(), INFO, execute=4, ensemble="gripper_pair")
        raw = runner.policy.physical()
        for t in range(15):
            i, k = divmod(t, 4)
            self.assertEqual(runner.needs_images, k == 0)
            command = runner.step(MEASURED, RGB if k == 0 else None)
            expected = raw[i, k].copy()
            if i:
                expected[6] = (raw[i-1, k+4, 6] + raw[i, k, 6]) / 2
            np.testing.assert_array_equal(command, expected)
            np.testing.assert_array_equal(runner.last_chunk, raw[i])
            self.assertEqual(runner.queries, i+1)

    def test_exponential_uses_same_tick_oldest_first_and_expires_old_chunks(self):
        for mode in ("gripper_exp", "all_exp"):
            runner = ACTRunner(Predictor(), INFO, execute=1, ensemble=mode)
            raw = runner.policy.physical()
            for t in range(len(raw)):
                self.assertTrue(runner.needs_images)
                command = runner.step(MEASURED, RGB)
                # Gather the forecasts whose horizon covers tick t.
                start = max(t-CHUNK+1, 0)
                weights = [exp(-.01*(q-start)) for q in range(start, t+1)]
                expected = sum(raw[q, t-q]*weights[q-start] for q in range(start, t+1)) / sum(weights)
                if mode == "gripper_exp":
                    np.testing.assert_array_equal(command[:6], raw[t, 0, :6])
                    expected[:6] = raw[t, 0, :6]
                np.testing.assert_allclose(command, expected, rtol=1e-13, atol=1e-15)
                np.testing.assert_array_equal(runner.last_chunk, raw[t])

    def test_reset_drops_queued_actions_and_forecasts(self):
        for execute, mode in ((4, "gripper_pair"), (1, "gripper_exp"), (1, "all_exp")):
            runner = ACTRunner(Predictor(), INFO, execute, ensemble=mode)
            for _ in range(7):
                runner.step(MEASURED, RGB if runner.needs_images else None)
            runner.reset()
            self.assertTrue(runner.needs_images)
            self.assertIsNone(runner.last_chunk)
            self.assertEqual(runner.queries, 0)
            first = runner.step(MEASURED, RGB)
            np.testing.assert_array_equal(first, runner.policy.physical()[0, 0])

    def test_invalid_mode_and_nonfinite_predictions_are_rejected(self):
        for execute, mode in ((1, "gripper_pair"), (4, "gripper_exp"), (4, "all_exp"), (1, "bad")):
            with self.assertRaises(ValueError):
                ACTRunner(Predictor(), INFO, execute, ensemble=mode)
        runner = ACTRunner(Predictor(), INFO, 1, ensemble="all_exp")
        runner.step(MEASURED, RGB)
        runner.policy.chunks[1, -1, 6] = np.nan
        with self.assertRaises(PolicyError):
            runner.step(MEASURED, RGB)
        self.assertEqual(runner.queries, 1)
        self.assertTrue(runner.needs_images)
