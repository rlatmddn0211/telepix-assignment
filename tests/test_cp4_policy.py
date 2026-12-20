"""CP4 policy boundaries and closed-loop control with synthetic, non-privileged inputs."""

from importlib.util import find_spec
from hashlib import sha256
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if find_spec("torch") is None or find_spec("lerobot") is None:
    raise unittest.SkipTest("Use .venv-act for ACT tests")

import numpy as np
import torch

from telepix.act_smoke import CAMERAS, STATE
from telepix.build import HOME
from telepix.cp4_policy import ACTRunner, HistoryDataset, PolicyError
from telepix.rollout_act import partner, placements, run_episode
from telepix.task import CENTER, make_model


def info():
    unit = dict(mean=[0.]*7, std=[1.]*7)
    return {"stats": {STATE: unit, "action": unit}, "fps": 20, "chunk": 20, "floor": 1e-6}


RGB = {"external": np.zeros((240, 320, 3), np.uint8), "wrist": np.full((240, 320, 3), 255, np.uint8)}


class Predictor(torch.nn.Module):
    def __init__(self, history=False):
        super().__init__()
        self.param = torch.nn.Parameter(torch.zeros(1))
        features = {c: None for c in CAMERAS}
        features[STATE] = SimpleNamespace(shape=(14 if history else 7,))
        self.config = SimpleNamespace(input_features=features)
        self.chunk = torch.arange(140).float().reshape(1, 20, 7)

    def reset(self):
        self.inputs = []

    def predict_action_chunk(self, batch):
        assert torch.is_inference_mode_enabled() and not self.training
        self.inputs.append(batch)
        return self.chunk


class HistoryBase:
    lengths = [27, 31]

    def __len__(self):
        return sum(self.lengths)

    def __getitem__(self, i):
        return {STATE: torch.full((7,), float(i)), "action": i}


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)

    def test_two_camera_order_queue_and_reset(self):
        policy = Predictor()
        runner = ACTRunner(policy, info())
        for i in range(7):
            value = runner.step(np.full(7, i), RGB if i % 4 == 0 else None)
            np.testing.assert_array_equal(value, policy.chunk[0, i % 4].numpy())
        self.assertEqual(len(policy.inputs), 2)
        for i, batch in enumerate(policy.inputs):
            self.assertEqual(set(batch), {*CAMERAS, STATE})
            self.assertEqual(tuple(batch[CAMERAS[0]].shape), (1, 3, 240, 320))
            self.assertEqual(batch[CAMERAS[0]].max(), 0)
            self.assertEqual(batch[CAMERAS[1]].min(), 1)
            self.assertTrue(torch.all(batch[STATE] == 4*i))
        runner.reset()
        self.assertTrue(runner.needs_images)
        self.assertEqual(len(runner.states), 0)
        np.testing.assert_array_equal(runner.step(np.ones(7), RGB), np.arange(7))

    def test_history_matches_training_even_at_boundary_and_between_queries(self):
        dataset = HistoryDataset(HistoryBase())
        for execute in (1, 4):
            policy = Predictor(True)
            runner = ACTRunner(policy, info(), execute)
            for start, end in ((0, 27), (27, 58)):
                runner.reset()
                for i in range(start, end):
                    sample = dataset[i]
                    self.assertEqual(sample["action"], i)
                    self.assertEqual(sample[STATE][-1].item(), max(start, i-20))
                    query = runner.needs_images
                    runner.step(np.full(7, i), RGB if query else None)
                    if query:
                        torch.testing.assert_close(policy.inputs[-1][STATE][0], sample[STATE])
                self.assertEqual(runner.queries, (end-start+execute-1)//execute)
        for i in (-1, 58):
            with self.assertRaises(IndexError):
                dataset[i]

    def test_cp3_precision_and_units(self):
        path = Path(__file__).resolve().parents[1] / "results/cp3/train100_meta.json"
        meta = json.loads(path.read_text())
        policy = Predictor()
        runner = ACTRunner(policy, meta)
        s = np.r_[HOME, .085]
        result = runner.step(s, RGB)
        sm, am = [meta["stats"][key] for key in (STATE, "action")]
        z = (s.astype("f4") - np.array(sm["mean"], "f4")) / np.array(sm["std"], "f4")
        np.testing.assert_array_equal(policy.inputs[0][STATE][0].numpy(), z)
        target = np.arange(7, dtype="f4") * np.array(am["std"], "f4") + np.array(am["mean"], "f4")
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_array_equal(result, target)
        self.assertGreater(result[3], np.pi)

    def test_bad_predictions_images_and_state_are_not_sent(self):
        policy = Predictor()
        runner = ACTRunner(policy, info())
        for s, frames in [(np.r_[np.nan, np.zeros(6)], RGB), (np.ones(8), RGB),
                          (np.ones(7), {**RGB, "stage": "hold"}),
                          (np.ones(7), {**RGB, "external": RGB["external"].astype(float)})]:
            runner.reset()
            with self.assertRaises(PolicyError):
                runner.step(s, frames)
        for bad in (torch.zeros(1, 19, 7), torch.full((1, 20, 7), torch.nan)):
            runner.reset()
            policy.chunk = bad
            with self.assertRaises(PolicyError):
                runner.step(np.zeros(7), RGB)
            self.assertTrue(runner.needs_images)
        with self.assertRaises(ValueError):
            ACTRunner(policy, info(), 2)

    def test_sealed_splits_and_pairing(self):
        with patch("telepix.rollout_act.load_split", side_effect=AssertionError("Unexpected read")):
            for split, subset, smoke, limit in [("test", "train100", 0, None),
                                                 ("val", "train100", 1, None),
                                                 ("val", "train10", 0, None),
                                                 ("val", "train100", 0, 1)]:
                with self.assertRaises(ValueError):
                    placements(split, dict(subset=subset, smoke_batches=smoke, epoch=5), limit)
        for index in range(50):
            self.assertNotEqual(partner(index), index)
            self.assertEqual(partner(partner(index)), index)

    def test_validation_checksums_and_coverage_in_isolated_fixture(self):
        # Synthetic IDs and coordinates. Never access CP3's held-out files.
        runs = dict(subset="train100", smoke_batches=0, epoch=5)
        records = [dict(cell=i%25, rank=i//25, placement_id=f"val_{i%25:02d}_{i//25:02d}",
                        x_um=i, y_um=0, xy_m=[i/1e6, 0.]) for i in range(50)]
        with TemporaryDirectory() as tmp, patch("telepix.rollout_act.ROOT", Path(tmp)), \
                patch("telepix.rollout_act.DATA", Path(tmp)), \
                patch("telepix.rollout_act.load_split", return_value=[]) as loader:
            folder = Path(tmp) / "splits"
            folder.mkdir()
            reference = Path(tmp) / "results/cp3"
            reference.mkdir(parents=True)
            payload = json.dumps(records).encode()
            manifest = json.dumps({"files": {"val.json": sha256(payload).hexdigest()}})
            for parent in (folder, reference):
                (parent / "manifest.json").write_text(manifest)
            (folder / "val.json").write_bytes(payload)
            self.assertEqual(placements("val", runs), records)
            loader.return_value = [records[0]]
            with self.assertRaisesRegex(ValueError, "duplicate"):
                placements("val", runs)
            (folder / "val.json").write_bytes(payload+b" ")
            with self.assertRaisesRegex(ValueError, "Changed validation"):
                placements("val", runs)

    def test_closed_loop_timeout_partial_queue_swap_and_invalid_action(self):
        model = make_model()
        policy = Predictor()
        policy.chunk[:] = torch.tensor(np.r_[HOME, 0.])
        runner = ACTRunner(policy, info())
        with patch("telepix.rollout_act.images", return_value=RGB) as render:
            swap = {"external": RGB["wrist"], "wrist": RGB["external"]}
            row, trace = run_episode(model, None, runner, CENTER, first_images=swap)
            self.assertEqual(render.call_count, 73)
            self.assertEqual(policy.inputs[0][CAMERAS[0]].min(), 1)
            self.assertEqual(policy.inputs[1][CAMERAS[0]].max(), 0)
            np.testing.assert_array_equal(trace["rgb"][0], [swap["external"], swap["wrist"]])
            np.testing.assert_array_equal(trace["rgb"][1], [RGB["external"], RGB["wrist"]])
            self.assertEqual(row["queries"], 74)
            self.assertEqual(row["commands"], 294)
            self.assertEqual(row["first_missing_event"], "grasp")
            self.assertEqual(row["stop_reason"], "timeout")
            self.assertEqual(row["elapsed_ms"], 15000)
            np.testing.assert_array_equal(trace["ms"], np.arange(300, 15000, 50))
            np.testing.assert_array_equal(trace["query_ms"], np.arange(300, 15000, 200))
            policy.chunk[0, -1, 0] = torch.inf
            row, trace = run_episode(model, None, runner, CENTER)
            self.assertEqual(row["stop_reason"], "control_failed")
            self.assertEqual(row["elapsed_ms"], 300)
            self.assertEqual(trace["request"].shape, (0, 7))
            self.assertFalse(row["success"])
