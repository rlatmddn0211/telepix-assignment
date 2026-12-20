"""OreSat ACT data isolation, alignment and training readiness, without updates."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if find_spec("torch") is None or find_spec("lerobot") is None:
    raise unittest.SkipTest("LeRobot checks use .venv-act")

import numpy as np
import torch

from telepix.cp3_raw import digest, write_json
from telepix.phase2 import dataset, placements, train


class DatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        placements.prepare(self.root)
        self.pilot = placements.load(self.root)[0]
        self.name = self.pilot["placement_id"]
        write_json(self.root / "index/pilot1.json", [self.name])
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def fixture(self, correction=None, n=28, shifted=False, **extra):
        row = self.pilot if correction is None else {"placement_id": "case_01", "split": "dev"}
        name = correction or self.name
        folder = self.root / "raw" / name
        folder.mkdir(exist_ok=True, parents=True)
        trial = dict(row, id=name, parent_id="miss" if correction else None,
                     kind="correction" if correction else "expert", warmup_steps=0 if correction else 6,
                     success=True, branch_ms=2300 if correction else None)
        trial.update(extra)
        write_json(folder / "trial.json", trial)
        ms = np.arange(n+1)*50 + (trial["branch_ms"] or 0)
        state = np.zeros((n+1, 7))
        state[:, 0] = np.arange(n+1)/50
        state[:, -1] = .08
        action = state[1:].copy()
        np.savez(folder / "trace.npz", state=state, action=action, time=ms/1000,
                 ms=ms, rgb_ms=ms[1:] if shifted else ms[:-1])
        rgb = np.zeros((n, 240, 320, 3), dtype=np.uint8)
        rgb[:, 0, 0, 0] = np.arange(n)
        np.save(folder / "external.npy", rgb)
        np.save(folder / "wrist.npy", 255-rgb)
        write_json(folder / "audit.json", {"success": True, "files": {
            f.name: digest(f) for f in folder.iterdir() if f.name != "audit.json"}})
        return action[trial["warmup_steps"]:].astype("f4")

    def test_export_roundtrip(self):
        expected = self.fixture()
        dataset.export(self.root, "pilot1")
        data = dataset.verify(self.root, "pilot1")
        self.assertEqual(len(data), len(expected))
        physical = np.load(self.root / "readback/pilot1" / (self.name+".npy"))
        np.testing.assert_allclose(physical, expected, atol=5e-7, rtol=0)
        self.assertEqual(data[0][dataset.RGB[0]][0, 0, 0], 6/255)
        self.assertEqual(data[len(data)-1]["action_is_pad"].sum(), 19)

    def test_short_branches_keep_handover_and_do_not_mix(self):
        write_json(self.root / "index/dev_corrections.json", ["a", "b"])
        actions = self.fixture("a", 3)
        self.fixture("b", 8)
        dataset.export(self.root, dataset.DEV)
        data = dataset.verify(self.root, dataset.DEV)
        self.assertFalse(data.info["training_eligible"])
        self.assertEqual(data.lengths, [3, 8])
        self.assertEqual(data[0]["action_is_pad"].sum(), 17)
        actual = np.load(self.root / "readback/dev_corrections/a.npy")
        np.testing.assert_allclose(actual, actions, rtol=0, atol=5e-7)

    def test_reject_invalid_expert_source(self):
        for change in (dict(success=False), dict(warmup_steps=0), dict(split="val"), dict(xy_um=[1, 2]),
                       dict(parent_id="another"), dict(kind="correction")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.fixture(**change)
                dataset.selection(self.root, "pilot1")
        self.fixture()
        (self.root / "raw" / self.name / "external.npy").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            dataset.selection(self.root, "pilot1")

    def test_reject_image_time_shift(self):
        self.fixture(shifted=True)
        row, = dataset.selection(self.root, "pilot1")
        with self.assertRaisesRegex(ValueError, "RGB timestamps"):
            dataset.arrays(self.root, row)

    def test_reject_split_leaks(self):
        for split in ("test", "val", "../train10"):
            with self.assertRaises(ValueError):
                dataset.read_index(self.root, split)
        write_json(self.root / "index/train10.json", [self.name]*10)
        with self.assertRaisesRegex(ValueError, "repeated"):
            dataset.read_index(self.root, "train10")
        write_json(self.root / "index/train10.json", [f"other_{i}" for i in range(10)])
        with self.assertRaisesRegex(ValueError, "nested"):
            dataset.read_index(self.root, "train10")

    def test_last_batches_cover_partials_once(self):
        for rows in (1, 16, 274, 2740, 13700):
            with self.subTest(rows=rows):
                ids = train.batches(rows, torch.Generator().manual_seed(42))
                self.assertEqual(len(ids[-1]), rows % 16 or 16)
                torch.testing.assert_close(torch.cat(ids).sort().values, torch.arange(rows))

    def test_parent_stats_override_child_features(self):
        expected = self.fixture()
        dataset.export(self.root, "pilot1")
        data = dataset.ACTDataset(self.root / "pilot1")
        stats = {k: {"mean": [0.]*7, "std": [2.]*7} for k in (dataset.STATE, "action")}
        train.apply_stats(data, stats)
        self.assertEqual(data.info["stats"], stats)
        row = data[0]
        torch.testing.assert_close(row["action"][0], torch.from_numpy(expected[0])/2)
        torch.testing.assert_close(data.denormalize_action(row["action"][0]), torch.from_numpy(expected[0]))
        with self.assertRaises(ValueError):
            train.apply_stats(data, {**stats, "privileged": {}})

    def test_readiness_gate_binds_evidence_without_updates(self):
        self.fixture()
        dataset.export(self.root, "pilot1")
        dataset.verify(self.root, "pilot1")
        reports = self.root / "reports"
        report = reports / "pilot1_readback.json"
        proof = dict(passed=True, readback_sha256=digest(report))
        write_json(reports / "pilot1_smoke.json",
                   dict(proof, subset="pilot1", episodes=1, rows=22, training_eligible=True, optimizer_steps=0))
        write_json(reports / "pilot1_physics.json", dict(proof, readback_sha256="stale"))
        with self.assertRaisesRegex(ValueError, "stale"):
            train.verified_data(self.root, "pilot1")
        write_json(reports / "pilot1_physics.json", proof)
        checked = train.check_only(self.root, "pilot1", "cpu")
        self.assertEqual(checked["optimizer_steps"], 0)
        self.assertEqual(checked["last_batch_size"], 6)
        self.assertEqual(checked["batches"], 2)
        self.assertEqual(list(self.root.rglob("*.pt")), [])
        with self.assertRaisesRegex(ValueError, "eligible"):
            train.verified_data(self.root, dataset.DEV)
        actions = self.root / "readback/pilot1" / (self.name+".npy")
        actions.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Replayed actions"):
            train.verified_data(self.root, "pilot1")

    def test_resume_checkpoint_requires_full_state_and_ceil_batches(self):
        path = self.root / "check.pt"
        state = dict(config=dict(format=train.FORMAT, subset="pilot1", chunk=20, execute=4, batch=16),
                     info=dict(subset="pilot1", training_eligible=True, task=dataset.TASK,
                               chunk=20, fps=20, floor=1e-6, rows=274),
                     optimizer={}, rng={}, epoch=2, updates=36)
        torch.save(state, path)
        self.assertEqual(train.checkpoint(path), state)
        torch.save(dict(state, updates=34), path)
        with self.assertRaisesRegex(ValueError, "Invalid OreSat"):
            train.checkpoint(path)
        del state["rng"]
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, "Invalid OreSat"):
            train.checkpoint(path)
