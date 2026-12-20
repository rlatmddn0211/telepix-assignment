"""Check the 200k budget, checkpoint selection and isolation without optimizer steps."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from telepix.cp3_raw import write_json
from telepix.phase2.overnight import make_plan
from telepix.phase2.overnight_eval import milestones


class ScheduleTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        for name, count in [("pilot1", 1), ("train10", 10), ("train50", 50)]:
            write_json(self.root / name / "cp3.json", {"rows": count * 264})

    def test_budget_with_partial_batch(self):
        plan = make_plan(self.root, 16)
        self.assertEqual([s["steps_per_epoch"] for s in plan["stages"]], [17, 165, 825])
        self.assertEqual([s["stop"] for s in plan["stages"]], [680, 6950, 200000])
        with self.assertRaises(ValueError):
            make_plan(self.root, 32)

    def test_eval_only_uses_frozen_checkpoints_and_allowed_sets(self):
        plan = make_plan(self.root, 16)
        jobs = list(milestones(plan))
        self.assertEqual(len(set(jobs)), len(jobs))
        self.assertEqual({s for _, _, s in jobs}, {"pilot1", "train10", "train50", "val20"})
        for step, path, subset in jobs:
            stage = next(s for s in plan["stages"] if s["subset"] == path.parent.name)
            epoch = int(path.stem.split("_")[1])
            self.assertTrue(epoch % 5 == 0 or epoch == stage["epochs"])
            self.assertEqual(step, stage["offset"] + epoch * stage["steps_per_epoch"])
            if subset == "val20":
                self.assertGreaterEqual(step, 6950)
        self.assertEqual({s for step, _, s in jobs if step == 200000}, {"val20", "train50"})
