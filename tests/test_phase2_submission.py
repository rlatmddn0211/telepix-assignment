"""Inference packaging and report guards. Never read or generate held-out placements."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from telepix.cp3_raw import digest, write_json
from telepix.phase2 import submission as sub


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_smoke_on_clean_checkout_needs_no_other_splits(self):
        with (patch.object(sub.placements, "ROOT", self.root),
              patch.object(sub.placements, "generate", side_effect=AssertionError)):
            rows = sub.bank("train2")
            self.assertEqual([r["placement_id"] for r in rows], ["train_12_00", "train_00_00"])
            write_json(self.root / "splits/train.json", rows)
            with self.assertRaisesRegex(ValueError, "Changed CP3"):
                sub.bank("train2")

    def test_reports_are_complete_and_immutable(self):
        cfg = dict(subset="train2")
        rows = [dict(placement_id=str(i), terminal=name, success=int(i == 1),
                     **{k+"_ms": 100 if i else None for k in sub.ev.EVENTS})
                for i, name in enumerate(("no_grasp", "success"))]
        times = [dict(capture_seconds=2., inference_ms=[10., 11.], render_and_policy_ms=[20., 60.])]*2
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            sub.report(rows[:1], times[:1], cfg, self.root)
        self.assertFalse((self.root / "trials.csv").exists())
        with redirect_stdout(io.StringIO()):
            for _ in range(2):
                sub.report(rows, times, cfg, self.root)
        summary = sub.read(self.root / "metrics.json")
        self.assertEqual(summary["success_rate"], .5)
        self.assertEqual(summary["reached"]["grasp"], 1)
        self.assertEqual(summary["exact_replays"], 2)
        self.assertEqual(summary["render_and_policy_ms"]["over_50_ms"], 2)
        self.assertEqual(summary["trials_sha256"], digest(self.root / "trials.csv"))
        with self.assertRaisesRegex(ValueError, "Existing report"):
            sub.report(rows[::-1], times, cfg, self.root)
        self.assertEqual(summary["trials_sha256"], digest(self.root / "trials.csv"))

    @unittest.skipUnless(find_spec("lerobot"), "requires .venv-act")
    def test_export_retains_inference_and_discards_training_state(self):
        import torch
        from telepix.phase2.cp6_train import save
        source = self.root / "step_300000.pt"
        slim = self.root / "slim.pt"
        state = dict(updates=300000, model={"weight": torch.arange(4.)},
                     config=dict(format="oresat-act-cp6-v1", parent_sha256=sub.CP4, arm="base"),
                     info=dict(split_sha256=sub.TRAIN, fps=20, chunk=20, floor=1e-6,
                               stats={"test": 42}, unused="excluded"),
                     optimizer=dict(state={0: {"step": 300000}}, param_groups=[{"lr": 1e-5}]),
                     rng={"training": 123})
        save(self.root, state, dict(arm="base", global_step=300000))
        with self.assertRaisesRegex(ValueError, "Specify --mode"):
            sub.load_bundle(source)
        mode = "exec1_all_exp"
        with redirect_stdout(io.StringIO()):
            sub.export(source, mode, slim)
        full = sub.load_bundle(source, mode)
        packed = sub.load_bundle(slim)
        self.assertEqual(set(packed), {"format", "mode", "info", "source", "model", "policy_sha256"})
        self.assertNotIn("unused", packed["info"])
        self.assertEqual(packed["policy_sha256"], full["policy_sha256"])
        self.assertEqual(packed["source"]["checkpoint"], digest(source))
        self.assertTrue(torch.equal(packed["model"]["weight"], state["model"]["weight"]))
        with self.assertRaisesRegex(ValueError, "Cannot override"):
            sub.load_bundle(slim, "exec4_none")
        for changed in (dict(packed, mode="exec4_none"),
                        dict(packed, model={"weight": torch.ones(4)}),
                        dict(packed, info=dict(packed["info"], stats={}))):
            torch.save(changed, self.root / "changed.pt")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                sub.load_bundle(self.root / "changed.pt")


if __name__ == "__main__":
    unittest.main()
