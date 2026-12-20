"""Recovery A staged diagnostic ACT windows. Run in .venv-act."""
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import unittest

if find_spec("torch") is None or find_spec("lerobot") is None:
    raise unittest.SkipTest("ACT data checks use .venv-act")

import numpy as np
import torch

from telepix.phase2 import cp5_a_dataset as cp
from telepix.phase2.cp5_a_collect import inverse


def row(name, variant="original", radius=0):
    return dict(id=name, variant=variant, radius_mm=radius, placement_id="train_00_00",
                fold=2, branch_ms=300, correction_steps=22, length=24)


PHASES = (["brake"] + ["reopen"]*3 + ["clear"]*4 + ["coarse"]*4 + ["fine"]*4
          + ["descend"]*3 + ["close"]*3 + ["grasp"]*2)


class AnchorTests(unittest.TestCase):
    def test_synthetic_only_at_alignment(self):
        orig = list(cp.anchor_rows(row("r"), PHASES))
        syn = list(cp.anchor_rows(row("s", "minus", .5), PHASES))
        self.assertEqual([x["index"] for x in orig], [0, 4, 8, 12, 16, 20])
        self.assertEqual([x["index"] for x in syn], [8, 12])
        self.assertEqual([x["stage"] for x in syn], ["A3a", "A3b"])
        self.assertEqual([x["ms"] for x in syn], [700, 900])
        self.assertEqual(sum(orig[-1]["action_is_pad"]), 16)
        self.assertEqual(sum(orig[-1]["correction_mask"]), 2)
        with self.assertRaisesRegex(ValueError, "Unaligned"):
            list(cp.anchor_rows(row("r"), ["brake"] + PHASES))

    def test_equal_stage_parent_sign_and_radius_mass(self):
        rows = [row("r"), dict(row("other"), placement_id="train_00_01"),
                row("c", "center"), row("l", "minus", .5), row("h", "plus", .5),
                row("L", "minus", 6), row("H", "plus", 6)]
        anchors = [a for r in rows for a in cp.anchor_rows(r, PHASES)]
        cp.balance(anchors)

        def mass(**criteria):
            return sum(a["weight"] for a in anchors if all(a[k] == v for k, v in criteria.items()))

        for stage in set(cp.STAGE.values()):
            self.assertAlmostEqual(mass(stage=stage), .2)
            self.assertAlmostEqual(mass(stage=stage, placement_id="train_00_00"), .1)
        self.assertAlmostEqual(mass(variant="minus"), mass(variant="plus"))
        self.assertAlmostEqual(mass(variant="center"), mass(variant="plus"))
        self.assertAlmostEqual(mass(radius_mm=.5), mass(radius_mm=6))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            cp.balance(anchors + anchors[:1])


class AdapterTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.root = Path(tmp.name)
        self.path = self.root / "dataset"
        self.stats = {k: dict(mean=[.2]*7, std=[.03]*7) for k in (cp.STATE, "action")}
        rows = [row("original"), row("variant", "center")]
        anchors = []
        for j, r in enumerate(rows):
            n = r["length"]
            folder = self.root/"branches"/r["id"]
            folder.mkdir(parents=True)
            ms = r["branch_ms"] + np.arange(n+1)*50
            state = np.tile(np.arange(n+1)[:, None]*.001, (1, 7))
            state[:, -1] = .08
            actions = state[1:] + .4*j
            r["readback_sha256"] = cp.sha256(inverse(actions, self.stats["action"]).tobytes()).hexdigest()
            np.savez(folder/"trace.npz", ms=ms, time=ms/1000., state=state, action=actions,
                     rgb_ms=ms[:-1], executed_ms=np.diff(ms))
            frames = np.zeros((n, 240, 320, 3), dtype=np.uint8)
            frames[:, 0, 1, 2] = np.arange(n) + j*100
            np.save(folder/"external.npy", frames)
            np.save(folder/"wrist.npy", 255-frames)
            items = list(cp.anchor_rows(r, PHASES))
            r.update(start=len(anchors), count=len(items))
            anchors.extend(items)
        cp.balance(anchors)
        cp.jsonlines(self.path/"anchors.jsonl", anchors)
        cp.jsonlines(self.root/"physical.jsonl", rows)
        cp.write_json(self.path/"manifest.json", dict(checkpoint_sha256=cp.CHECKPOINT,
                      anchors_sha256=cp.digest(self.path/"anchors.jsonl"),
                      physical_sha256=cp.digest(self.root/"physical.jsonl"),
                      training_eligible=False, stats=self.stats, floor=1e-6, episodes=rows,
                      rows=len(anchors), groups=[], excluded_ids=[]))
        self.data = cp.DiagnosticACT(self.root, self.path)

    def test_exact_observations_and_no_crossing(self):
        report = cp.verify(self.data)
        self.assertEqual(report["rows"], 8)
        self.assertEqual(report["inverse_actions_checked"], 48)
        end, start = self.data[5], self.data[6]
        self.assertEqual(set(end), {*cp.CAMERAS, cp.STATE, "action", "action_is_pad"})
        self.assertTrue(torch.equal(end["action"][4:], end["action"][3].expand(16, 7)))
        self.assertFalse(torch.equal(end["action"][-1], start["action"][0]))
        self.assertAlmostEqual(float(start[cp.CAMERAS[0]][2, 0, 1]), 108/255)
        self.assertAlmostEqual(float(start[cp.CAMERAS[1]][2, 0, 1]), 147/255)

    def test_forged_mask_or_unreplayed_inverse(self):
        self.data.anchors[0]["correction_mask"][1] = False
        with self.assertRaisesRegex(ValueError, "mask"):
            cp.verify(self.data)
        self.data.episodes["original"]["readback_sha256"] = "stale"
        with self.assertRaisesRegex(ValueError, "inverse"):
            cp.verify(self.data)

    def test_forbidden_success_subset(self):
        cp.write_json(self.root/"protocol.json", {})
        rows = cp.records(self.root/"physical.jsonl")
        cp.jsonlines(self.root/"design.jsonl", rows)
        attempts = [dict(r, success=True, replay_passed=(i == 0)) for i, r in enumerate(rows)]
        cp.jsonlines(self.root/"attempts.jsonl", attempts)
        with patch.object(cp, "protocol", return_value={}):
            with self.assertRaisesRegex(ValueError, "cohort"):
                cp.cohort(self.root)
            (self.root/"physical.jsonl").unlink()
            cp.jsonlines(self.root/"physical.jsonl", attempts[:1])
            self.assertEqual(cp.cohort(self.root), attempts[:1])

    def test_index_and_cohort_binding(self):
        for path in (self.path/"anchors.jsonl", self.root/"physical.jsonl"):
            original = path.read_bytes()
            path.write_bytes(original+b" ")
            with self.assertRaisesRegex(ValueError, "Stale"):
                cp.DiagnosticACT(self.root, self.path)
            path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
