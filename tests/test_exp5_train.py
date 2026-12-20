"""Experiment 5 sampling, clock, matched siblings and optimizer restart checks."""
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(find_spec("lerobot"), "requires .venv-act")
class ExperimentFiveTests(unittest.TestCase):
    def setUp(self):
        from telepix.phase2 import exp5_data
        self.d = exp5_data

    def test_physical_boundaries_and_tail(self):
        r = dict(id="s", placement_id="train_0", variant="center", radius_mm=0,
                 metrics={"descend_start_ms": 1400}, branch_ms=1000, length=120,
                 events_ms={"grasp": 3383, "hold": 5376})
        ms = np.arange(120)*50 + 1000
        phases = ["fine"]*8 + ["descend"]*40 + ["lift"]*40 + ["hold"]*32
        def get(row):
            return list(self.d.windows(row, ms, phases, {0, 4}))
        a = get(r)
        self.assertEqual([x["index"] for x in a], list(range(0, 88, 4)))
        self.assertEqual(Counter(x["stage"] for x in a), dict(retained=2, rejoin=10, loaded=10))
        self.assertEqual(a[2]["offset_ms"], 0)
        self.assertEqual(a[12]["ms"], 3400)
        self.assertEqual(len(get(dict(r, variant="original"))), 12)
        ms[30] += 1
        with self.assertRaisesRegex(ValueError, "clock"):
            get(r)

    def test_resume_guard_and_rolling_save(self):
        from telepix.phase2.exp5_train import load_state, save
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for step in (205000, 206000, 207000):
                cfg = dict(format=self.d.FORMAT, start=200000, steps=50000,
                           arm="recovery", parent_sha256=self.d.CHECKPOINT)
                opt = dict(state={0: dict(step=step)}, param_groups=[dict(lr=1e-5)])
                state = dict(config=cfg, info=dict(split_sha256=self.d.TRAIN), updates=step,
                             optimizer=opt, samples=dict(normal=16*(step-200000)))
                marker = dict(global_step=step, added=step-200000, target=250000, arm="recovery",
                              samples=state["samples"])
                save(folder, state, marker)
                path = folder / f"step_{step}.pt"
                self.assertEqual(load_state(path), state)
            self.assertTrue((folder/"step_205000.pt").exists())
            self.assertFalse((folder/"step_206000.pt").exists())
            path.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "Damaged"):
                load_state(path)

    @unittest.skipUnless(Path("outputs/phase2/exp5/verified.json").exists(), "needs local prepared data")
    def test_full_plan_independent_checks(self):
        from telepix.phase2.exp5_train import sample_counts
        from telepix.phase2.cp5_sources import NORMALS
        d = self.d
        rows = d.records(d.JOB/"anchors.jsonl")
        self.assertEqual(len({d.key(a) for a in rows}), 6512)
        val = {tuple(p["xy_um"]) for p in d.read(NORMALS/"splits/val.json")}
        physical = {r["id"]: r for r in d.records(d.ROOT/"physical.jsonl")}
        self.assertFalse(val.intersection(tuple(physical[a["id"]]["xy_um"]) for a in rows))
        parent = d.checkpoint(d.MODEL)
        n = parent["info"]["rows"]
        data, view = d.cp6.matched_data(parent["info"])
        normal, _ = d.cp6.normal_plan(n, parent["rng"]["shuffle"])
        previous = d.cp6.mix(normal, view, data, parent["info"])[:d.STEPS]
        plan = d.schedule(previous, n, data.anchors, rows)
        original = [data.anchors[j-n]["id"] for j in previous[previous>=n]]
        new = [rows[j-n] for j in plan[plan>=n]]
        self.assertEqual(original, [a["id"] for a in new])
        self.assertEqual(d.sha256(plan.tobytes()).hexdigest(), d.read(d.JOB/"verified.json")["schedule_sha256"])
        self.assertEqual(Counter(a["stage"] for a in new), dict(retained=25000, rejoin=5000, loaded=10000))
        np.testing.assert_array_equal(plan[previous<n], previous[previous<n])
        self.assertTrue(np.all(((normal[:d.STEPS][plan>=n]) % 264) <= 244))
        self.assertTrue(np.all((plan>=n).reshape(-1,80).sum(axis=1)==4))
        for block in plan.reshape(-1,80):
            signed = [rows[i-n] for i in block[block>=n] if rows[i-n]["variant"] in ("minus","plus")]
            if signed:
                self.assertEqual({a["variant"] for a in signed}, {"minus", "plus"})
                self.assertEqual(len({(a["placement_id"], a["ms"], a["radius_mm"], a["stage"])
                                      for a in signed}), 1)
        data.anchors = rows
        self.assertEqual(sample_counts(plan,n,data), Counter(normal=760000, **d.QUOTAS))
        self.assertEqual(sample_counts(plan[:1000],n,data)+sample_counts(plan[1000:],n,data),
                         sample_counts(plan,n,data))
        self.assertEqual(set(map(d.key, new)), set(map(d.key, rows)))

