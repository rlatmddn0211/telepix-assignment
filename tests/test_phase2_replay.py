"""Physical prefix, audit isolation, observer-only action queue and partial stops."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from telepix.phase2 import placements
from telepix.phase2.bench import OFFSETS
from telepix.phase2.diagnose import analyze
from telepix.phase2.recorder import capture, collect, create, load, metadata
from telepix.phase2.replay import replay, restore
from telepix.phase2.runner import LIMIT_MS, script

ROW = dict(placement_id="central", split="dev", xy_um=[0,0])


class SplitTests(unittest.TestCase):
    def test_disjoint_balanced_and_protected(self):
        groups = placements.generate()
        self.assertEqual(groups, placements.generate())
        self.assertEqual([len(v) for v in groups.values()], [50, 20, 100, 25])
        points = [np.array(p)*1000 for p in OFFSETS]
        for rows in groups.values():
            for row in rows:
                self.assertGreaterEqual(np.linalg.norm(np.array(points)-row["xy_um"], axis=1).min(), 500)
                points.append(row["xy_um"])
        with TemporaryDirectory() as raw:
            root = Path(raw)
            placements.prepare(root)
            with self.assertRaisesRegex(ValueError, "No test"):
                placements.load(root, "test")
            (root/"splits/train.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "Changed"):
                placements.load(root)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_collision_partial_tick_and_restore(self):
        r = collect(self.root, metadata(ROW, name="miss", kind="control", error=(1.5,0)), render=False)
        self.assertEqual((r["failure"], r["elapsed_ms"]), ("collision",3337))
        path = self.root / "raw/miss"
        _, t = load(path)
        self.assertEqual(t["executed_ms"][-1], 37)
        self.assertEqual(t["telemetry"].shape[0], 3337)
        self.assertEqual(replay(self.root,"miss")["elapsed_ms"], 3337)
        sim = restore(self.root,"miss",2300)
        self.assertEqual(sim.ms,2300)
        self.assertEqual(len(sim.telemetry),2300)
        self.assertEqual(sim.limiter.commands,46)
        with self.assertRaisesRegex(ValueError, "observation"):
            restore(self.root,"miss",2350)
        with self.assertRaisesRegex(ValueError, "observation"):
            restore(self.root,"miss",3500)
        (path / "trial.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"Checksum"):
            replay(self.root,"miss")

    def test_failed_control_without_step(self):
        meta = metadata(ROW, name="invalid", kind="control")
        sim = create(meta)
        from itertools import chain, islice
        plan = chain(islice(script(sim.model, (0,0)), 6), [("invalid", np.full(7, np.nan))])
        r = capture(self.root/"raw/invalid", meta, sim, plan, render=False)
        self.assertEqual(r["failure"],"control_failed")
        self.assertEqual(r["invalid"]["executed_ms"],0)
        self.assertEqual(replay(self.root,"invalid")["elapsed_ms"],300)

    def test_18s_limit_and_real_observation_queue(self):
        class Frozen:
            def reset(self):
                self.left = 0
            @property
            def needs_images(self):
                return not self.left
            def step(self, state, frames):
                from telepix.build import HOME
                if state.shape != (7,) or (frames is not None) != self.needs_images:
                    raise AssertionError("Observation boundary")
                if self.needs_images:
                    if set(frames) != {"external","wrist"}:
                        raise AssertionError("Camera inputs")
                    self.left = 4
                    self.last_chunk = np.tile(np.r_[HOME,0.],(20,1))
                self.left -= 1
                return self.last_chunk[0]
        r = collect(self.root, metadata(ROW, name="frozen",kind="policy"), policy=Frozen())
        self.assertEqual((r["failure"],r["elapsed_ms"]),("no_grasp",LIMIT_MS))
        _, t = load(self.root/"raw/frozen")
        np.testing.assert_array_equal(t["query_ms"], np.arange(300,18000,200))
        np.testing.assert_array_equal(t["query_ms"], t["rgb_ms"])
        self.assertEqual(t["chunk"].shape, (89,20,7))
        self.assertEqual(replay(self.root, "frozen")["elapsed_ms"], 18000)

    def test_diagnosis_does_not_consult_scripted_errors(self):
        r = collect(self.root, metadata(ROW, name="off", kind="control",error=(0,.5)), render=False)
        _, t = load(self.root/"raw/off")
        limits = dict(closure=.032, held=[[0.,0.],[.2,.2]],
                      descent={str(i):[[0.,0.],[.2,.2]] for i in range(20,60)})
        q = analyze(r,t,limits)
        t.pop("phase")
        r.pop("error_mm")
        self.assertEqual(q,analyze(r,t,limits))
        self.assertEqual(q["hypothesis"],"approach_xy")
        self.assertEqual(q["candidates"][0]["ms"],2300)
        self.assertLess(q["first_deviation_ms"],q["termination_ms"])
