"""Physics regressions against frozen ACT prefixes, plus isolated contract tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from telepix.control import PlanError
from telepix.phase2.cp5_branches import compare_first, jsonlines, span
from telepix.phase2.cp5_plan import Expert, unchanged
from telepix.phase2.cp5_sources import PARENTS
from telepix.phase2.recorder import signature
from telepix.phase2.replay import restore


class Contracts(unittest.TestCase):
    def test_interval_end_is_exclusive(self):
        r = dict(events_ms=dict(grasp=3701, hold=5700), elapsed_ms=14600)
        self.assertEqual(span("A", 2100, {}, r), 33)
        self.assertEqual(span("B", 4300, {}, r), 28)
        self.assertEqual(span("C", 6700, dict(transfer_end_ms=9050), r), 47)
        with self.assertRaises(ValueError):
            span("A", 3900, {}, r)

    def test_missing_first_frame_and_repeated_write(self):
        with self.assertRaisesRegex(ValueError, "first observation"):
            compare_first(None, None, 2100, {"rgb_ms": [2100]},
                          {"ms": np.array([2100, 2150]), "rgb_ms": []})
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"index.jsonl"
            for _ in range(2):
                jsonlines(path, [{"id": 1}])
            self.assertEqual(path.read_text().count("\n"), 1)
            with self.assertRaisesRegex(ValueError, "Stale"):
                jsonlines(path, [{"id": 2}])


@unittest.skipUnless((PARENTS/"raw").exists(), "requires local CP4 ACT evaluation")
class Prefixes(unittest.TestCase):
    def test_stop_and_wrist_preserve_original_limits(self):
        sim = restore(PARENTS, "act_train_20_01", 3100)
        sig = signature(sim.data)
        expert = Expert(sim, "A")
        self.assertEqual(sig, signature(sim.data))
        self.assertGreater(expert.before, 0)
        self.assertGreater(expert.current[6], 1e-8)
        r = expert.run()
        self.assertGreaterEqual(r["strict_ms"], 1000)
        self.assertEqual(r["limiter"]["limited"], expert.before)
        self.assertLessEqual(r["max_verify_error_mm"], .05)
        self.assertIn("reopen", [p for p, _ in expert.commands])

    def test_new_clipping_refused_and_timeout(self):
        sim = restore(PARENTS, "act_train_12_00", 2100)
        expert = Expert(sim, "A")
        with patch("telepix.phase2.cp5_plan.LIMIT_MS", sim.ms+49):
            with self.assertRaises(PlanError) as cm:
                expert.brake()
        self.assertEqual(cm.exception.code, "timeout")
        req = expert.current
        req[-1] = .9
        with self.assertRaises(PlanError):
            unchanged(expert.before, sim, req, sim.advance(req))

    def test_contact_history_blocks_a(self):
        sim = restore(PARENTS, "act_train_23_00", 4500)
        with self.assertRaises(PlanError) as cm:
            Expert(sim, "A").run()
        self.assertEqual(cm.exception.code, "ineligible")
        self.assertEqual(sim.ms, 4500)

    def test_brake_collision_uses_actual_tick(self):
        sim = restore(PARENTS, "act_train_01_00", 2900)
        with self.assertRaises(PlanError) as cm:
            Expert(sim, "A").brake()
        self.assertEqual(cm.exception.code, "collision")
        self.assertEqual(sim.ms, 2951)
        self.assertTrue(sim.done)


if __name__ == "__main__":
    unittest.main()
