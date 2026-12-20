"""Nominal and deadline-limited timing with unchanged assembly gates."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from telepix.phase2.cp5_a_budget import BudgetedExpert, NOMINAL_MS, LIMIT_MS, SHORT
from telepix.phase2.cp5_a_plan import StagedExpert
from telepix.phase2.cp5_a_collect import ROOT
from telepix.phase2.placements import read


class BudgetTests(unittest.TestCase):
    def test_retiming_requires_verified_hold(self):
        teacher = object.__new__(BudgetedExpert)
        teacher.metrics = {}
        teacher.sim = SimpleNamespace(ms=LIMIT_MS-NOMINAL_MS, judge=SimpleNamespace(events_ms={}))
        with patch.object(StagedExpert, "transport") as run:
            with self.assertRaises(ValueError):
                teacher.transport()
            run.assert_not_called()
            teacher.sim.judge.events_ms["hold"] = teacher.sim.ms
            teacher.transport()
            self.assertFalse(teacher.metrics["short_path"])
            teacher.sim.ms += 50
            teacher.transport()
            self.assertTrue(teacher.metrics["short_path"])
        with patch.object(StagedExpert, "move") as move:
            for phase in ("fine", "descend", "lift", "transfer", "seat", "retreat"):
                teacher.move(phase, [0, 0, 0], 1.)
                self.assertEqual(move.call_args.args[2], SHORT.get(phase, 1.))

    @unittest.skipUnless((ROOT/"confirmation/budget.json").exists(), "Optional confirmation results")
    def test_one_late_transfer(self):
        evidence = read(ROOT/"confirmation/budget.json")
        self.assertEqual((evidence["initial_ok"], evidence["revised_ok"]), (18, 19))
        late, = [r for r in evidence["rows"] if r["short_path"]]
        self.assertEqual(late["initial_failure"], "timeout")
        self.assertGreaterEqual(late["strict_ms"], 1000)
        self.assertTrue(late["inverse_success"])
        self.assertLessEqual(late["inverse_hole_mm"], .05)
        self.assertLessEqual(late["elapsed_ms"], LIMIT_MS)
        self.assertLessEqual(evidence["latest_transfer_ms"]+NOMINAL_MS, LIMIT_MS)
