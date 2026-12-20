"""Selection, no-leakage and final admission tests."""
from copy import deepcopy
import unittest

from telepix.phase2.cp5_quality import TARGETS, check_observability, choose, phase


class Quality(unittest.TestCase):
    def test_quota_and_order(self):
        rows = [dict(kind="A", group=g, placement_id=f"{g}_{i:02d}", xy_um=[i%2, i%3],
                     window=dict(dx_mm=(-1)**i)) for g in TARGETS for i in range(13)]
        selected = choose(rows)
        self.assertEqual(len(selected), 20)
        self.assertEqual(choose(rows[::-1]), selected)
        for group in TARGETS:
            self.assertEqual(sum(r["group"] == group for r in selected), TARGETS[group])
        self.assertEqual(choose(rows[:2]), rows[:2])

    def test_event_boundary(self):
        events = dict(settled=300, touch=4100, grasp=4204, liftoff=4304)
        self.assertEqual(phase(events, 4203), "touch")
        self.assertEqual(phase(events, 4204), "grasp")
        self.assertEqual(phase(events, 4500), "liftoff")
        with self.assertRaises(ValueError):
            phase(events, 299)

    def test_one_weak_direction_blocks_chain(self):
        keys = ["A_x", "A_y", "A_jaw"]
        row = dict(id="a", kind="A", placement_id="p", branch_ms=2100, role="recovery")
        result = dict(branches={"a": dict(row, required=keys, passed=True)},
            decisions={k: dict(passed=True, n_recovery=10, folds_per_class=dict(a=5),
                         rgb_state=dict(complete=True, macro_recall=.8, min_recall=.70)) for k in keys})
        self.assertTrue(check_observability(result, row))
        bad = deepcopy(result)
        bad["decisions"]["A_y"]["rgb_state"]["min_recall"] = .699
        with self.assertRaises(ValueError):
            check_observability(bad, row)
        bad["decisions"]["A_y"]["passed"] = bad["branches"]["a"]["passed"] = False
        self.assertFalse(check_observability(bad, row))
        bad["branches"]["a"]["required"].remove("A_y")
        with self.assertRaises(ValueError):
            check_observability(bad, row)
        row["role"] = result["branches"]["a"]["role"] = "prevention"
        result["branches"]["a"]["passed"] = False
        self.assertFalse(check_observability(result, row))
