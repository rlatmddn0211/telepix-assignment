"""Check CP6 recovery mixing without loading images or running an optimizer."""
from collections import Counter
import json
from pathlib import Path
import unittest

import numpy as np

from telepix.phase2.cp6_mix import build_plan


MATCHED = Path(__file__).resolve().parents[1] / "outputs/phase2/cp5/a_v2/matched/anchors.jsonl"


def fixtures():
    roles = ["original", "original", "minus", "plus", "center", "center"]
    return [dict(id="A2_train_00_00_" + role + ("_500" if role in ("minus", "plus") else ""),
                 stage="A3a", index=i // 2 if i in (2, 3) else i,
                 source_index=10 + 3 * i, variant=role, proposal_weight=.01)
            for i, role in enumerate(roles)]


class CP6MixTest(unittest.TestCase):
    def test_seeded_and_order_independent(self):
        rows = fixtures()
        plan = build_plan(rows)
        np.testing.assert_array_equal(plan, build_plan(reversed(rows), seed=20261219))
        self.assertFalse(np.array_equal(plan, build_plan(rows, seed=42)))
        self.assertEqual(set(np.unique(plan)), {-1, *(r["source_index"] for r in rows)})

    def test_invalid_sources(self):
        rows = fixtures()
        for patch in [dict(index=24), dict(stage="A3b"), dict(source_index=10),
                      dict(id="A2_val_00_00_minus_500"), dict(id="A2_train_00_00_minus_1000")]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                build_plan(rows[:2] + [dict(rows[2], **patch)] + rows[3:])

    @unittest.skipUnless(MATCHED.is_file(), "requires local CP5 matched manifest")
    def test_real_manifest(self):
        rows = [json.loads(line) for line in MATCHED.read_text().splitlines()]
        self.assertEqual(len(rows), 1632)
        by_source = {r["source_index"]: r for r in rows}
        plan = build_plan(rows)
        self.assertEqual(plan.shape, (100_000, 16))
        self.assertEqual(plan.dtype, np.int64)
        self.assertTrue(np.all((plan >= 0).sum(axis=1) <= 1))
        self.assertTrue(np.all((plan.reshape(-1, 80) >= 0).sum(axis=1) == 4))
        self.assertEqual((plan == -1).sum(), 1_520_000)
        picked = plan[plan >= 0]
        roles = np.array([by_source[i]["variant"] for i in picked])
        self.assertEqual(Counter(roles), dict(original=40000, minus=18000, plus=18000, center=4000))

        # Every complete pass is a permutation, including both signed halves.
        for role in set(roles):
            pool = {i for i, row in by_source.items() if row["variant"] == role}
            draws = picked[roles == role]
            for start in range(0, len(draws), len(pool)):
                chunk = draws[start:start + len(pool)]
                self.assertEqual(len(set(chunk)), len(chunk))
                self.assertTrue(set(chunk) <= pool)

        for number, block in enumerate(picked.reshape(-1, 4), start=1):
            members = [by_source[i] for i in block]
            self.assertEqual(len(set(block)), 4)
            self.assertEqual(sum(r["variant"] == "original" for r in members), 2)
            remaining = {r["variant"]: r for r in members if r["variant"] != "original"}
            if number % 10 == 0:
                self.assertEqual(set(remaining), {"center"})
            else:
                minus, plus = remaining["minus"], remaining["plus"]
                self.assertEqual(minus["id"].replace("_minus_", "_plus_"), plus["id"])
                self.assertEqual((minus["index"], minus["stage"]), (plus["index"], plus["stage"]))


if __name__ == "__main__":
    unittest.main()
