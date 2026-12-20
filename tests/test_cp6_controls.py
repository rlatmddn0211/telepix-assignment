"""The CP6 control view matches diagnostic queries. It is never a training split."""
import unittest

import numpy as np

from telepix.phase2 import cp6_controls as c


class ControlTests(unittest.TestCase):
    def test_assignment_respects_phase_valid_count_and_unique_indices(self):
        query = np.array([2., 1., 0.])
        needs = [(dict(source_index=i, valid=20), "settled", query) for i in range(2)]
        choices = [(2, "touch", 20, query), (3, "settled", 19, query),
                   (7, "settled", 20, query + [1, 0, 0]), (6, "settled", 20, query + [0, 1, 0])]
        pairs = list(c.assign(needs, choices))
        self.assertEqual([p[2] for p in pairs], [6, 7])
        self.assertEqual([p[3] for p in pairs], [1., 1.])
        with self.assertRaisesRegex(ValueError, "No control"):
            list(c.assign(needs, choices[:-1]))

    def test_telemetry_requires_the_actual_observation_time(self):
        sample = np.arange(15)
        np.testing.assert_array_equal(c.coords(sample, 0), [-3, 1, 7])
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            c.coords(sample, 1)

    @unittest.skipUnless((c.ROOT / "manifest.json").exists(), "Requires local CP6 controls")
    def test_diagnostic_bank(self):
        report = c.read(c.ROOT / "manifest.json")
        self.assertFalse(report["training_eligible"])
        self.assertEqual(report["optimizer_steps"], 0)
        self.assertEqual(report["controls_by_split"], {"dev": 224, "train": 40})
        self.assertEqual(report["code_sha256"], c.digest(c.__file__))
        for name in ("episodes", "anchors"):
            self.assertEqual(report[name + "_sha256"], c.digest(c.ROOT / (name + ".jsonl")))
        jobs, groups, physical = c.inputs()
        source = {r["source_index"]: r for group in groups.values() for r in group}
        matches = c.records(c.ROOT / "anchors.jsonl")
        self.assertEqual(len(matches), 1632)
        self.assertEqual([r["source_index"] for r in matches], sorted(source))
        self.assertEqual(len({(r["normal_id"], r["normal_raw_index"]) for r in matches}), 1632)
        controls = {key: c.read(c.location(job) / "trial.json") for key, job in jobs.items()}
        for match in matches:
            item = source[match["source_index"]]
            trial = controls[item["id"]]
            self.assertTrue(trial["success"])
            self.assertEqual(trial["kind"], "expert")
            self.assertEqual(trial["id"], match["normal_id"])
            self.assertEqual(trial["xy_um"], physical[item["id"]]["xy_um"])
            self.assertEqual(c.phase(trial["events_ms"], match["normal_ms"]),
                             c.phase(physical[item["id"]]["events_ms"], item["ms"]))
            self.assertEqual(match["valid"], item["valid"])
            self.assertEqual(match["normal_ms"], match["normal_raw_index"] * 50)
            self.assertEqual(match["normal_start"] + trial["warmup_steps"], match["normal_raw_index"])
            self.assertLessEqual(match["normal_ms"] + 50 * match["valid"], trial["elapsed_ms"])


if __name__ == "__main__":
    unittest.main()
