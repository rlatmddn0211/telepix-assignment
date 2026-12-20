"""Regression checks for the CP5 Y diagnostic artifacts, without the GPU or raw dumps."""
from pathlib import Path
import unittest

import numpy as np

from telepix.cp3_raw import digest
from telepix.phase2.cp5_sources import CHECKPOINT
from telepix.phase2.placements import read
from tools.cp5_y_geometry import Wrist, ORIGINAL_SHA
from tools.cp5_y_report import by_id, followup, matched_pairs, table
from tools.cp5_y_pairs import summarize


OUT = Path("results/phase2/cp5/y_axis")


class YDiagnostics(unittest.TestCase):
    def test_original_and_split_sensitivity(self):
        probe = read(OUT / "probe.json")
        self.assertEqual(probe["original_sha256"], ORIGINAL_SHA)
        self.assertEqual(probe["updates"], 0)
        self.assertFalse(probe["approval"])
        rows = probe["original"]["rows"]
        self.assertEqual(len(rows), 80)
        misses = [r for r in rows if r["predicted"]["rgb_state"] != r["label"]]
        failures = [r for r in misses if r["source"] == "policy"]
        self.assertEqual((len(misses), len(failures)), (7, 6))
        self.assertTrue(all(r["predicted"]["rgb_state"] == "nominal" for r in failures))
        plus = {r["placement_id"] for r in failures if r["label"] == "plus"}
        self.assertEqual(plus, {"train_05_00", "train_19_00", "train_24_00"})
        repeat = probe["sensitivity"]
        self.assertEqual(repeat["n"], 50)
        self.assertEqual(repeat["counts_above_recall_floors"], 0)
        self.assertTrue(all(r["correct"] == 0 for r in repeat["per_case"]
                            if r["source"] == "policy" and r["placement_id"] in plus))

    def test_geometry_rejects_bad_support(self):
        wrist = Wrist()
        for color in ((0, 0, 0), (0, 180, 190)):
            with self.assertRaises(ValueError):
                wrist.infer(np.full((240, 320, 3), color, dtype=np.uint8), np.zeros(6))

    def test_actual_and_probe_errors_are_different(self):
        rows = table("motion.csv", cohort="cp5")
        positive = [r for r in rows.values() if r["y_label"] == "plus"]
        self.assertEqual(len(positive), 9)
        self.assertEqual(sum(r["y_error_reduced"] == "True" for r in positive), 3)
        reversed_ids = {r["placement_id"] for r in positive if r["act_same_direction"] == "False"}
        self.assertEqual(reversed_ids, {"train_09_00", "train_18_00", "train_18_01"})
        self.assertTrue(all(rows[k]["y_probe"] == "plus" for k in reversed_ids))
        self.assertEqual(sum(r["full_200ms"] == "True" for r in rows.values()), 37)
        self.assertEqual(sum(int(r["steps_before_center"]) >= 20 for r in rows.values()), 18)

    def test_boundaries_and_folds(self):
        timing = read(OUT / "timing.json")
        base = table("motion.csv", cohort="cp5")
        pairs = by_id(timing["grid"]["pairs"])
        original = read(OUT / "paired.json")
        for r in original["rows"]:
            pid = r["placement_id"]
            self.assertEqual(pairs[pid]["fold"], r["fold"])
            grid = pairs[pid]["correction"]["ms"]
            self.assertEqual((grid - int(base[pid]["query_ms"])) % 200, 0)
            self.assertIn(int(base[pid]["center_abs_ms"]) - grid, (0, 50, 100, 150))
        self.assertEqual(timing["cross_time_fit_then_evaluate"]["handover"]["grid"]["branch_correct"], 3)

    def test_pair_completeness_and_matching(self):
        blocks = []
        for filename in ("paired.json", "grid_paired.json"):
            data = read(OUT / filename)
            self.assertEqual(data["optimizer_steps"], 0)
            self.assertEqual(data["policy_sha256"], CHECKPOINT)
            self.assertEqual(data["summary"], summarize(data["rows"]))
            blocks.append({k: by_id([x for x in data["rows"] if x["radius"] == k]) for k in (1, 4)})
            for r in data["rows"]:
                if r["skip"]:
                    self.assertEqual(r["skip"], "outside +/-10 mm")
                    continue
                for sign, delta in (("plus", 1), ("minus", -1)):
                    self.assertLess(abs(r[sign]["needed_y_mm"] - delta*r["radius"]), .001)
        matched = matched_pairs(*blocks)
        self.assertEqual(matched, read(OUT / "followup.json")["matched_pairs"])
        for key, n, a, b in (("1", 23, 0, 9), ("4", 16, 5, 15)):
            self.assertEqual(matched[key]["n"], n)
            for tag, count in (("handover", a), ("after_expert", b)):
                self.assertEqual(matched[key][tag]["both_reduce_error"]["measured_mm"], count)

    def test_censoring_exactly_at_one_second(self):
        data = read(OUT / "resume.json")
        self.assertEqual(data["checkpoint"], CHECKPOINT)
        self.assertEqual(data["optimizer_steps"], 0)
        report = followup(data["rows"], table("motion.csv", cohort="cp5"))
        result = read(OUT / "followup.json")
        self.assertEqual(result["source_sha256"], digest(OUT / "resume.json"))
        self.assertEqual(report["series"], result["series"])
        self.assertEqual(report["series"][3]["act"]["within_02"], 2)
        self.assertEqual(report["series"][3]["teacher"]["within_02"], 40)
        self.assertEqual(report["series"][-1]["observed"], 25)
        self.assertEqual(report["series"][-1]["failures_through_ms"], 16)
