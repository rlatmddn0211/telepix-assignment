"""Regression tests for frozen A diagnostics on the external reserve bank."""

import unittest

import numpy as np

from telepix.phase2 import cp5_observe as obs, cp5_confirm as confirm


class ConfirmTest(unittest.TestCase):
    def test_external_holdout_equals_original_probe_fold(self):
        rng = np.random.default_rng(913)
        classes = obs.LABELS["A_x"]
        block = [rng.normal(size=(80, n)).astype("f4") for n in (7, 20, 20)]
        # Include duplicate positions with identical labels and different controls.
        groups = [f"p{i//2}" for i in range(80)]
        y = [i//2 % 3 for i in range(80)]
        rows = [("A_x", (g, "expert", i), classes[y[i]]) for i, g in enumerate(groups)]
        index = {key: i for i, (_, key, _) in enumerate(rows)}
        folds = {pid: i//16 for i, pid in enumerate(groups)}
        for view in (block[:1], block):
            fit = confirm.fit([x[:64] for x in view], groups[:64], y[:64], len(classes))
            pred = confirm.infer(fit, [x[64:] for x in view])
            baseline = obs.probe(rows, index, view, folds, classes)
            expected = [r["predicted"] for r in baseline["predictions"] if r["fold"] == 4]
            self.assertEqual(expected, [classes[i] for i in pred])
            # The value of other external examples cannot affect this prediction.
            first = confirm.infer(fit, [x[64:65] for x in view])
            self.assertEqual(first[0], pred[0])

    def test_missing_class_and_equal_location_weights(self):
        rows = [dict(placement_id=pid, source="expert", label=label, predicted=pred)
                for pid, label, pred in [("a", "plus", "plus"), ("a", "plus", "minus"),
                                         ("b", "plus", "plus"), ("b", "minus", "minus")]]
        result = confirm.summary(rows, obs.LABELS["A_x"])
        self.assertEqual(result["recall"]["plus"], .75)
        self.assertIsNone(result["macro_recall"])
        self.assertIsNone(result["meets_recall_thresholds"])

    def test_handover_gap_bins_and_paired_experts(self):
        selected = {"a": {"gap_mm": 84.5}, "b": {"gap_mm": 85}}
        rows = [dict(placement_id=pid, mode=mode, decision=task, source=source,
                     label=obs.LABELS[task][0], predicted=obs.LABELS[task][int(pid == "a")])
                for pid in selected for mode in confirm.MODES for task in confirm.DECISIONS
                for source in ("policy", "expert")]
        bins = confirm.by_gap(rows, selected)
        self.assertEqual(bins["all"]["positions"], 2)
        self.assertEqual(bins["<=84.5"]["overlap"]["rgb_state"]["both_axes_wrong"], 1)
        self.assertEqual(bins[">84.5"]["overlap"]["rgb_state"]["all_correct"], 1)
        self.assertEqual(bins["<=84.5"]["decisions"]["A_y"]["state"]["rows"], 2)

    def test_sustained_a_only(self):
        w = dict(ms=3100, role="recovery", signals=["early"], eligible=True)
        row = dict(kind="A", windows=[w, dict(w, ms=2700, eligible=False),
                                      dict(w, ms=2500, role="prevention"), dict(w, ms=2900)])
        self.assertEqual(confirm.first_sustained(row)["ms"], 2900)
        self.assertIsNone(confirm.first_sustained(dict(row, kind="B")))
        self.assertIsNone(confirm.first_sustained(dict(row, windows=[])))

