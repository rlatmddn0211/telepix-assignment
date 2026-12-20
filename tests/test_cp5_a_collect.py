"""CP5 A source separation, folds, condition matching and conversion checks."""
import unittest

import numpy as np

from telepix.phase2.cp5_a_collect import RADII, variants, inverse, check_alignment


class MatchedDesign(unittest.TestCase):
    def setUp(self):
        self.parent = dict(placement_id="train_01_00", group="both", xy_um=[210, -750],
                           parent_id="act_train_01_00", parent_sha256="parent", branch_ms=2500,
                           handover_signature="hand", fold=2)

    def test_one_reference_per_family(self):
        jobs = variants(self.parent, 0)
        self.assertEqual(len(jobs), 2+2*len(RADII))
        self.assertEqual(jobs[0]["xy_um"], [210, -750])
        self.assertEqual(jobs[0]["split"], "train")
        self.assertEqual(jobs[1]["variant"], "center")
        self.assertTrue(all(r["role"] == "synthetic" and r["split"] == "dev" for r in jobs[1:]))
        self.assertEqual(len({r["id"] for r in jobs}), len(jobs))
        self.assertEqual({r["fold"] for r in jobs}, {2})
        for r in jobs:
            self.assertEqual(r["xy_um"][0], 210)
            self.assertEqual(r["placement_id"], self.parent["placement_id"])
        for radius in RADII:
            self.assertEqual([r["xy_um"][1] for r in jobs if r["radius_mm"] == radius],
                             [-1000*radius, 1000*radius])

    def test_exclude_both_signs_at_boundary(self):
        for sign in (-1, 1):
            self.assertEqual(len(variants(self.parent, sign*9501)), 1)
            rows = variants(self.parent, sign*9500)
            self.assertEqual(len(rows), 4)
            self.assertEqual([v["radius_mm"] for v in rows[-2:]], [.5, .5])
            self.assertTrue(all(abs(v["xy_um"][1]) <= 10000 for v in rows))

    def test_normalization_and_non_finite(self):
        stats = dict(mean=[-.1, .4, 1.8, 3.142, -.87, -.07, .02],
                     std=[.18, .05, .05, .00006, .10, .18, .015])
        m = np.asarray(stats["mean"])
        z = np.stack([m, m+.1, m-.01])
        out = inverse(z, stats)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out, z, atol=5e-7, rtol=0)
        z[0, 5] = np.nan
        with self.assertRaises(ValueError):
            inverse(z, stats)

    def test_alignment_requires_query_and_original_prefix(self):
        from hashlib import sha256
        action = np.zeros((5, 7))
        ref = dict(align_ms=2700, align_state=[0.]*7, align_target=[0.]*7,
                   align_velocity=[0.]*6, align_joint_velocity=[0.]*6,
                   prefix_digest=sha256(action[:4].tobytes()).hexdigest())
        job = dict(reference=ref, variant="plus", radius_mm=.5)
        t = dict(action=action, phase=np.array(["clear"]*4+["fine"]), state=action,
                 prev_target=action, velocity=action[:, :6].copy(), qvel=action[:, :6].copy(),
                 ms=np.arange(2500, 2750, 50), query_ms=[2500, 2700], telemetry=np.zeros((200, 15)))
        t["telemetry"][-1, 13] = .5
        self.assertEqual(check_alignment(job, t), 4)
        for key, index in (("state", (4, 1)), ("action", (1, 2)), ("qvel", (4, 2)),
                           ("velocity", (4, 1)), ("telemetry", (-1, 13))):
            t[key][index] += .125
            with self.assertRaises(ValueError):
                check_alignment(job, t)
            t[key][index] -= .125
        t["query_ms"] = [2500]
        with self.assertRaises(ValueError):
            check_alignment(job, t)
