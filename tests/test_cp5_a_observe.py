"""Recovery A staged probes use only inherited folds and paired controls."""
import unittest

import numpy as np

from telepix.phase2 import cp5_a_observe as staged, cp5_observe as obs


class StagedProbeTests(unittest.TestCase):
    def test_fractional_radius_shared_center_and_incomplete_pairs(self):
        def row(role, radius):
            return dict(placement_id="p", variant=role, radius_mm=radius,
                        id=f"{role}_{radius}", phase="fine")
        rows = [row("original", 0), row("center", 0),
                row("plus", .5), row("minus", .5), row("minus", 2), row("plus", 2),
                row("minus", 4)]
        keep, complete, incomplete = staged.group_variants(rows)
        self.assertEqual(keep, {r["id"] for r in rows[:-1]})
        self.assertEqual(len(complete), 2)
        self.assertEqual(incomplete[0]["radius_mm"], 4)
        self.assertIsNone(incomplete[0]["plus"])
        self.assertEqual(complete[0]["center"], complete[1]["center"])
        with self.assertRaises(ValueError):
            staged.group_variants(rows + [row("minus", .5)])
        pred = [2, 1, 2, 0, 1, 2]
        pair = staged.paired(rows[:-1], pred, complete)
        self.assertEqual(pair["0.5"]["all_three"], 1)
        self.assertEqual(pair["2"]["both"], 0)
        self.assertEqual(pair["2"]["center"], 1)

    def test_rejects_held_out_or_changed_parent(self):
        pid = "train_00_00"
        src = dict(parent_id="act_"+pid, parent_sha256="a", branch_ms=900, xy_um=[100, 200])
        row = dict(src, placement_id=pid, fold=3, variant="original", radius_mm=0,
                   replay_passed=True, kind="A")
        staged.validate(row, {pid: src}, {pid: 3})
        for change in (dict(fold=2), dict(parent_id="bad"), dict(parent_sha256="b"),
                       dict(xy_um=[100, 210]), dict(branch_ms=1100), dict(replay_passed=False),
                       dict(variant="plus", radius_mm=.2), dict(placement_id="val_00_00")):
            with self.assertRaises(ValueError):
                staged.validate(dict(row, **change), {pid: src}, {pid: 3})

    def test_rejects_asymmetric_state_or_wrong_labels(self):
        fam = dict(minus="m", center="c", plus="p", radius_mm=.5)
        rows = {key: dict(ms=1000, xy_mm=[1., d], y=obs.signed(d))
                for key, d in zip("mcp", (-.5, 0., .5))}
        features = {key: (np.zeros(7), np.zeros(6), np.zeros(7)) for key in "mcp"}
        staged.check_triplet(fam, rows, features)
        features["m"][1][0] = 1e-9
        with self.assertRaises(ValueError):
            staged.check_triplet(fam, rows, features)
        features["m"][1][0] = 0.
        rows["p"]["xy_mm"][1] += .002
        with self.assertRaises(ValueError):
            staged.check_triplet(fam, rows, features)

    def test_stage_at_start_of_command(self):
        time = np.arange(900, 1600, 50)
        z = np.zeros((len(time)*50, 18))
        z[:, 0] = np.arange(len(z))+901
        z[:, 15] = 1
        z[199, 13] = .5
        phases = np.repeat(["clear", "coarse", "fine"], 4)
        trace = dict(ms=time, rgb_ms=time, query_ms=time[::4], phase=phases, telemetry=z,
                     state=np.zeros((len(time), 7)))
        k = staged.boundary(trace, "initial")
        self.assertEqual(k, 4)
        self.assertEqual(staged.boundary(trace, "fine"), 8)
        row = dict(placement_id="p", id="p1", variant="plus", radius_mm=.5, fold=0)
        result, (image, _) = staged.observation(trace, k, row, "initial")
        self.assertEqual((result["y"], result["ms"], image), ("plus", 1100, 4))
        phases[3] = "coarse"
        with self.assertRaises(ValueError):
            staged.boundary(trace, "initial")

    def test_out_of_parent_matches_cp5_and_controls_never_leak(self):
        # Distinct roles share a pose. State alone cannot predict both directions.
        folds = {str(i): i//2 for i in range(10)}
        rows = []
        for i, (pid, f) in enumerate(folds.items()):
            for source, label in [("original", 0 if i%2 else 2), ("normal", 1),
                                  ("minus", 0), ("center", 1), ("plus", 2)]:
                rows.append(dict(placement_id=pid, variant=source, fold=f,
                                 x=staged.LABELS[2-label], y=staged.LABELS[label]))
        indices = {(r["placement_id"], r["variant"], 0): i for i, r in enumerate(rows)}
        rgb = np.eye(3)[[staged.LABELS.index(r["y"]) for r in rows]]
        state = np.zeros((len(rgb), 7))
        blocks = (state, rgb, rgb)
        pred = staged.crossfit(rows, blocks, folds, augmented=True)
        self.assertTrue(np.array_equal(pred["rgb_state"]["y"], rgb.argmax(1)))
        self.assertTrue(np.array_equal(pred["state"]["y"][2::5], pred["state"]["y"][4::5]))
        baseline = staged.crossfit(rows, blocks, folds, augmented=False)
        controls = [("A_y", key, rows[i]["y"]) for key, i in indices.items()
                    if key[1] in staged.CONTROLS]
        ref = obs.probe(controls, indices, blocks, folds, staged.LABELS)
        original = [staged.LABELS[baseline["rgb_state"]["y"][indices[k]]] for _, k, _ in controls]
        self.assertEqual(original, [r["predicted"] for r in ref["predictions"]])
        # Changing sibling labels in the held-out fold cannot affect that fold's fit.
        changed = [dict(r, y="plus") if r["fold"] == 2 else r for r in rows]
        again = staged.crossfit(changed, blocks, folds, augmented=True)
        test = np.array([r["fold"] == 2 for r in rows])
        np.testing.assert_array_equal(again["rgb_state"]["y"][test], pred["rgb_state"]["y"][test])
        rows[0]["fold"] = 3
        with self.assertRaises(ValueError):
            staged.crossfit(rows, blocks, folds, augmented=True)

