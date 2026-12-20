"""CP3 split generation, home-only separation, and collection boundaries."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from telepix import splits
from telepix.build import HOME
from telepix.task import CENTER, PLACEMENTS, make_model


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.probe = splits.generate_splits()
        cls.model = make_model()

    def test_exact_preflight_plan_and_cell_order(self):
        reference = Path(__file__).resolve().parents[1] / "results/cp3_preflight.json"
        self.assertEqual(self.probe, json.loads(reference.read_text())["split_dry_run"])
        self.assertTrue(set(PLACEMENTS) <= {(x/1e6, y/1e6) for x, y in splits.CP2_UM})
        self.assertEqual(len(set(splits.TRAIN10_CELLS)), 10)
        for axis in (0, 1):
            self.assertEqual([sum(divmod(c, 5)[axis] == i for c in splits.TRAIN10_CELLS)
                              for i in range(5)], [2] * 5)
        ids = set()
        points = list(splits.CP2_UM)
        for split, rows in self.plan.items():
            self.assertEqual(len(rows), self.probe["counts"][split])
            for index, row in enumerate(rows):
                self.assertEqual((row["rank"], row["cell"]), divmod(index, 25))
                x, y = row["x_um"], row["y_um"]
                self.assertEqual(row["xy_m"], [x / 1_000_000, y / 1_000_000])
                self.assertEqual(divmod(row["cell"], 5),
                                 ((y+190000)//20000, (x-540000)//24000))
                self.assertNotIn(row["placement_id"], ids)
                ids.add(row["placement_id"])
                points.append((x, y))
        points = np.array(points, dtype="i8")
        i, j = np.triu_indices(len(points), k=1)
        self.assertGreaterEqual(np.sum((points[i] - points[j])**2, axis=1).min(), 3100**2)

    def test_only_initialization_and_global_settled_distance(self):
        from telepix.robot import step
        with patch("telepix.robot.step", wraps=step) as control:
            xy = splits._settled_xy(self.model, CENTER)
            self.assertEqual(control.call_count, 300)
            for args, _ in control.call_args_list:
                np.testing.assert_array_equal(args[2], HOME)
                self.assertEqual(args[3], 0.)
        np.testing.assert_allclose(xy, CENTER, rtol=0., atol=.0001)
        # Shift the final candidate onto an excluded CP2 point only after settling.
        def collide(model, xy):
            return CENTER if xy == self.plan["train"][-1]["xy_m"] else xy
        with patch.object(splits, "_settled_xy", side_effect=collide):
            with self.assertRaisesRegex(ValueError, "too close"):
                splits.settled_min_distance_mm(self.model, self.plan)

    def test_failure_never_publishes_or_replaces_a_split(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            splits, "settled_min_distance_mm", side_effect=ValueError("Invalid settling")
        ):
            with self.assertRaisesRegex(ValueError, "Invalid settling"):
                splits.prepare_splits(tmp)
            self.assertFalse((Path(tmp) / "splits").exists())

    def test_frozen_lists_tampering_and_evaluation_isolation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            splits, "_settled_xy", side_effect=lambda model, xy: xy
        ):
            root = Path(tmp)
            manifest = splits.prepare_splits(root)
            self.assertEqual(manifest["settled_count"], 725)
            self.assertEqual(splits.prepare_splits(root), manifest)
            folder = root / "splits"
            train = folder / "train.json"
            train.write_bytes((folder / "test.json").read_bytes())
            with self.assertRaisesRegex(ValueError, "frozen splits"):
                splits.prepare_splits(root)
            with self.assertRaisesRegex(ValueError, "Checksum"):
                splits.load_split(root, "train")
            manifest["files"]["train.json"] = hashlib.sha256(train.read_bytes()).hexdigest()
            path = folder / "manifest.json"
            original = path.read_bytes()
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "checksums"):
                splits.load_split(root, "train")
            path.write_bytes(original)
            for name in ("test", "val"):
                (folder / f"{name}.json").unlink()
                with self.assertRaises(ValueError):
                    splits.load_split(root, name)
            self.assertEqual(splits.load_split(root, "dev"), self.plan["dev"])


if __name__ == "__main__":
    unittest.main()
