"""CP3 first-attempt ledger, interruption recovery and integrity checks."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from telepix import collect_cp3 as collector
from telepix.cp3_raw import digest, write_json
from telepix.cp3_report import _attempts
from telepix.cp2_video import load_trial


class CollectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "raw").mkdir()
        self.stem = "dev_00_00"
        self.row = {"cell": 0, "rank": 0, "xy_m": [.6, -.14], "x_um": 600000,
                    "y_um": -140000, "placement_id": self.stem}

    def test_resume_conversion_after_io_error(self):
        trial = load_trial(Path("results/cp2/case_01.json"))

        def finish(model, path, renderer):
            # Substitute only the renderer. Persist real commands and exercise the journal.
            for camera in ("external", "wrist"):
                (path / f"{camera}.npy").write_bytes(b"placeholder")
            checksums = {p.name: digest(p) for p in path.iterdir() if p.name != "physics.json"}
            audit = dict(n=len(trial.frames)-1, success=True, sha256=checksums)
            write_json(path / "audit.json", audit)
            return audit

        with patch.object(collector, "run_episode", return_value=trial) as simulate:
            with patch.object(collector, "capture", side_effect=OSError("write interrupted")):
                with self.assertRaises(OSError):
                    collector._capture_one((self.root, self.row))
            staging = self.root / "raw" / ("." + self.stem)
            receipt = json.loads((staging / "physics.json").read_text())
            self.assertFalse((self.root / "raw" / self.stem).exists())
            with patch.object(collector, "capture", side_effect=finish) as convert:
                for _ in range(2):
                    self.assertEqual(collector._capture_one((self.root, self.row)), (self.stem, True))
                convert.assert_called_once()
            simulate.assert_called_once()
        final = self.root / "raw" / self.stem
        self.assertEqual(digest(final / "trace.npz"), receipt["trace.npz"])
        self.assertFalse(staging.exists())
        self.assertEqual([r["event"] for r in _attempts(self.root)[self.stem]],
                         ["reserved", "physics", "audit_error", "resume_conversion", "complete"])
        (final / "trace.npz").write_bytes(b"damage")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            collector._capture_one((self.root, self.row))

    def test_missing_or_duplicate_attempt_cannot_pass(self):
        for event in ("reserved", "physics"):
            collector._append(self.root, self.stem, event)
        with self.assertRaises(ValueError):
            _attempts(self.root)
        collector._append(self.root, self.stem, "complete")
        self.assertEqual(len(_attempts(self.root)), 1)
        collector._append(self.root, self.stem, "complete")
        with self.assertRaises(ValueError):
            _attempts(self.root)

    def test_missing_or_failed_gate_stops_scale_up(self):
        for kind in ("readback", "act", "physics"):
            write_json(self.root / f"reports/train10_{kind}.json",
                       {"passed": kind != "physics", "episodes": 10})
        with self.assertRaisesRegex(ValueError, "physics"):
            collector._require(self.root, "train10", 10)
