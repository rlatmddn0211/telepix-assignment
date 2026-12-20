"""CPU-only regression checks for Experiment 5 validation and restart handling."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from telepix.cp3_raw import digest, write_json
from telepix.phase2.placements import prepare, read


@unittest.skipUnless(find_spec("lerobot"), "requires .venv-act")
class Experiment5Validation(unittest.TestCase):
    def setUp(self):
        from telepix.phase2 import exp5_eval as ev
        self.ev = ev
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.job, self.reports = self.root / "job", self.root / "reports5"
        prepare(self.root)
        write_json(self.root / "reports/limits.json", {})
        write_json(self.root / "pilot1/cp3.json", dict(stats={"source": "pilot1"}))
        self.task = ev.TASKS[0]
        self.path = self.task.checkpoint(self.job)
        write_json(self.job / "verified.json", {"passed": True})
        write_json(self.path.parent / "config.json",
                   dict(format="oresat-act-exp5-v1", arm="recovery", execute=4,
                        start=ev.START, steps=ev.STEPS, verified_sha256=digest(self.job / "verified.json"),
                        parent_sha256=ev.CHECKPOINT))
        self.path.write_bytes(b"checkpoint")
        write_json(self.path.with_suffix(".json"), dict(global_step=205000, added=5000,
                   target=250000, sha256=digest(self.path), arm="recovery"))

    def test_schedule_and_lineage(self):
        ev = self.ev
        self.assertEqual([t.step for t in ev.TASKS], list(range(205000, 250001, 5000)))
        self.assertTrue(all(t.arm == "recovery" and t.subset == "val20" for t in ev.TASKS))
        rows, config = ev.inputs(self.root, self.job, self.task, "cpu")
        self.assertEqual(rows, read(self.root / "splits/val.json"))
        self.assertEqual((config["execute"], config["ensemble"], config["recover"]), (4, "none", False))
        with self.assertRaisesRegex(ValueError, "scheduled"):
            ev.inputs(self.root, self.job, self.task._replace(subset="test100"), "cpu")
        self.path.write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "marker"):
            ev.inputs(self.root, self.job, self.task, "cpu")

    def interrupted(self):
        rows, config = self.ev.inputs(self.root, self.job, self.task, "cpu")
        out = self.task.out(self.job)
        write_json(out / "config.json", config)
        trials = []
        for i, row in enumerate(rows):
            pid = row["placement_id"]
            eid = "act_" + pid
            folder = out / "raw" / eid
            write_json(folder / "trial.json", dict(events_ms={}, policy=config, kind="policy",
                       success=False, parent_id=None, elapsed_ms=501, **row))
            z = np.zeros((501, 18))
            if i == 0:
                z[-1, 16] = 1
            np.savez(folder / "trace.npz", telemetry=z, query_ms=[300, 500], rgb_ms=[300, 500],
                     chunk=np.zeros((2, 20, 7)), request=np.zeros((11, 7)))
            trials.append(dict(id=eid, placement_id=pid, success=False, limited_fraction=0.,
                               first_missing_event="grasp", branches=[]))
        write_json(out / "summary.json", dict(trials=trials, reasons={"collision": len(rows)}, successes=0))
        return rows, config

    def test_reject_wrong_ensemble_and_clock(self):
        rows, config = self.interrupted()
        folder = self.task.out(self.job) / "raw" / ("act_" + rows[0]["placement_id"])
        path = folder / "trace.npz"
        with np.load(path) as trace:
            arrays = dict(trace)
        arrays["request"][-1, 6] = 0.005
        np.savez(path, **arrays)
        with self.assertRaisesRegex(ValueError, "pre-limiter"):
            self.ev.audit_requests(folder, rows[0], config)
        arrays["query_ms"][-1] = 350
        np.savez(path, **arrays)
        with self.assertRaisesRegex(ValueError, "clock"):
            self.ev.audit_requests(folder, rows[0], config)

    def test_resume_and_publish_without_selection(self):
        ev = self.ev
        self.interrupted()
        # The second checkpoint lacks its atomic marker and must be skipped.
        ev.TASKS[1].checkpoint(self.job).write_bytes(b"partial")
        calls = []

        def worker(command, **kwargs):
            calls.append(int(command[-1]))
            if len(calls) == 1:
                raise TimeoutError()
            ev.evaluate(self.root, self.job, self.task, "cpu")

        with (patch.object(ev.subprocess, "run", side_effect=worker),
              patch.object(ev.traceback, "print_exc"), patch.object(ev.time, "sleep"),
              patch.object(ev, "record_policy", side_effect=AssertionError("duplicate rollout")),
              (self.job / "eval.lock").open("a") as lock):
            for _ in range(2):
                ev.watch(self.root, self.job, self.reports, "cpu", True, lock)
        self.assertEqual(calls, [205000, 205000])
        result = read(self.reports / "evaluation.json")
        self.assertEqual(result, read(self.job / "evaluation.json"))
        self.assertEqual(result["completed"], 1)
        self.assertEqual(len(result["pending"]), 9)
        self.assertEqual(result["results"][0]["diagnostics"]["physical_contact"], 1)
        self.assertNotIn("touch", result["results"][0]["reached"])
        self.assertNotIn("best", result)
        self.assertNotIn("paired", result)
