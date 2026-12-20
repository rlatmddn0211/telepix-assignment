"""CPU-only checks for CP6 milestones, paired comparisons and interrupted evaluation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from telepix.cp3_raw import digest, write_json
from telepix.phase2 import cp6_eval as ev
from telepix.phase2.bench import TARGET
from telepix.phase2.placements import prepare, read


class PairedEvaluation(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.job = self.root / "dual"
        self.job.mkdir()
        prepare(self.root)
        write_json(self.root / "reports/limits.json", {})
        write_json(self.root / "pilot1/cp3.json", dict(stats={"source": "pilot1"}))
        self.base, self.recovery = ev.TASKS[:2]

    def marker(self, task):
        model = task.checkpoint(self.job)
        model.parent.mkdir(exist_ok=True)
        model.write_bytes(task.arm.encode())
        write_json(model.with_suffix(".json"), dict(arm=task.arm, global_step=task.step,
                                                    sha256=digest(model), loss=0.1))
        return model

    def interrupted(self, task):
        """Simulate a crash between publishing summary.json and scoring the frozen rollouts."""
        self.marker(task)
        rows, config, _ = ev.inputs(self.root, self.job, task, "cpu")
        out = task.out(self.job)
        write_json(out / "config.json", config)
        trials = []
        for i, row in enumerate(rows):
            pid = row["placement_id"]
            eid = "act_" + pid
            folder = out / "raw" / eid
            events = {"grasp": 1000} if i == ev.ARMS.index(task.arm) else {}
            write_json(folder / "trial.json", dict(events_ms=events, policy=config, success=False, **row))
            np.savez(folder / "trace.npz", telemetry=np.zeros((301, 18)))
            trials.append(dict(id=eid, placement_id=pid, success=False, limited_fraction=0.,
                               first_missing_event="lift" if events else "grasp", branches=[]))
        write_json(out / "summary.json", dict(trials=trials, reasons={"timeout": len(rows)}, successes=0))

    def test_fixed_milestones_and_no_test_bank(self):
        self.assertEqual(len(ev.TASKS), 14)
        for arm in ("base", "recovery"):
            jobs = [t for t in ev.TASKS if t.arm == arm]
            self.assertEqual([t.step for t in jobs if t.subset == "val20"],
                             [205000, 210000, 225000, 250000, 275000, 300000])
            self.assertEqual([t.step for t in jobs if t.subset == "train50"], [300000])
        with self.assertRaises(ValueError):
            ev.cohort(self.root, "test100")
        with self.assertRaises(ValueError):
            ev.inputs(self.root, self.job, ev.Task("base", 205000, "train50"), "cpu")

    def test_settings_and_marker_are_checked(self):
        path = self.marker(self.base)
        rows, settings, _ = ev.inputs(self.root, self.job, self.base, "cpu")
        self.assertEqual(rows, read(self.root / "splits/val.json"))
        self.assertEqual(settings["stats"]["source"], "pilot1")
        self.assertEqual(settings["execute"], 4)
        self.assertFalse(settings["recover"])
        path.write_bytes(b"changed checkpoint")
        with self.assertRaisesRegex(ValueError, "marker mismatch"):
            ev.inputs(self.root, self.job, self.base, "cpu")

    def test_existing_cp4_reference_and_changed_normalization(self):
        self.interrupted(self.base)
        out = self.base.out(self.job)
        config = read(out / "config.json")
        config["checkpoint"] = ev.CHECKPOINT
        write_json(out / "config.json", config)
        write_json(out / "metrics.json", dict(step=200000, subset="val20", sha256=ev.CHECKPOINT, successes=0))
        data = ev.baseline(self.root, out.parent)
        self.assertEqual(data["val20"]["arm"], "cp4")
        self.assertEqual(len(data["val20"]["outcomes"]), 20)
        self.assertNotIn("train50", data)
        config["stats"] = {"source": "train50"}
        write_json(out / "config.json", config)
        with self.assertRaisesRegex(ValueError, "Wrong CP4 reference"):
            ev.baseline(self.root, out.parent)

    def test_progress_tracks_loaded_board(self):
        z = np.zeros((800, 18))
        z[500:, 9:11] = [100., 0.]  # Unloaded TCP displacement cannot count as transfer.
        out = self.root / "trial.json"
        write_json(out, dict(success=False, events_ms={"hold": 400, "transfer": 501}))
        np.savez(self.root / "trace.npz", telemetry=z)
        self.assertNotIn("board_progress_5pct", ev.signals(self.root))
        z[500:, 12:14] = TARGET * .1
        np.savez(self.root / "trace.npz", telemetry=z)
        self.assertIn("board_progress_5pct", ev.signals(self.root))
        write_json(out, dict(success=False, events_ms={}))
        self.assertNotIn("board_progress_5pct", ev.signals(self.root))

    def test_pairing_is_by_placement(self):
        a = {"x": ["success"], "y": ["grasp"], "z": []}
        b = {"z": ["success"], "y": ["grasp"], "x": []}
        diff = ev.paired(a, b)
        self.assertEqual(diff["success"], dict(both=0, neither=1, gains=["z"], regressions=["x"]))
        self.assertEqual(diff["grasp"]["both"], 1)
        with self.assertRaises(ValueError):
            ev.paired(a, {"x": []})

    def test_ready_arm_does_not_wait_for_peer_and_restarts_safely(self):
        self.interrupted(self.recovery)
        # A checkpoint without a marker must not trigger a worker.
        path = self.base.checkpoint(self.job)
        path.parent.mkdir()
        path.write_bytes(b"unpublished")
        calls = []

        def worker(cmd, **kwargs):
            arm, step, subset = cmd[-3:]
            task = ev.Task(arm, int(step), subset)
            calls.append(task)
            if len(calls) == 1:
                raise TimeoutError("mock interrupted worker")
            ev.evaluate(self.root, self.job, task, "cpu")

        with (patch.object(ev, "baseline", return_value={}),
              patch.object(ev.subprocess, "run", side_effect=worker),
              patch.object(ev.traceback, "print_exc"), patch.object(ev.time, "sleep"),
              patch.object(ev, "record_policy", side_effect=AssertionError("duplicate rollout")),
              (self.job / "eval.lock").open("a") as lock):
            ev.watch(self.root, self.job, "cpu", True, lock)
            partial = read(self.job / "evaluation.json")
            self.assertEqual(partial["completed"], 1)
            self.assertEqual(len(partial["pending"]), 13)
            self.assertEqual(partial["paired"], [])
            self.interrupted(self.base)
            ev.watch(self.root, self.job, "cpu", True, lock)
            ev.watch(self.root, self.job, "cpu", True, lock)
            self.assertEqual(calls, [self.recovery, self.recovery, self.base])
            report = read(self.job / "evaluation.json")
            self.assertEqual(report["completed"], 2)
            self.assertEqual(len(report["paired"]), 1)
            pids = [r["placement_id"] for r in read(self.root / "splits/val.json")]
            self.assertEqual(report["paired"][0]["events"]["grasp"]["gains"], pids[1:2])
            self.assertEqual(report["paired"][0]["events"]["grasp"]["regressions"], pids[:1])
